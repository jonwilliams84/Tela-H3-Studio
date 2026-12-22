# -*- coding: utf-8 -*-
"""Unit tests for studio.services.remote_engine.

The argv fixtures are real commands captured from ``POST /api/preview-cmd`` (Tela Studio
v0.5.7), so the translator is exercised against what Studio actually emits rather than a
hand-written approximation. A throwaway HTTP server stands in for ``tela serve``.
"""

from __future__ import annotations

import base64
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest

from studio.services.remote_engine import (
    DENIED_OPTIONS,
    IMAGE_REQUEST_TIMEOUT,
    RemoteEngineClient,
    RemoteEngineError,
    UnsupportedRemoteCommand,
    parse_render_command,
    run_remote_render,
)

BIN = "/opt/tela/bin/tela"

VIDEO_CMD = [
    BIN, "render", "--device", "0", "--models", "", "--checkpoint",
    "minimax_h3_fl2va_pruned_int8_convrot.safetensors", "--quant", "dit=int8", "--quant",
    "vae-video-dec=int8", "--cuda-graph", "auto", "--vram-budget", "18gb", "--qkv-chunk",
    "auto", "--spark", "on", "--sampler", "euler", "--cfg", "1.0", "--steps", "25",
    "--size", "1312x736", "--frames", "124", "--audio", "generate", "--crf", "16",
    "--pix-fmt", "yuv420p", "--seed", "-1", "--preview", "linear", "--prompt", "@prompt.txt",
    "-o", "outputs/videos/preview.mp4",
]

IMAGE_CMD = [
    BIN, "render", "--device", "0", "--models", "", "--checkpoint",
    "minimax-h3-image-int4.safetensors", "--image-vae", "auto", "--quant", "dit=w4a8",
    "--quant", "vae-video-dec=int8", "--cuda-graph", "auto", "--qkv-chunk", "auto", "--cfg",
    "1.0", "--size", "1536x2720", "--frames", "1", "--audio", "none", "--seed", "-1",
    "--preview", "linear", "--prompt", "@prompt.txt", "-o", "outputs/images/preview.png",
]

SWAP_CMD = [
    BIN, "render", "--device", "0", "--models", "", "--checkpoint",
    "minimax_h3_ref2va_pruned_int8_convrot.safetensors", "--quant", "dit=int8", "--quant",
    "vae-video-dec=int8", "--cuda-graph", "auto", "--vram-budget", "18gb", "--qkv-chunk",
    "auto", "--spark", "on", "--sampler", "euler", "--cfg", "1.0", "--steps", "25",
    "--ref", "face.png:0.92mp", "--ref", "guide.mp4", "--size", "736x1312", "--audio",
    "forced", "--crf", "16", "--pix-fmt", "yuv420p", "--seed", "-1", "--preview", "linear",
    "--prompt", "@prompt.txt", "-o", "outputs/swaps/preview.mp4",
]

UPSCALE_CMD = [
    BIN, "render", "--device", "0", "-i", "clip.mp4", "--upscaler", "relayvsr", "--models",
    "", "--preview", "linear", "-o", "outputs/upscales/preview.mp4",
]


class _FakeServe:
    """Minimal stand-in for ``tela serve``: one video job that completes on second poll."""

    def __init__(self, *, require_key: str = "") -> None:
        self.require_key = require_key
        self.requests: list[tuple[str, str]] = []
        self.submitted: list[dict] = []
        self.polls = 0
        self.deleted: list[str] = []
        self.image_bodies: list[dict] = []
        self.video_bytes = b"\x00\x00\x00\x18ftypmp42fake-remote-video"
        self.image_bytes = b"\x89PNG\r\n\x1a\nfake-remote-image"
        self.fail = False
        self.health_payload = {
            "status": "ok",
            "ok": True,
            "ready": True,
            "version": "0.5.25",
            "abi_version": 5,
            "gpu": "NVIDIA GeForce RTX 3090",
            "vram_free_mb": 20480,
            "vram_total_mb": 24576,
            "vram_loaded": True,
            "preload_codecs": True,
            "renders": 3,
            "jobs_queued": 0,
            "jobs_in_progress": 0,
            "residency": {"aux_resident": True, "aux_tier": "host", "spill_bytes": 0},
        }
        self.models_payload = {
            "object": "list",
            "data": [
                {
                    "id": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                    "object": "model",
                    "family": "h3",
                    "format": "int8",
                    "bytes": 12_884_901_888,
                    "upscaler": False,
                    "capabilities": {"image": False, "video": True, "audio": True},
                },
                {
                    "id": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
                    "object": "model",
                    "family": "h3",
                    "format": "int8",
                    "bytes": 13_421_772_800,
                    "upscaler": False,
                    "capabilities": {"image": False, "video": True, "audio": True},
                },
                {
                    "id": "minimax_h3_image-int4.safetensors",
                    "object": "model",
                    "family": "h3",
                    "format": "int4",
                    "bytes": 6_442_450_944,
                    "upscaler": False,
                    "capabilities": {"image": True, "video": False, "audio": False},
                },
                {
                    "id": "relayvsr_x2.safetensors",
                    "object": "model",
                    "family": "relayvsr",
                    "format": "bf16",
                    "bytes": 1_073_741_824,
                    "upscaler": True,
                    "capabilities": {},
                },
            ],
        }

        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args):  # silence the test output
                return

            def _json(self, status: int, payload: dict) -> None:
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _authorised(self) -> bool:
                if not fake.require_key:
                    return True
                auth = self.headers.get("Authorization", "")
                return auth == f"Bearer {fake.require_key}" or (
                    self.headers.get("x-api-key") == fake.require_key
                )

            def do_GET(self):  # noqa: N802
                fake.requests.append(("GET", self.path))
                if not self._authorised() and self.path.startswith("/v1/"):
                    return self._json(401, {"error": {"type": "authentication_error"}})
                if self.path == "/health":
                    return self._json(200, fake.health_payload)
                if self.path == "/v1/models":
                    return self._json(200, fake.models_payload)
                if self.path == "/v1/videos/vid_1":
                    fake.polls += 1
                    if fake.fail:
                        return self._json(
                            200, {"id": "vid_1", "status": "failed", "error": {"message": "OOM"}}
                        )
                    if fake.polls < 2:
                        return self._json(
                            200,
                            {"id": "vid_1", "status": "in_progress", "progress": 40,
                             "preview_available": False},
                        )
                    return self._json(
                        200,
                        {"id": "vid_1", "status": "completed", "progress": 100},
                    )
                if self.path == "/v1/videos/vid_1/content":
                    body = fake.video_bytes
                    self.send_response(200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                return self._json(404, {"error": {"message": "not found"}})

            def do_POST(self):  # noqa: N802
                fake.requests.append(("POST", self.path))
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                if not self._authorised():
                    return self._json(401, {"error": {"type": "authentication_error"}})
                if self.path == "/v1/videos":
                    fake.submitted.append(json.loads(raw or b"{}"))
                    return self._json(202, {"id": "vid_1", "status": "queued"})
                if self.path == "/v1/images/generations":
                    fake.image_bodies.append(json.loads(raw or b"{}"))
                    return self._json(
                        200,
                        {"data": [{"b64_json": base64.b64encode(fake.image_bytes).decode()}]},
                    )
                return self._json(404, {"error": {"message": "not found"}})

            def do_DELETE(self):  # noqa: N802
                fake.requests.append(("DELETE", self.path))
                fake.deleted.append(self.path)
                if self.path.startswith("/v1/videos/"):
                    return self._json(200, {"id": "vid_1", "deleted": True})
                return self._json(404, {"error": {"message": "not found"}})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class ParseCommandTests(unittest.TestCase):
    def test_video_argv_becomes_a_videos_request(self):
        with TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            (cwd / "prompt.txt").write_text("a lighthouse in a gale", encoding="utf-8")
            req = parse_render_command(VIDEO_CMD, cwd)
        self.assertEqual(req.kind, "video")
        body = req.body()
        self.assertEqual(body["model"], "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
        self.assertEqual(body["prompt"], "a lighthouse in a gale")
        self.assertEqual(body["frames"], 124)
        self.assertEqual(body["seed"], -1)
        self.assertEqual(body["size"], "1312x736")
        self.assertEqual(body["sampler"], "euler")
        self.assertEqual(body["steps"], 25)
        self.assertEqual(body["cfg"], 1.0)
        self.assertEqual(body["audio"], "generate")
        self.assertEqual(body["pix_fmt"], "yuv420p")
        self.assertNotIn("preview", body)  # refused over HTTP by 0.5.25
        self.assertEqual(req.dropped.get("preview"), "linear")
        self.assertEqual(req.out_path, "outputs/videos/preview.mp4")

    def test_server_pinned_flags_are_reported_not_sent(self):
        with TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            (cwd / "prompt.txt").write_text("x", encoding="utf-8")
            req = parse_render_command(VIDEO_CMD, cwd)
        for flag in ("quant", "cuda-graph", "vram-budget", "qkv-chunk", "device", "models"):
            self.assertNotIn(flag, req.payload.get("options", []))
        self.assertEqual(
            set(req.dropped), {"quant", "cuda-graph", "vram-budget", "qkv-chunk", "preview"}
        )
        # nothing denied leaked into the request body
        merged = json.dumps(req.body())
        for flag in ("cuda-graph", "vram-budget", "qkv-chunk"):
            self.assertNotIn(flag, merged)

    def test_denied_set_matches_the_engine_policy(self):
        # spot check a few keys the engine refuses per request
        for key in ("quant", "vram-budget", "spill-dir", "preset", "image-vae", "cuda-graph"):
            self.assertIn(key, DENIED_OPTIONS)

    def test_external_audio_becomes_the_audios_array_with_forced_mode(self):
        with TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            (cwd / "prompt.txt").write_text("hi", encoding="utf-8")
            song = cwd / "song.wav"
            song.write_bytes(b"RIFFfake")
            cmd = list(VIDEO_CMD)
            cmd[cmd.index("generate")] = str(song)  # --audio <path>
            req = parse_render_command(cmd, cwd)
            body = req.body()
            self.assertEqual(body["audio"], "forced")
            self.assertEqual(body["audios"], [str(song)])
            # and the file itself is inlined for the wire
            from studio.services.remote_engine import inline_media

            wire = inline_media(body, cwd)
            self.assertTrue(wire["audios"][0].startswith("data:audio/wav;base64,"))
            mode = parse_render_command(list(VIDEO_CMD), cwd).body()
            self.assertEqual(mode["audio"], "generate")
            self.assertNotIn("audios", mode)

    def test_still_is_an_image_request(self):
        with TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            (cwd / "prompt.txt").write_text("portrait", encoding="utf-8")
            req = parse_render_command(IMAGE_CMD, cwd)
        self.assertEqual(req.kind, "image")
        body = req.body()
        self.assertEqual(body["size"], "1536x2720")
        self.assertEqual(body["response_format"], "b64_json")
        self.assertNotIn("crf", body)
        self.assertNotIn("pix_fmt", body)
        # the video-only knobs ride along as options rather than vanishing
        self.assertIn("cfg=1.0", body["options"])

    def test_swap_reference_list(self):
        with TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            (cwd / "prompt.txt").write_text("swap", encoding="utf-8")
            req = parse_render_command(SWAP_CMD, cwd)
        self.assertEqual(req.kind, "video")
        self.assertEqual(req.body()["refs"], ["face.png:0.92mp", "guide.mp4"])

    def test_upscale_input_maps_to_the_video_slot(self):
        req = parse_render_command(UPSCALE_CMD, Path("."))
        body = req.body()
        self.assertEqual(body["videos"], ["clip.mp4"])
        self.assertNotIn("preview", body)
        self.assertIn("upscaler=relayvsr", body["options"])

    def test_non_render_commands_are_refused(self):
        for cmd in (["tela", "doctor"], ["tela", "quantize", "--in", "a"], ["tela"]):
            with self.assertRaises(UnsupportedRemoteCommand):
                parse_render_command(cmd, Path("."))

    def test_missing_prompt_file_is_a_clear_error(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(RemoteEngineError):
                parse_render_command(VIDEO_CMD, Path(tmp))


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.fake = _FakeServe()
        self.addCleanup(self.fake.close)

    def test_health_and_models(self):
        client = RemoteEngineClient(self.fake.url)
        self.assertTrue(client.health()["ok"])
        self.assertEqual(client.models()["data"][0]["id"],
                         "minimax_h3_fl2va_pruned_int8_convrot.safetensors")

    def test_api_key_is_sent_as_bearer(self):
        fake = _FakeServe(require_key="sekret")
        self.addCleanup(fake.close)
        client = RemoteEngineClient(fake.url, "sekret")
        self.assertTrue(client.health()["ok"])
        with self.assertRaises(RemoteEngineError):
            RemoteEngineClient(fake.url, "wrong").models()

    def test_url_without_scheme_is_accepted(self):
        client = RemoteEngineClient(f"127.0.0.1:{self.fake.port}")
        self.assertTrue(client.health()["ok"])

    def test_job_failure_surfaces_the_engine_message(self):
        self.fake.fail = True
        client = RemoteEngineClient(self.fake.url)
        job_id = client.submit_video({"prompt": "x"})
        with self.assertRaises(RemoteEngineError) as ctx:
            client.wait_video(job_id, poll_interval=0.05)
        self.assertIn("OOM", str(ctx.exception))

    def test_image_request_uses_its_own_long_timeout(self):
        # /v1/images/generations only answers when the still is finished, so the 30 s
        # default read timeout killed a healthy 2 MP render over the remote engine.
        client = RemoteEngineClient(self.fake.url)
        seen: dict[str, float] = {}

        def fake_request(method: str, path: str, **kwargs: object) -> None:
            raw = kwargs.get("timeout")
            seen["timeout"] = float(raw) if isinstance(raw, (int, float)) else 0.0
            raise RemoteEngineError("stop here")

        client._request = fake_request  # type: ignore[method-assign]
        with self.assertRaises(RemoteEngineError):
            client.generate_image({"prompt": "x"})
        self.assertGreaterEqual(seen["timeout"], IMAGE_REQUEST_TIMEOUT)


class RunRemoteRenderTests(unittest.TestCase):
    def setUp(self):
        self.fake = _FakeServe()
        self.addCleanup(self.fake.close)

    def _write_prompt(self, tmp: str, text: str = "a lighthouse") -> Path:
        cwd = Path(tmp)
        (cwd / "prompt.txt").write_text(text, encoding="utf-8")
        return cwd

    def test_video_job_round_trip(self):
        with TemporaryDirectory() as tmp:
            cwd = self._write_prompt(tmp)
            cmd = list(VIDEO_CMD)
            cmd[cmd.index("-o") + 1] = str(cwd / "out.mp4")
            seen: list[tuple[str, float]] = []
            logs: list[str] = []
            rc = run_remote_render(
                cmd,
                base_url=self.fake.url,
                cwd=cwd,
                log=logs.append,
                on_progress=lambda status, percent, _job: seen.append((status, percent)),
                poll_interval=0.05,
            )
            out = cwd / "out.mp4"
            self.assertEqual(rc, 0)
            self.assertTrue(out.is_file())
            self.assertEqual(out.read_bytes(), self.fake.video_bytes)
        self.assertEqual(self.fake.submitted[0]["prompt"], "a lighthouse")
        self.assertIn(("completed", 100.0), seen)
        self.assertIn(("in_progress", 40.0), seen)
        self.assertEqual(self.fake.deleted, ["/v1/videos/vid_1"])
        self.assertTrue(any("Remote job vid_1" in line for line in logs))
        self.assertFalse(any("Remote mode: server-pinned" in line and "quant" not in line for line in logs))

    def test_dropped_flags_are_logged(self):
        with TemporaryDirectory() as tmp:
            cwd = self._write_prompt(tmp)
            cmd = list(VIDEO_CMD)
            cmd[cmd.index("-o") + 1] = str(cwd / "out.mp4")
            logs: list[str] = []
            run_remote_render(
                cmd, base_url=self.fake.url, cwd=cwd, log=logs.append, poll_interval=0.05
            )
        self.assertTrue(any("server-pinned" in line and "quant" in line for line in logs))

    def test_cancel_deletes_the_remote_job(self):
        self.fake.fail = False
        with TemporaryDirectory() as tmp:
            cwd = self._write_prompt(tmp)
            cmd = list(VIDEO_CMD)
            cmd[cmd.index("-o") + 1] = str(cwd / "out.mp4")
            calls = {"n": 0}

            def cancel() -> bool:
                calls["n"] += 1
                return calls["n"] >= 1

            with self.assertRaises(RemoteEngineError):
                run_remote_render(
                    cmd,
                    base_url=self.fake.url,
                    cwd=cwd,
                    cancel=cancel,
                    poll_interval=0.05,
                )
        self.assertEqual(self.fake.deleted, ["/v1/videos/vid_1"])
        self.assertFalse((Path(tmp) / "out.mp4").exists())

    def test_local_media_travels_as_data_uris(self):
        with TemporaryDirectory() as tmp:
            cwd = self._write_prompt(tmp)
            ref = cwd / "jon.jpg"
            ref.write_bytes(b"\xff\xd8\xff\xe0jpeg-bytes")
            cmd = list(VIDEO_CMD) + ["--ref", str(ref)]
            cmd[cmd.index("-o") + 1] = str(cwd / "out.mp4")
            rc = run_remote_render(cmd, base_url=self.fake.url, cwd=cwd, poll_interval=0.05)
            self.assertEqual(rc, 0)
        sent = self.fake.submitted[0]["refs"][0]
        self.assertTrue(sent.startswith("data:image/jpeg;base64,"))
        import base64 as _b64

        self.assertEqual(_b64.b64decode(sent.split(",", 1)[1]), b"\xff\xd8\xff\xe0jpeg-bytes")

    def test_inline_media_keeps_suffixes_uris_and_missing_paths(self):
        from studio.services.remote_engine import inline_media

        with TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            img = cwd / "ref.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\n")
            song = cwd / "song.wav"
            song.write_bytes(b"RIFFfake")
            audio = str(song)
            payload = {
                "prompt": "hi",
                "refs": [f"{img}:w0-1", "data:image/png;base64,QUJD", f"{cwd}/nope.png"],
                "images": [{"data": str(img), "size": "736x1312"}],
                "first_frame": str(img),
                "audio": audio,
            }
            out = inline_media(payload, cwd)
        self.assertTrue(out["refs"][0].startswith("data:image/png;base64,"))
        self.assertNotIn(":w0-1", out["refs"][0])  # the ref scope suffix is dropped
        self.assertEqual(out["refs"][1], "data:image/png;base64,QUJD")
        self.assertEqual(out["refs"][2], f"{cwd}/nope.png")
        self.assertTrue(out["images"][0]["data"].startswith("data:image/png;base64,"))
        self.assertEqual(out["images"][0]["size"], "736x1312")
        self.assertTrue(out["first_frame"].startswith("data:image/png;base64,"))
        self.assertEqual(out["prompt"], "hi")
        self.assertTrue(out["audio"].startswith("data:audio/wav;base64,"))
        # a mode word is not a path and must pass through untouched
        self.assertEqual(inline_media({"audio": "generate"}, None)["audio"], "generate")

    def test_image_job_writes_the_decoded_still(self):
        with TemporaryDirectory() as tmp:
            cwd = self._write_prompt(tmp, "a portrait")
            cmd = list(IMAGE_CMD)
            cmd[cmd.index("-o") + 1] = str(cwd / "out.png")
            rc = run_remote_render(cmd, base_url=self.fake.url, cwd=cwd, poll_interval=0.05)
            self.assertEqual(rc, 0)
            self.assertEqual((cwd / "out.png").read_bytes(), self.fake.image_bytes)
        body = self.fake.image_bodies[0]
        self.assertEqual(body["prompt"], "a portrait")
        self.assertEqual(body["response_format"], "b64_json")
        self.assertEqual(self.fake.submitted, [])  # no video job for a still


class RemoteTargetTests(unittest.TestCase):
    def test_local_mode_returns_none(self):
        from studio.services.remote_engine import remote_target

        self.assertIsNone(remote_target({"engine_mode": "local", "engine_url": "http://x:1"}))

    def test_remote_mode_needs_a_url(self):
        from studio.services.remote_engine import remote_target

        self.assertIsNone(remote_target({"engine_mode": "remote", "engine_url": ""}))

    def test_remote_mode_from_config(self):
        from studio.services.remote_engine import remote_target

        target = remote_target(
            {
                "engine_mode": "remote",
                "engine_url": "http://10.32.101.50:8765/",
                "engine_api_key": "k",
                "engine_remote_timeout": 30,
            }
        )
        self.assertEqual(target, ("http://10.32.101.50:8765", "k", 30.0))

    def test_env_overrides_config(self):
        import os
        from unittest.mock import patch
        from studio.services.remote_engine import remote_target

        with patch.dict(
            os.environ,
            {"TELA_ENGINE_MODE": "remote", "TELA_ENGINE_URL": "http://tela:8765",
             "TELA_ENGINE_API_KEY": "from-env"},
            clear=False,
        ):
            target = remote_target({"engine_mode": "local", "engine_url": ""})
        self.assertEqual(target, ("http://tela:8765", "from-env", 0.0))


class RuntimeHookTests(unittest.TestCase):
    """The choke point: TaskManager.run_cmd must hand tela commands to the remote engine."""

    def setUp(self):
        self.fake = _FakeServe()
        self.addCleanup(self.fake.close)

    def test_run_cmd_uses_the_remote_engine_when_configured(self):
        from unittest.mock import patch
        from studio.runtime import TaskManager

        with TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            (cwd / "prompt.txt").write_text("remote please", encoding="utf-8")
            cmd = list(VIDEO_CMD)
            cmd[cmd.index("-o") + 1] = str(cwd / "out.mp4")
            tasks = TaskManager()
            with patch(
                "studio.runtime._remote_engine_target",
                return_value=(self.fake.url, "", 0.0),
            ):
                rc = tasks.run_cmd(cmd, cwd=cwd, capture_tela_hud=True)
            self.assertEqual(rc, 0)
            self.assertTrue((cwd / "out.mp4").is_file())
        self.assertEqual(self.fake.submitted[0]["prompt"], "remote please")
        self.assertTrue(any("[REMOTE]" in line for line in tasks.history))

    def test_non_render_command_falls_back_to_the_local_binary(self):
        from unittest.mock import patch
        from studio.runtime import TaskManager

        tasks = TaskManager()
        with patch(
            "studio.runtime._remote_engine_target", return_value=(self.fake.url, "", 0.0)
        ):
            handled, rc = tasks._run_tela_remote(
                ["/usr/bin/tela", "doctor"], Path("."), (self.fake.url, "", 0.0)
            )
        self.assertFalse(handled)
        self.assertEqual(self.fake.submitted, [])


class RemotePreflightTests(unittest.TestCase):
    """Slice 3: the doctor and the model scan read the far end instead of this machine."""

    def setUp(self):
        self.fake = _FakeServe()
        self.addCleanup(self.fake.close)
        self.env = {
            "TELA_ENGINE_MODE": "remote",
            "TELA_ENGINE_URL": self.fake.url,
            "TELA_ENGINE_API_KEY": "",
        }

    def _env(self):
        from unittest.mock import patch

        return patch.dict("os.environ", self.env, clear=False)

    def test_scan_models_directory_comes_from_the_remote_engine(self):
        from studio.catalog.scanner import scan_models_directory

        with self._env():
            scan = scan_models_directory(None)
        self.assertTrue(scan["remote"])
        self.assertTrue(scan["remote_ready"])
        self.assertEqual(scan["remote_error"], "")
        ids = [d["filename"] for d in scan["available_dit"]]
        self.assertIn("minimax_h3_fl2va_pruned_int8_convrot.safetensors", ids)
        roles = {d["filename"]: d["role"] for d in scan["available_dit"]}
        self.assertEqual(roles["minimax_h3_fl2va_pruned_int8_convrot.safetensors"], "fl2va")
        self.assertEqual(roles["minimax_h3_image-int4.safetensors"], "image")
        precs = {d["filename"]: d["precision"] for d in scan["available_dit"]}
        self.assertEqual(precs["minimax_h3_image-int4.safetensors"], "int4")
        self.assertEqual([u["filename"] for u in scan["available_upscalers"]], ["relayvsr_x2.safetensors"])
        self.assertTrue(scan["ready_for_video"])
        self.assertTrue(scan["ready_for_image"])
        self.assertTrue(scan["ready_for_relayvsr_x2"])

    def test_doctor_reads_health_instead_of_nvidia_smi(self):
        from studio.core.hardware_doctor import run_tela_doctor

        with self._env():
            doc = run_tela_doctor("")
        self.assertTrue(doc["remote"])
        self.assertTrue(doc["remote_ready"])
        self.assertEqual(doc["gpu_name"], "NVIDIA GeForce RTX 3090")
        self.assertEqual(doc["vram_total_gb"], 24.0)
        self.assertEqual(doc["vram_free_gb"], 20.0)
        self.assertEqual(doc["vram_tier"], "high")
        self.assertEqual(doc["tela_version"], "0.5.25")
        self.assertEqual(doc["abi_version"], 5)
        self.assertEqual(doc["remote_jobs_queued"], 0)
        self.assertTrue(doc["remote_vram_loaded"])
        self.assertTrue(doc["tela_exists"])
        self.assertEqual(doc["host_os"], "remote")
        self.assertEqual(
            len(doc["doctor_checkpoints"]), len(self.fake.models_payload["data"])
        )

    def test_unreachable_remote_is_reported_rather_than_faked(self):
        from unittest.mock import patch

        from studio.catalog.scanner import scan_models_directory
        from studio.services.remote_engine import RemoteEngineError, RemoteEngineClient

        dead = "http://127.0.0.1:9"
        with patch.dict("os.environ", {**self.env, "TELA_ENGINE_URL": dead}, clear=False):
            scan = scan_models_directory(None)
        self.assertTrue(scan["remote"])
        self.assertTrue(scan["remote_error"])
        self.assertEqual(scan["available_dit"], [])
        self.assertFalse(scan["ready_for_video"])
        with self.assertRaises(RemoteEngineError):
            RemoteEngineClient(dead, timeout=2.0).health()

    def test_readiness_skips_server_side_models_only_in_remote_mode(self):
        from types import SimpleNamespace

        from studio.compilers.solver_guards import _add_model_readiness
        from studio.services.remote_engine import build_remote_scan

        req = SimpleNamespace(
            checkpoint="auto", text_encoder="auto", lora="", lora2="", extra_loras=[], image_vae="auto"
        )
        remote_scan = build_remote_scan(self.fake.models_payload, self.fake.health_payload, base_url=self.fake.url)
        conflicts: list[dict] = []
        _add_model_readiness(
            conflicts, remote_scan, req, "minimax_h3_fl2va_pruned_int8_convrot.safetensors", "fl2va", ""
        )
        self.assertEqual(conflicts, [])

        # a remote scan that does not list the checkpoint still blocks
        conflicts2: list[dict] = []
        _add_model_readiness(conflicts2, remote_scan, req, "missing.safetensors", "fl2va", "")
        self.assertEqual([c["id"] for c in conflicts2], ["model_dependencies_missing"])

        # the same emptiness locally still complains about the text encoder and VAEs
        local_scan = build_remote_scan(self.fake.models_payload, self.fake.health_payload, base_url="")
        local_scan.pop("remote")
        conflicts3: list[dict] = []
        _add_model_readiness(
            conflicts3, local_scan, req, "minimax_h3_fl2va_pruned_int8_convrot.safetensors", "fl2va", ""
        )
        self.assertEqual([c["id"] for c in conflicts3], ["model_dependencies_missing"])
        self.assertIn("Qwen3-VL", conflicts3[0]["message"])

    def test_compilers_scan_even_without_a_local_models_dir(self):
        from unittest.mock import patch

        from studio.compilers.pipelines import _remote_scan_needed

        with patch.dict("os.environ", {"TELA_ENGINE_MODE": "remote", "TELA_ENGINE_URL": self.fake.url}, clear=False):
            self.assertTrue(_remote_scan_needed())
        with patch.dict("os.environ", {"TELA_ENGINE_MODE": "local"}, clear=False):
            self.assertFalse(_remote_scan_needed())

    def test_local_mode_is_untouched(self):
        from unittest.mock import patch

        from studio.catalog.scanner import scan_models_directory

        with patch.dict("os.environ", {"TELA_ENGINE_MODE": "local"}, clear=False):
            scan = scan_models_directory(None)
        self.assertNotIn("remote", scan)


if __name__ == "__main__":
    unittest.main()
