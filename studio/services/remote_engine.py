# -*- coding: utf-8 -*-
"""Remote engine transport for Tela Studio.

Studio normally spawns the local ``tela`` binary and reads its HUD from stdout. This module
lets the same rendering commands be handed to a ``tela serve`` instance on another host
over HTTP instead, so the workbench can run on a machine that has neither a GPU nor the
weights.

The engine's HTTP contract is documented upstream in ``sfumato-ai/tela``
(``skills/tela/tasks/serve.md``):

- ``POST /v1/videos`` (async, 202) -> ``{"id": "vid_..."}``
- ``GET /v1/videos/{id}`` -> ``status`` (``queued`` | ``in_progress`` | ``completed`` |
  ``failed``), ``progress`` (0..100), ``preview_available``
- ``GET /v1/videos/{id}/content`` -> the finished ``video/mp4``
- ``DELETE /v1/videos/{id}`` -> cancel / free the temporary artefact
- ``POST /v1/images/generations`` (sync) -> ``data[0].b64_json`` or ``url``
- ``GET /health``, ``GET /v1/models``, ``GET /v1/refmods``
- ``Authorization: Bearer <key>`` or ``x-api-key: <key>``

Only the transport changes: Studio still compiles the command, stages the media, checks
the result and muxes locally. Everything that has to be decided at ``tela serve`` startup
is reported back through ``RemoteRequest.dropped`` so the UI can show it as server-pinned
instead of silently ignoring the user's choice.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import base64
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Iterable
import urllib.parse

ENGINE_MODE_LOCAL = "local"
ENGINE_MODE_REMOTE = "remote"

DEFAULT_POLL_INTERVAL = 0.5

#: Flags ``tela serve`` refuses per request (``HttpPolicy::deny``). They must be pinned when
#: the server starts; Studio's value for them is dropped in remote mode and reported.
DENIED_OPTIONS = frozenset({
    "quant", "reset", "preset", "models", "text-encoder", "tokenizer", "act-scales",
    "hessians", "capture-hessians", "format", "hadamard", "device", "encode-cache",
    "preload-codecs", "strict-fastpath", "one-shot", "decode", "vram-budget", "ram-budget",
    "spill-dir", "gpu-limit", "preview", "residency", "cuda-graph", "vae", "video-vae",
    "video-vae-decode", "image-vae", "audio-vae", "dwd-adapter", "plato-key", "prompt-refs",
    "stop-after-step", "stop-preview", "save-request", "av-lambda", "keep-int8-blocks",
    "refiner-residency", "qkv-chunk",
})

#: Flags that describe the local machine rather than the render; dropped without comment.
LOCAL_ONLY_FLAGS = frozenset({"device", "models", "offline"})

#: ``--flag`` -> top-level field on ``POST /v1/videos``.
VIDEO_SCALAR_FIELDS: dict[str, tuple[str, Callable[[str], Any]]] = {
    "checkpoint": ("model", str),
    "size": ("size", str),
    "frames": ("frames", int),
    "seconds": ("seconds", float),
    "seed": ("seed", int),
    "sampler": ("sampler", str),
    "steps": ("steps", int),
    "cfg": ("cfg", float),
    "audio": ("audio", str),
    "crf": ("crf", int),
    "pix-fmt": ("pix_fmt", str),
    "video-codec": ("video_codec", str),
    "video-preset": ("video_preset", str),
    "window-frames": ("window_frames", int),
    "window-overlap": ("window_overlap", int),
    "window-blend": ("window_blend", str),
    "window-rope": ("window_rope", str),
    "first-frame": ("first_frame", str),
    "last-frame": ("last_frame", str),
    "pins": ("pins", str),
    "keyframe-until": ("keyframe_until", float),
    "preview": ("preview", str),
}

#: ``--flag`` -> top-level field that is an array (repeatable on the CLI).
VIDEO_ARRAY_FIELDS: dict[str, str] = {
    "ref": "refs",
    "refmod": "refmods",
}

#: Fields accepted by ``POST /v1/images/generations`` (the sync image endpoint).
IMAGE_FIELDS = frozenset({
    "model", "prompt", "size", "seed", "refs", "images", "videos", "audios", "options",
    "response_format", "output_format", "n",
})

IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})
VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".mkv", ".webm", ".avi"})


class RemoteEngineError(RuntimeError):
    """Any failure talking to the remote engine."""


class UnsupportedRemoteCommand(RemoteEngineError):
    """This command cannot be expressed as an HTTP job (e.g. ``tela doctor``)."""


# --------------------------------------------------------------------------------------
# Command line -> HTTP request
# --------------------------------------------------------------------------------------


@dataclass
class RemoteRequest:
    """One parsed ``tela render`` invocation, ready to be posted."""

    kind: str  # "video" | "image"
    payload: dict[str, Any] = field(default_factory=dict)
    out_path: str = ""
    dropped: dict[str, str] = field(default_factory=dict)
    prompt_file: str = ""

    def body(self) -> dict[str, Any]:
        """Return the JSON body, with ``options`` merged in last."""
        body = {k: v for k, v in self.payload.items() if k != "options"}
        options = list(self.payload.get("options") or [])
        if self.kind == "image":
            # /v1/images/generations takes a narrower field set; anything else Studio
            # passed for a still goes through options so nothing is silently changed.
            spare = {k: v for k, v in body.items() if k not in IMAGE_FIELDS and k != "prompt"}
            for key, value in spare.items():
                if key in DENIED_OPTIONS:
                    continue
                options.append(f"{key}={value}")
            body = {k: v for k, v in body.items() if k in IMAGE_FIELDS}
            body.setdefault("response_format", "b64_json")
        if options:
            body["options"] = options
        return body


def _coerce(value: str, cast: Callable[[str], Any]) -> Any:
    try:
        return cast(value)
    except (TypeError, ValueError):
        return value


def _is_flag(token: str) -> bool:
    return token.startswith("-") and token not in ("-", "--") and not _looks_numeric(token)


def _looks_numeric(token: str) -> bool:
    try:
        float(token)
    except (TypeError, ValueError):
        return False
    return True


def _read_prompt(value: str, cwd: Path | None) -> tuple[str, str]:
    """``tela`` expands ``--prompt @file`` itself; HTTP never does, so read it here."""
    if not value.startswith("@"):
        return value, ""
    raw = value[1:]
    path = Path(raw)
    if not path.is_absolute() and cwd is not None:
        path = cwd / path
    try:
        return path.read_text(encoding="utf-8"), raw
    except OSError as exc:
        raise RemoteEngineError(f"Cannot read prompt file for the remote engine: {path} ({exc})") from exc


def _split_args(tokens: Iterable[str]) -> list[tuple[str, str | None]]:
    """Pair up ``--flag value`` tokens. Studio always passes explicit values."""
    out: list[tuple[str, str | None]] = []
    pending: str | None = None
    for token in tokens:
        if _is_flag(token):
            if pending is not None:
                out.append((pending, None))
            pending = token
            continue
        if pending is not None:
            out.append((pending, token))
            pending = None
            continue
        out.append(("", token))
    if pending is not None:
        out.append((pending, None))
    return out


def parse_render_command(cmd: list[str], cwd: Path | None = None) -> RemoteRequest:
    """Translate a Studio ``tela render ...`` argv into a remote request.

    Raises ``UnsupportedRemoteCommand`` for anything that is not a render invocation.
    """
    if not cmd:
        raise UnsupportedRemoteCommand("empty command")
    tokens = list(cmd[1:])
    if not tokens or tokens[0] != "render":
        sub = tokens[0] if tokens else ""
        raise UnsupportedRemoteCommand(f"tela {sub or '(no subcommand)'} has no remote equivalent")
    tokens = tokens[1:]

    request = RemoteRequest(kind="video")
    payload: dict[str, Any] = {}
    options: list[str] = []
    width: str | None = None
    height: str | None = None
    out_path = ""
    frames: int | None = None

    for flag, value in _split_args(tokens):
        if flag == "":
            continue  # stray bare token
        name = flag.lstrip("-")
        if name in ("o", "output"):
            out_path = value or ""
            continue
        if name in ("i", "input"):
            # Studio's upscale / image-to-video entry point. There is no dedicated HTTP
            # field, so it becomes the first media slot and the caller keeps an eye on it.
            if value:
                suffix = Path(value.split(":")[0]).suffix.lower()
                slot = "videos" if suffix in VIDEO_SUFFIXES else "images"
                payload.setdefault(slot, []).append(value)
            continue
        if name == "prompt":
            text, prompt_file = _read_prompt(value or "", cwd)
            payload["prompt"] = text
            request.prompt_file = prompt_file
            continue
        if name == "prompt-neg":
            text, _ = _read_prompt(value or "", cwd)
            options.append(f"prompt-neg={text}")
            continue
        if name in ("width", "height"):
            if name == "width":
                width = value or ""
            else:
                height = value or ""
            continue
        if name in VIDEO_SCALAR_FIELDS:
            field_name, cast = VIDEO_SCALAR_FIELDS[name]
            coerced = _coerce(value or "", cast)
            if field_name == "frames" and isinstance(coerced, int):
                frames = coerced
            if field_name == "preview":
                payload["preview"] = _normalize_preview(value or "")
            else:
                payload[field_name] = coerced
            continue
        if name in VIDEO_ARRAY_FIELDS:
            payload.setdefault(VIDEO_ARRAY_FIELDS[name], []).append(value or "")
            continue
        if name in LOCAL_ONLY_FLAGS:
            continue
        if name in DENIED_OPTIONS:
            request.dropped[name] = value if value is not None else ""
            continue
        options.append(f"{name}={value}" if value is not None else name)

    if width and height and "size" not in payload:
        payload["size"] = f"{width}x{height}"
    for key in ("refs", "refmods"):
        if key in payload:
            # /v1/refmods is a read-only listing; refmods ride as options instead.
            if key == "refmods":
                for item in payload.pop(key):
                    options.append(f"refmod={item}")
            # refs stay as an array field

    suffix = Path(out_path).suffix.lower() if out_path else ""
    if suffix in IMAGE_SUFFIXES or frames == 1:
        request.kind = "image"

    if options:
        payload["options"] = options
    request.payload = payload
    request.out_path = out_path
    return request


def _normalize_preview(value: str) -> str:
    """``--preview linear:scale=1`` -> ``linear:scale=1``; keep the engine's own grammar."""
    return value.strip() or "auto"


# --------------------------------------------------------------------------------------
# HTTP client
# --------------------------------------------------------------------------------------


class RemoteEngineClient:
    """Thin ``tela serve`` client using only ``requests`` (already a Studio dependency)."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        *,
        timeout: float = 30.0,
        session: Any | None = None,
    ) -> None:
        cleaned = (base_url or "").strip().rstrip("/")
        if not cleaned:
            raise RemoteEngineError("Remote engine URL is empty")
        if "://" not in cleaned:
            cleaned = f"http://{cleaned}"
        self.base_url = cleaned
        self.api_key = (api_key or "").strip()
        self.timeout = timeout
        self._session = session

    # -- plumbing ----------------------------------------------------------------------

    def _requests(self) -> Any:
        try:
            import requests  # imported lazily so the module imports without it
        except ImportError as exc:  # pragma: no cover - Studio always ships requests
            raise RemoteEngineError("the requests package is required for the remote engine") from exc
        return requests

    def _session_obj(self) -> Any:
        if self._session is None:
            self._session = self._requests().Session()
        return self._session

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            headers.update(extra)
        return headers

    def _url(self, path: str) -> str:
        return urllib.parse.urljoin(self.base_url + "/", path.lstrip("/"))

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        session = self._session_obj()
        headers = self._headers(kwargs.pop("headers", None))
        kwargs.setdefault("timeout", self.timeout)
        try:
            response = session.request(method, self._url(path), headers=headers, **kwargs)
        except Exception as exc:  # requests.RequestException and friends
            raise RemoteEngineError(f"{method} {path} failed: {exc}") from exc
        if response.status_code == 401:
            raise RemoteEngineError("remote engine rejected the API key (401)")
        if response.status_code >= 400:
            detail = _error_detail(response)
            raise RemoteEngineError(f"{method} {path} -> HTTP {response.status_code}: {detail}")
        return response

    def _json(self, method: str, path: str, **kwargs: Any) -> Any:
        response = self._request(method, path, **kwargs)
        try:
            return response.json()
        except ValueError as exc:
            raise RemoteEngineError(f"{method} {path} returned invalid JSON") from exc

    # -- discovery ---------------------------------------------------------------------

    def health(self) -> dict[str, Any]:
        return self._json("GET", "/health")

    def models(self) -> dict[str, Any]:
        return self._json("GET", "/v1/models")

    def refmods(self) -> dict[str, Any]:
        return self._json("GET", "/v1/refmods")

    def free(self) -> dict[str, Any]:
        return self._json("POST", "/free", data=b"")

    # -- video jobs --------------------------------------------------------------------

    def submit_video(self, body: dict[str, Any]) -> str:
        data = json.dumps(body).encode("utf-8")
        payload = self._json(
            "POST", "/v1/videos", data=data, headers={"Content-Type": "application/json"}
        )
        job_id = (payload or {}).get("id")
        if not job_id:
            raise RemoteEngineError(f"/v1/videos returned no job id: {payload!r}")
        return str(job_id)

    def get_video(self, job_id: str) -> dict[str, Any]:
        return self._json("GET", f"/v1/videos/{job_id}")

    def delete_video(self, job_id: str) -> None:
        try:
            self._request("DELETE", f"/v1/videos/{job_id}")
        except RemoteEngineError:
            pass  # best effort: the server expires jobs on its own

    def wait_video(
        self,
        job_id: str,
        *,
        on_progress: Callable[[str, float, dict[str, Any]], None] | None = None,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        timeout: float | None = None,
        cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Poll ``GET /v1/videos/{id}`` until the job finishes.

        ``on_progress(status, percent, payload)`` is called on every change.
        Returns the final job payload. Raises ``RemoteEngineError`` on failure/cancel.
        """
        started = time.monotonic()
        last_percent = -1.0
        while True:
            job = self.get_video(job_id)
            status = str(job.get("status") or job.get("state") or "").lower()
            try:
                percent = float(job.get("progress") or 0.0)
            except (TypeError, ValueError):
                percent = 0.0
            if on_progress is not None and percent != last_percent:
                last_percent = percent
                on_progress(status, percent, job)
            if status in ("completed", "succeeded", "success"):
                return job
            if status in ("failed", "error", "cancelled", "canceled"):
                raise RemoteEngineError(
                    _job_error_text(job) or f"remote job {job_id} {status}"
                )
            if cancel is not None and cancel():
                raise RemoteEngineError("cancelled")
            if timeout is not None and (time.monotonic() - started) > timeout:
                raise RemoteEngineError(f"remote job {job_id} timed out after {timeout:.0f}s")
            time.sleep(max(0.05, poll_interval))

    def download_video(self, job_id: str, dest: Path) -> Path:
        response = self._request("GET", f"/v1/videos/{job_id}/content", stream=True)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        try:
            with open(tmp, "wb") as handle:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    if chunk:
                        handle.write(chunk)
            os.replace(tmp, dest)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
        return dest

    # -- images ------------------------------------------------------------------------

    def generate_image(self, body: dict[str, Any]) -> bytes:
        response = self._request(
            "POST",
            "/v1/images/generations",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            payload = response.json()
        except ValueError as exc:
            raise RemoteEngineError("/v1/images/generations returned invalid JSON") from exc
        item = ((payload or {}).get("data") or [{}])[0]
        b64 = item.get("b64_json")
        if b64:
            return base64.b64decode(b64)
        url = item.get("url")
        if url:
            parsed = urllib.parse.urlparse(url)
            path = parsed.path if parsed.scheme else url
            return self._request("GET", path).content
        raise RemoteEngineError(f"/v1/images/generations returned no image: {payload!r}")


def _error_detail(response: Any) -> str:
    try:
        payload = response.json()
    except Exception:
        return (response.text or "").strip()[:300]
    error = payload.get("error") if isinstance(payload, dict) else None
    if isinstance(error, dict):
        return str(error.get("message") or error.get("code") or error)
    if error:
        return str(error)
    return json.dumps(payload)[:300]


def _job_error_text(job: dict[str, Any]) -> str:
    error = job.get("error")
    if isinstance(error, dict):
        return str(error.get("message") or error)
    if error:
        return str(error)
    return str(job.get("failure_reason") or job.get("message") or "")


# --------------------------------------------------------------------------------------
# argv -> result
# --------------------------------------------------------------------------------------


def remote_target(cfg: dict[str, Any] | None = None) -> tuple[str, str, float] | None:
    """Return ``(base_url, api_key, timeout)`` when Studio should use a remote engine.

    ``None`` means the local binary. ``TELA_ENGINE_MODE`` / ``TELA_ENGINE_URL`` /
    ``TELA_ENGINE_API_KEY`` override the stored settings, which is how a container on the
    cluster is pointed at the box that owns the GPU without editing config.
    """
    cfg = cfg or {}
    mode = (os.environ.get("TELA_ENGINE_MODE") or cfg.get("engine_mode") or ENGINE_MODE_LOCAL)
    url = (os.environ.get("TELA_ENGINE_URL") or cfg.get("engine_url") or "").strip()
    key = (os.environ.get("TELA_ENGINE_API_KEY") or cfg.get("engine_api_key") or "").strip()
    if str(mode).strip().lower() != ENGINE_MODE_REMOTE or not url:
        return None
    try:
        timeout = float(cfg.get("engine_remote_timeout") or 0)
    except (TypeError, ValueError):
        timeout = 0.0
    return url.rstrip("/"), key, max(0.0, timeout)


def run_remote_render(
    cmd: list[str],
    *,
    base_url: str,
    api_key: str = "",
    cwd: Path | None = None,
    log: Callable[[str], None] | None = None,
    on_progress: Callable[[str, float, dict[str, Any]], None] | None = None,
    cancel: Callable[[], bool] | None = None,
    poll_interval: float = DEFAULT_POLL_INTERVAL,
    timeout: float | None = None,
    client: RemoteEngineClient | None = None,
) -> int:
    """Run a Studio ``tela render`` command against a remote ``tela serve``.

    Mirrors the contract of ``TaskManager.run_cmd``: 0 on success, non-zero on failure.
    The finished artefact is written to the command's ``-o`` path so Studio's existing
    finalise / gallery logic works unchanged.
    """
    request = parse_render_command(cmd, cwd)
    if request.dropped and log is not None:
        pairs = ", ".join(f"{k}={v or 'on'}" for k, v in request.dropped.items())
        log(f"Remote mode: server-pinned settings ignored for this job: {pairs}")
    engine = client or RemoteEngineClient(base_url, api_key)
    dest = Path(request.out_path)
    if not dest.is_absolute() and cwd is not None:
        dest = Path(cwd) / dest

    if request.kind == "image":
        data = engine.generate_image(request.body())
        if not request.out_path:
            raise RemoteEngineError("image job has no output path")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        if log is not None:
            log(f"Remote image written to {dest}")
        return 0

    job_id = engine.submit_video(request.body())
    if log is not None:
        log(f"Remote job {job_id} queued on {engine.base_url}")
    try:
        engine.wait_video(
            job_id,
            on_progress=on_progress,
            poll_interval=poll_interval,
            timeout=timeout,
            cancel=cancel,
        )
        if not request.out_path:
            raise RemoteEngineError("video job has no output path")
        engine.download_video(job_id, dest)
    finally:
        engine.delete_video(job_id)
    if log is not None:
        log(f"Remote job {job_id} finished -> {dest}")
    return 0
