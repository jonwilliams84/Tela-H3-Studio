# -*- coding: utf-8 -*-
"""Task runtime manager, live HUD ANSI parser, and elapsed-time formatting."""

from __future__ import annotations

from collections import deque
import datetime
import io
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time
import traceback
from typing import Any

from fastapi import HTTPException

from studio.core.context import (
    ANSI_RE,
    BEST_TELA_VERSION,
    BIN_DIR,
    DEBUG_LOG_FILE,
    HUD_DOWN_RE,
    HUD_EL,
    HUD_HIDE_CURSOR,
    HUD_SHOW_CURSOR,
    HUD_UP_RE,
    ROOT_DIR,
    STUDIO_VERSION,
    app_attr,
    ensure_tela_library_path,
    no_window_flags,
    tela_working_dir,
)
from studio.core.hardware_doctor import inject_nvidia_cuda_paths


def fmt_elapsed(sec: float) -> str:
    """Formats elapsed duration in seconds cleanly (e.g. 48.2 秒 / 5 分 12 秒 / 1 小时 04 分)."""
    try:
        sec = max(0.0, float(sec))
    except (TypeError, ValueError):
        return "-"
    if sec < 60:
        return f"{sec:.1f} 秒"
    total = int(round(sec))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h} 小时 {m:02d} 分"
    return f"{m} 分 {s:02d} 秒"


def _remote_engine_target() -> tuple[str, str, float] | None:
    """``(base_url, api_key, timeout)`` when Studio is set to drive a remote engine.

    Reads the stored settings (``engine_mode`` / ``engine_url`` / ``engine_api_key``), with
    ``TELA_ENGINE_MODE`` / ``TELA_ENGINE_URL`` / ``TELA_ENGINE_API_KEY`` taking precedence so
    a container can be pointed at the GPU host without touching the config file.
    """
    override = app_attr("remote_engine_target", None)
    if override is not None:
        return override()
    try:
        from studio.services.remote_engine import remote_target
    except ImportError:
        return None
    load_cfg = app_attr("load_config", None)
    if load_cfg is None:
        try:
            from studio.core.config_store import load_config as load_cfg
        except ImportError:
            return None
    try:
        cfg = load_cfg()
    except Exception:
        return None
    return remote_target(cfg if isinstance(cfg, dict) else {})


class TelaHudParser:
    """Stateful virtual-screen ANSI HUD parser for sfumato-ai/tela `--preview on`.

    Handles full-frame redraws (`\\x1b[NA\\r` + N lines), in-place single-row patches
    (`\\x1b[NA\\r<row>\\x1b[NB\\r` emitted by tela v0.4.x preview.cpp), Windows CRLF
    (`\\r\\n`) vs Unix LF (`\\n`) line endings, cursor hide/show delimiters
    (`\\x1b[?25l` / `\\x1b[?25h`), and pre-HUD single-line status updates (`\\r...\\x1b[K`),
    without swallowing normal log lines or wiping HUD rows.
    """

    def __init__(
        self,
        on_hud: Any,
        on_status: Any,
        on_log: Any,
        *,
        emit_interval: float = 0.08,
    ) -> None:
        self.on_hud = on_hud
        self.on_status = on_status
        self.on_log = on_log
        self.emit_interval = emit_interval
        self.in_hud = False
        self.rows: list[str] = []
        self.cursor = 0
        self.buf = ""
        self.last_emit = 0.0
        self._dirty = False
        self._cr_wrote_row = False
        self._pending_cr_log = ""

    def _write_row(self, row: str, *, advance: bool) -> None:
        if self.cursor < 0:
            self.cursor = 0
        while len(self.rows) < self.cursor:
            self.rows.append("")
        if self.cursor < len(self.rows):
            self.rows[self.cursor] = row
        else:
            self.rows.append(row)
        if advance:
            self.cursor += 1
        self._dirty = True

    def _maybe_emit(self, *, force: bool = False) -> None:
        if not self._dirty or not self.rows:
            return
        now = time.monotonic()
        if force or self.cursor >= len(self.rows) or (now - self.last_emit) >= self.emit_interval:
            self.on_hud(list(self.rows))
            self.last_emit = now
            self._dirty = False

    def _enter_hud(self) -> None:
        self.in_hud = True
        self.rows = []
        self.cursor = 0
        self._dirty = False
        self._cr_wrote_row = False
        self._pending_cr_log = ""
        self.on_status("")

    def _exit_hud(self) -> None:
        self._maybe_emit(force=True)
        self.in_hud = False
        self._cr_wrote_row = False
        self.on_status("")

    def feed_char(self, ch: str) -> None:
        if ch == "\n":
            line = self.buf
            self.buf = ""
            pending_log = self._pending_cr_log
            self._pending_cr_log = ""
            cr_wrote = self._cr_wrote_row
            self._cr_wrote_row = False

            if HUD_HIDE_CURSOR in line:
                self._enter_hud()
                line = line.replace(HUD_HIDE_CURSOR, "")
                cr_wrote = False
            m_up = HUD_UP_RE.search(line)
            if m_up:
                if not self.in_hud:
                    self.in_hud = True
                    self.on_status("")
                self.cursor = max(0, self.cursor - int(m_up.group(1)))
                line = HUD_UP_RE.sub("", line).lstrip("\r")
                cr_wrote = False
                if not line:
                    return
            has_show = HUD_SHOW_CURSOR in line
            if has_show:
                line = line.replace(HUD_SHOW_CURSOR, "")
            if self.in_hud:
                row = line.replace(HUD_EL, "").rstrip("\r")
                if cr_wrote and not row:
                    # Windows CRLF (`<row>\r\n`): `\r` already wrote this row; `\n` only advances cursor
                    self.cursor += 1
                elif row or not has_show:
                    self._write_row(row, advance=True)
                self._maybe_emit(force=has_show)
            else:
                if not line and pending_log:
                    line = pending_log
                clean_chunk = line.replace(HUD_EL, "").rstrip("\r")
                if clean_chunk.strip():
                    self.on_log(clean_chunk, preserve_ansi=True)
            if has_show:
                self._exit_hud()
            return

        if ch == "\r":
            seg = self.buf
            self.buf = ""
            self._cr_wrote_row = False
            self._pending_cr_log = ""
            if HUD_HIDE_CURSOR in seg:
                self._enter_hud()
                seg = seg.replace(HUD_HIDE_CURSOR, "")
            has_show = HUD_SHOW_CURSOR in seg
            if has_show:
                seg = seg.replace(HUD_SHOW_CURSOR, "")

            # In-place single-row patch: \x1b[NA\r<content>\x1b[NB\r
            m_up = HUD_UP_RE.search(seg)
            m_down = HUD_DOWN_RE.search(seg)
            if m_up and not m_down:
                if not self.in_hud:
                    self.in_hud = True
                    self.on_status("")
                self.cursor = max(0, self.cursor - int(m_up.group(1)))
                rest = HUD_UP_RE.sub("", seg).replace(HUD_EL, "")
                if rest:
                    self._write_row(rest, advance=False)
                    self._cr_wrote_row = True
                    self._maybe_emit(force=True)
            elif m_down and self.in_hud:
                if m_up:
                    self.cursor = max(0, self.cursor - int(m_up.group(1)))
                    seg = HUD_UP_RE.sub("", seg)
                    m_down = HUD_DOWN_RE.search(seg)
                before = seg[: m_down.start()] if m_down else seg
                row = before.replace(HUD_EL, "")
                if row:
                    self._write_row(row, advance=False)
                if m_down:
                    self.cursor = min(len(self.rows), self.cursor + int(m_down.group(1)))
                self._maybe_emit(force=True)
            elif self.in_hud:
                has_el = HUD_EL in seg
                row = seg.replace(HUD_EL, "")
                if row or has_el:
                    self._write_row(row, advance=False)
                    self._cr_wrote_row = True
                    self._maybe_emit(force=False)
            elif HUD_EL in seg:
                status_txt = seg.replace(HUD_EL, "")
                self.on_status(status_txt if status_txt.strip() else "")
            elif seg.strip():
                # Defer non-HUD text before `\r`: if followed by `\n` (Windows CRLF), emit as normal log
                self._pending_cr_log = seg

            if has_show:
                self._exit_hud()
            return

        # Any regular character cancels a pending CRLF continuation
        self._cr_wrote_row = False
        self._pending_cr_log = ""
        self.buf += ch
        if self.buf.endswith(HUD_HIDE_CURSOR):
            self.buf = self.buf[: -len(HUD_HIDE_CURSOR)]
            self._enter_hud()
        elif self.buf.endswith(HUD_SHOW_CURSOR):
            prefix = self.buf[: -len(HUD_SHOW_CURSOR)].replace(HUD_EL, "")
            self.buf = ""
            if self.in_hud and prefix:
                self._write_row(prefix, advance=True)
            self._exit_hud()
        elif not self.in_hud and self.buf.endswith(HUD_EL):
            status_txt = self.buf[: -len(HUD_EL)]
            self.on_status(status_txt if status_txt.strip() else "")
            self.buf = ""

    def feed(self, text: str) -> None:
        for ch in text:
            self.feed_char(ch)

    def flush(self) -> None:
        rem = self.buf or self._pending_cr_log
        self.buf = ""
        self._pending_cr_log = ""
        self._cr_wrote_row = False
        if rem.strip():
            if self.in_hud:
                self._write_row(rem.replace(HUD_EL, ""), advance=True)
            else:
                self.on_log(rem.replace(HUD_EL, ""), preserve_ansi=True)
        self._maybe_emit(force=True)


_HUD_MILESTONE_RE = re.compile(
    r"\b(step\s+\d+/\d+|done\s+\d+/\d+|encode|decode|calibrate|loading)\b",
    re.IGNORECASE,
)


class TaskManager:
    """Global task runner & live log/HUD broadcaster (single-GPU serial execution)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.running = False
        self.task_type = ""
        self.title = ""
        self.progress_text = ""
        self.last_result: dict[str, Any] | None = None
        self.download_items: list[dict[str, str]] = []
        self.last_error: str = ""
        self.started_at: float = 0.0
        self.elapsed_sec: float = 0.0
        self.proc: subprocess.Popen[str] | None = None
        self.cancel_flag = False
        self.history: deque[str] = deque(maxlen=2000)
        self.hud_lines: list[str] = []
        self.hud_status: str = ""
        self._last_hud_milestone: str = ""
        self.subscribers: list[queue.Queue[dict[str, Any]]] = []

    def _record_hud_milestone(self, plain: str) -> None:
        cleaned = " ".join((plain or "").split())
        if not cleaned:
            return
        m = _HUD_MILESTONE_RE.search(cleaned)
        if not m:
            return
        key = m.group(1).lower()
        if key != self._last_hud_milestone:
            self._last_hud_milestone = key
            self.log(f"[Tela] {cleaned[:160]}")

    def _broadcast(self, payload: dict[str, Any]) -> None:
        for q in list(self.subscribers):
            try:
                q.put_nowait(payload)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(payload)
                except Exception:
                    pass

    def update_hud(self, lines: list[str]) -> None:
        self.hud_lines = list(lines)
        qctrl = app_attr("QUEUE_CTRL")
        for raw_ln in lines:
            plain = ANSI_RE.sub("", raw_ln).replace("▀", "").strip()
            if plain and _HUD_MILESTONE_RE.search(plain):
                self.progress_text = plain[:140]
                if qctrl is not None:
                    qctrl.update_active_progress(self.progress_text)
                self._record_hud_milestone(plain)
                break
        self._broadcast({"hud_lines": self.hud_lines})

    def update_hud_status(self, raw_line: str) -> None:
        self.hud_status = raw_line
        plain = ANSI_RE.sub("", raw_line).strip()
        if plain:
            self.progress_text = plain[:140]
            qctrl = app_attr("QUEUE_CTRL")
            if qctrl is not None:
                qctrl.update_active_progress(self.progress_text)
            self._record_hud_milestone(plain)
        self._broadcast({"hud_status": self.hud_status})

    def _append_log_line(self, line: str, preserve_ansi: bool = False, raw_msg: str = "") -> None:
        with self.lock:
            self.history.append(line)
        debug_log_file = app_attr("DEBUG_LOG_FILE", DEBUG_LOG_FILE)
        try:
            with open(debug_log_file, "a", encoding="utf-8") as lf:
                lf.write(line + "\n")
        except OSError:
            pass
        payload: dict[str, Any] = {"line": line}
        if preserve_ansi and "\x1b[" in raw_msg:
            prefix = line[: len(line) - len(ANSI_RE.sub("", raw_msg).rstrip("\r\n"))]
            payload["ansi"] = f"{prefix}{raw_msg.rstrip(chr(13) + chr(10))}"
        self._broadcast(payload)

    def log(self, msg: str, is_progress_cr: bool = False, preserve_ansi: bool = False) -> None:
        clean = ANSI_RE.sub("", msg).rstrip("\r\n")
        if not clean.strip():
            return
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        prefix = f"[{ts}] [进度] " if is_progress_cr else f"[{ts}] "
        line = f"{prefix}{clean}"
        self.progress_text = clean[:140]
        qctrl = app_attr("QUEUE_CTRL")
        if qctrl is not None:
            qctrl.update_active_progress(self.progress_text)
        self._append_log_line(line, preserve_ansi=preserve_ansi, raw_msg=msg)
        low = clean.lower()
        if "context windowing enabled" in low:
            self._append_log_line(
                f"{prefix}⚠ 提示：tela 引擎因显存预算上限自动切分了时间窗，建议提高显存预设、减少参考图或降低分辨率，或用 || 分段写作避免重复。"
            )
        elif "using the full prompt for all" in low or "last beat will repeat" in low:
            self._append_log_line(
                f"{prefix}⚠ 提示：当前时间窗数多于 || 提示词段数，多出窗口将复用原提示词；长视频建议用 || 拆分各段剧情。"
            )

    def _begin_task_runtime(self, task_type: str, title: str, *, preserve_debug_log: bool = False) -> None:
        with self.lock:
            self.running = True
            self.task_type = task_type
            self.title = title
            self.progress_text = "正在启动..."
            self.last_error = ""
            self.last_result = None
            self.download_items = []
            self.started_at = time.monotonic()
            self.elapsed_sec = 0.0
            self.cancel_flag = False
            self.history.clear()
            self.hud_lines = []
            self.hud_status = ""
            self._last_hud_milestone = ""
            self._broadcast({"clear_hud": True})
            studio_ver = app_attr("STUDIO_VERSION", STUDIO_VERSION)
            debug_log_file = app_attr("DEBUG_LOG_FILE", DEBUG_LOG_FILE)
            try:
                header = f"=== Tela Studio v{studio_ver} Debug Log ({datetime.datetime.now().isoformat()}) ===\n"
                if preserve_debug_log and debug_log_file.is_file():
                    with open(debug_log_file, "a", encoding="utf-8") as lf:
                        lf.write(f"\n=== Queue Task: {title} ({datetime.datetime.now().isoformat()}) ===\n")
                else:
                    debug_log_file.write_text(header, encoding="utf-8")
            except OSError:
                pass

    def run_queued_render(self, item: dict[str, Any]) -> dict[str, Any]:
        """Execute one queued creative render task synchronously inside BatchQueueController's pump thread."""
        title = str(item.get("title") or "渲染任务")
        kind = str(item.get("kind") or "generate")
        target_fn = item.get("_fn")
        target_args = item.get("_args") or ()
        self._begin_task_runtime("generate", title, preserve_debug_log=bool(item.get("_pump_continuing")))
        self._broadcast({"queue_event": "start", "task_id": item.get("id", ""), "title": title})
        self.log(f"▶ 开始任务：{title} (类型={kind})")
        self.log(f"[调试信息] Python={sys.executable} | 工作目录={app_attr('ROOT_DIR', ROOT_DIR)}")
        status = "done"
        try:
            res = target_fn(*target_args)
            if self.cancel_flag:
                status = "canceled"
                self.last_error = "任务已手动取消"
                self.log("⏹ 任务已由用户手动取消。")
            else:
                self.last_result = res or {"ok": True}
                if self.started_at:
                    self.elapsed_sec = round(time.monotonic() - self.started_at, 1)
                elapsed_text = fmt_elapsed(self.elapsed_sec)
                self.log(f"✅ 任务完成：{title}（总耗时 {elapsed_text}）")
        except RuntimeError as exc:
            status = "canceled" if self.cancel_flag else "failed"
            self.last_error = "任务已手动取消" if self.cancel_flag else str(exc)
            self.log(f"❌ 任务未完成：{self.last_error}")
        except Exception as exc:
            status = "canceled" if self.cancel_flag else "failed"
            self.last_error = "任务已手动取消" if self.cancel_flag else str(exc)
            self.log(f"❌ 程序内部异常：{self.last_error}")
            for tb_line in traceback.format_exc().splitlines():
                if tb_line.strip():
                    self.log(f"  [Traceback] {tb_line}")
        finally:
            with self.lock:
                self.proc = None
                self.running = False
                if self.started_at:
                    self.elapsed_sec = round(time.monotonic() - self.started_at, 1)
                elapsed_text = fmt_elapsed(self.elapsed_sec)
                if self.last_error:
                    self.progress_text = f"总耗时 {elapsed_text} · 已中止"
                else:
                    self.progress_text = f"总耗时 {elapsed_text}"
        return {
            "status": status,
            "result": self.last_result,
            "error": self.last_error,
            "elapsed_sec": self.elapsed_sec,
            "elapsed_text": fmt_elapsed(self.elapsed_sec),
            "progress_text": self.progress_text,
        }

    def start_task(self, task_type: str, title: str, target_fn, *args) -> None:
        """Exclusive entry point for system maintenance tasks (env_fix / download / quantize / update)."""
        qctrl = app_attr("QUEUE_CTRL")
        if qctrl is not None:
            try:
                qctrl.acquire_system_task(title)
            except RuntimeError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        with self.lock:
            if self.running:
                if qctrl is not None:
                    qctrl.release_system_task()
                raise HTTPException(status_code=409, detail=f"当前正在执行任务：{self.title}，请等待完成或先点击停止。")
        self._begin_task_runtime(task_type, title)

        def wrapper() -> None:
            self.log(f"▶ 开始任务：{title} (类型={task_type})")
            self.log(f"[调试信息] Python={sys.executable} | 工作目录={app_attr('ROOT_DIR', ROOT_DIR)}")
            try:
                res = target_fn(*args)
                if self.cancel_flag:
                    self.last_error = "任务已手动取消"
                    self.log("⏹ 任务已由用户手动取消。")
                else:
                    self.last_result = res or {"ok": True}
                    if self.started_at:
                        self.elapsed_sec = round(time.monotonic() - self.started_at, 1)
                    elapsed_text = fmt_elapsed(self.elapsed_sec)
                    self.log(f"✅ 任务完成：{title}（总耗时 {elapsed_text}）")
            except RuntimeError as exc:
                if self.cancel_flag:
                    self.last_error = "任务已手动取消"
                    self.log("⏹ 任务已由用户手动取消。")
                else:
                    self.last_error = str(exc)
                    self.log(f"❌ 任务未完成：{exc}")
            except Exception as exc:
                if self.cancel_flag:
                    self.last_error = "任务已手动取消"
                    self.log("⏹ 任务已由用户手动取消。")
                else:
                    self.last_error = str(exc)
                    self.log(f"❌ 程序内部异常：{exc}")
                    for tb_line in traceback.format_exc().splitlines():
                        if tb_line.strip():
                            self.log(f"  [Traceback] {tb_line}")
            finally:
                with self.lock:
                    self.proc = None
                    for item in self.download_items:
                        if item["state"] in ("downloading", "verifying"):
                            item["state"] = "cancelled" if self.cancel_flag else "failed"
                    self.running = False
                    if self.started_at:
                        self.elapsed_sec = round(time.monotonic() - self.started_at, 1)
                    if self.last_error:
                        self.progress_text = f"总耗时 {fmt_elapsed(self.elapsed_sec)} · 已中止"
                    else:
                        self.progress_text = f"总耗时 {fmt_elapsed(self.elapsed_sec)}"
                if qctrl is not None:
                    qctrl.release_system_task()

        threading.Thread(target=wrapper, daemon=True).start()

    def set_download_item(self, model_id: str, **fields: str) -> None:
        with self.lock:
            for item in self.download_items:
                if item["id"] == model_id:
                    item.update(fields)
                    break

    def download_snapshot(self) -> list[dict[str, str]]:
        with self.lock:
            return [dict(item) for item in self.download_items]

    def run_cmd(
        self,
        cmd: list[str],
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        capture_tela_hud: bool = False,
    ) -> int:
        if self.cancel_flag:
            raise RuntimeError("任务已取消")
        os_mod = app_attr("os", os)
        subproc_mod = app_attr("subprocess", subprocess)
        cmd0_name = Path(cmd[0]).name.lower() if cmd else ""
        if cwd is not None:
            work_cwd = cwd
        elif cmd0_name in ("tela", "tela.exe"):
            work_cwd = app_attr("tela_working_dir", tela_working_dir)(
                tela_exe=Path(cmd[0]),
                bin_dir=app_attr("BIN_DIR", BIN_DIR),
            )
        else:
            work_cwd = app_attr("BIN_DIR", BIN_DIR)
        cmd_display = " ".join(f'"{c}"' if (" " in c and not c.startswith('"')) else c for c in cmd)
        self.log(f"[CMD] {cmd_display}")
        if env:
            env_summary = ", ".join(f"{k}={v}" for k, v in env.items() if v != "")
            if env_summary:
                self.log(f"[ENV] {env_summary}")

        app_attr("inject_nvidia_cuda_paths", inject_nvidia_cuda_paths)()
        if cmd0_name in ("tela", "tela.exe"):
            remote_target = _remote_engine_target()
            if remote_target is not None:
                handled, rc = self._run_tela_remote(cmd, Path(work_cwd), remote_target)
                if handled:
                    self.log(f"[EXIT] 子进程退出码: {rc}")
                    return rc
        merged_env = dict(os_mod.environ)
        if os_mod.name != "nt":
            app_attr("ensure_tela_library_path", ensure_tela_library_path)(
                tela_exe=Path(cmd[0]) if cmd0_name in ("tela", "tela.exe") else None,
                env=merged_env,
                os_name=os_mod.name,
            )
        merged_env["PYTHONUNBUFFERED"] = "1"
        merged_env["PYTHONUTF8"] = "1"
        merged_env["PYTHONIOENCODING"] = "utf-8"
        merged_env["NO_COLOR"] = "1"
        merged_env["PIP_PROGRESS_BAR"] = "on"
        merged_env["TQDM_MININTERVAL"] = "1.0"
        if env:
            for k, v in env.items():
                if v == "":
                    merged_env.pop(k, None)
                else:
                    merged_env[k] = v

        stage_fn = app_attr("_stage_tela_cmd_for_windows")
        if stage_fn is None:
            try:
                from studio.services.generation_runner import _stage_tela_cmd_for_windows as stage_fn
            except ImportError:
                stage_fn = None
        if stage_fn is not None:
            exec_cmd, staged_files = stage_fn(cmd)
        else:
            exec_cmd, staged_files = list(cmd), []
        creationflags = app_attr("no_window_flags", no_window_flags)(subproc_mod, os_mod)
        try:
            if capture_tela_hud:
                proc = subproc_mod.Popen(
                    exec_cmd,
                    cwd=str(work_cwd),
                    env=merged_env,
                    stdout=subproc_mod.PIPE,
                    stderr=subproc_mod.STDOUT,
                    bufsize=0,
                    creationflags=creationflags,
                )
                assert proc.stdout is not None
                stream = io.TextIOWrapper(proc.stdout, encoding="utf-8", errors="replace", newline="")
            else:
                proc = subproc_mod.Popen(
                    exec_cmd,
                    cwd=str(work_cwd),
                    env=merged_env,
                    stdout=subproc_mod.PIPE,
                    stderr=subproc_mod.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    creationflags=creationflags,
                )
                assert proc.stdout is not None
                stream = proc.stdout
            with self.lock:
                if self.cancel_flag:
                    if proc.poll() is None:
                        proc.terminate()
                    raise RuntimeError("任务已取消")
                self.proc = proc

            buf = ""
            last_cr_emit = 0.0
            hud_parser = (
                TelaHudParser(
                    on_hud=self.update_hud,
                    on_status=self.update_hud_status,
                    on_log=self.log,
                )
                if capture_tela_hud
                else None
            )
            while True:
                ch = stream.read(1)
                if not ch:
                    if hud_parser is not None:
                        hud_parser.flush()
                    elif buf.strip():
                        self.log(buf, preserve_ansi=False)
                    break

                if hud_parser is not None:
                    hud_parser.feed_char(ch)
                else:
                    if ch == "\n":
                        if buf.strip():
                            self.log(buf, is_progress_cr=False)
                        buf = ""
                    elif ch == "\r":
                        now = time.monotonic()
                        if buf.strip() and (now - last_cr_emit >= 0.9 or "100%" in buf):
                            self.log(buf, is_progress_cr=True)
                            last_cr_emit = now
                        buf = ""
                    else:
                        buf += ch

                if self.cancel_flag and proc.poll() is None:
                    proc.terminate()
                    break

            if capture_tela_hud and self.hud_lines:
                summary_parts = [ANSI_RE.sub("", ln).replace("▀", "").strip() for ln in self.hud_lines]
                summary_parts = [s for s in summary_parts if s]
                if summary_parts:
                    debug_log_file = app_attr("DEBUG_LOG_FILE", DEBUG_LOG_FILE)
                    try:
                        with open(debug_log_file, "a", encoding="utf-8") as lf:
                            lf.write("[TELA HUD SUMMARY]\n" + "\n".join(summary_parts) + "\n")
                    except OSError:
                        pass

            rc = proc.wait()
            self.log(f"[EXIT] 子进程退出码: {rc}")
            with self.lock:
                self.proc = None
            return rc
        finally:
            with self.lock:
                self.proc = None
            for sf in staged_files:
                try:
                    sf.unlink(missing_ok=True)
                except OSError:
                    pass

    def _run_tela_remote(
        self,
        cmd: list[str],
        work_cwd: Path,
        target: tuple[str, str, float],
    ) -> tuple[bool, int]:
        """Run a ``tela`` command on a remote ``tela serve`` instead of the local binary.

        Returns ``(handled, returncode)``. ``handled=False`` means the command has no remote
        equivalent (``tela doctor``, ``tela quantize``, ...) and the caller should spawn the
        local binary as usual.
        """
        base_url, api_key, timeout = target
        try:
            from studio.services.remote_engine import (
                RemoteEngineError,
                UnsupportedRemoteCommand,
                run_remote_render,
            )
        except ImportError as exc:  # pragma: no cover - the module ships with Studio
            self.log(f"[REMOTE] remote engine module unavailable: {exc}")
            return False, 0

        self.log(f"[REMOTE] submitting to {base_url}")

        def _on_progress(status: str, percent: float, _job: dict[str, Any]) -> None:
            label = {"queued": "queued", "in_progress": "rendering"}.get(status, status or "")
            self.update_hud_status(f"{percent:5.1f}% {label}".strip())

        try:
            rc = run_remote_render(
                cmd,
                base_url=base_url,
                api_key=api_key,
                cwd=work_cwd,
                log=self.log,
                on_progress=_on_progress,
                cancel=lambda: bool(self.cancel_flag),
                timeout=(timeout or None),
            )
        except UnsupportedRemoteCommand as exc:
            self.log(f"[REMOTE] {exc}; running the local engine instead")
            return False, 0
        except RemoteEngineError as exc:
            if self.cancel_flag or str(exc) == "cancelled":
                raise RuntimeError("任务已取消") from exc
            self.last_error = str(exc)
            self.log(f"[REMOTE] ✗ {exc}")
            return True, 1
        return True, rc

    def last_tela_error(self) -> str:
        """Finds the actual `tela:` error line, ignoring `[tela:perf]` timing lines."""
        with self.lock:
            lines_snap = list(self.history)
        best_tela_ver = app_attr("BEST_TELA_VERSION", BEST_TELA_VERSION)
        for line in reversed(lines_snap):
            if "[tela:perf]" in line:
                continue
            m = re.search(r"(?:^|\s)tela:\s*(.+)$", line)
            if m:
                err = m.group(1).strip()
                low = err.lower()
                if (
                    "no mapping for the unicode character" in low
                    or "invalid utf-8 byte" in low
                    or "prompt file is not valid utf-8" in low
                    or "prompt file is utf-16" in low
                ):
                    return (
                        f"{err}（检测到 Windows 中文 GBK/UTF-8 编码兼容错误："
                        f"请升级 bin/tela.exe 至 v{best_tela_ver}+，并确保导入文本/路径使用 UTF-8 编码）"
                    )
                return err
        return ""

    def cancel(self) -> None:
        with self.lock:
            self.cancel_flag = True
            if self.proc and self.proc.poll() is None:
                try:
                    self.proc.terminate()
                except Exception:
                    pass


__all__ = [
    "TaskManager",
    "TelaHudParser",
    "_HUD_MILESTONE_RE",
    "fmt_elapsed",
]
