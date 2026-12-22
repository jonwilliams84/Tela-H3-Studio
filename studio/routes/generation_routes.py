# -*- coding: utf-8 -*-
"""FastAPI router for generation enqueue, queue/history control, storyboard concat, and LLM/vision assistants."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from studio.core.config_store import load_config, record_session_prompt
from studio.core.context import app_attr
from studio.core.integrity_guard import enforce_task_integrity_or_raise
from studio.schemas import (
    AiWritePromptReq,
    AnalyzeMediaReq,
    AutoShutdownArmReq,
    AutoShutdownCancelReq,
    ExtractLastFrameReq,
    ImageGenReq,
    LlmModelsReq,
    LlmTestReq,
    PolishPromptReq,
    QueuePauseReq,
    QueueReorderReq,
    StoryboardConcatReq,
    SwapGenReq,
    SwapWatchReq,
    TaskClearReq,
    TaskIdsReq,
    UpscaleReq,
    VideoGenReq,
)
from studio.services.auto_shutdown import AUTO_SHUTDOWN
from studio.services.comfy_llm import (
    run_ai_write_prompt,
    run_analyze_media,
    run_llm_local_agents,
    run_llm_models,
    run_llm_test,
    run_llm_unload_local,
    run_polish_prompt,
    run_swap_watch_prompt,
)
from studio.services.completion_notify import COMPLETION_NOTIFY
from studio.services.generation_runner import (
    _enqueue_render_batch,
    _get_doc_for_enqueue,
    rerun_history_task,
)
from studio.services.media_gallery import concat_storyboard_service, extract_last_frame_service

router = APIRouter()


def _submit_webui_generation(kind: str, req: Any, *, prompt_to_record: str | None = None) -> dict[str, Any]:
    app_attr("enforce_task_integrity_or_raise", enforce_task_integrity_or_raise)("task")
    cfg = app_attr("load_config", load_config)()
    if not cfg.get("models_dir"):
        from studio.services.remote_engine import remote_active

        if not remote_active():
            raise HTTPException(status_code=400, detail="请先配置模型目录")
    if prompt_to_record is not None:
        app_attr("record_session_prompt", record_session_prompt)(kind, prompt_to_record)
    doc = app_attr("_get_doc_for_enqueue", _get_doc_for_enqueue)(cfg)
    return app_attr("_enqueue_render_batch", _enqueue_render_batch)(kind, req, cfg, doc, source="webui")


@router.post("/api/generate/image")
def api_gen_image(req: ImageGenReq) -> dict[str, Any]:
    return _submit_webui_generation("image", req, prompt_to_record=req.prompt)


@router.post("/api/generate/video")
def api_gen_video(req: VideoGenReq) -> dict[str, Any]:
    return _submit_webui_generation("video", req, prompt_to_record=req.prompt)


@router.post("/api/generate/swap")
def api_gen_swap(req: SwapGenReq) -> dict[str, Any]:
    cp = req.custom_prompt if (req.custom_prompt or "").strip() else None
    return _submit_webui_generation("swap", req, prompt_to_record=cp)


@router.post("/api/generate/upscale")
def api_gen_upscale(req: UpscaleReq) -> dict[str, Any]:
    return _submit_webui_generation("upscale", req)


@router.post("/api/extract-last-frame")
def api_extract_last_frame(req: ExtractLastFrameReq) -> dict[str, Any]:
    app_attr("enforce_task_integrity_or_raise", enforce_task_integrity_or_raise)("task")
    return extract_last_frame_service(req)


@router.post("/api/storyboard/concat")
def api_storyboard_concat(req: StoryboardConcatReq) -> dict[str, Any]:
    app_attr("enforce_task_integrity_or_raise", enforce_task_integrity_or_raise)("task")
    return concat_storyboard_service(req)


@router.get("/api/queue")
def api_get_queue() -> dict[str, Any]:
    snap = app_attr("QUEUE_CTRL", None).snapshot()
    auto_sd = app_attr("AUTO_SHUTDOWN", AUTO_SHUTDOWN)
    return {**snap, "auto_shutdown": auto_sd.snapshot() if auto_sd is not None else {}}


@router.post("/api/queue/pause")
def api_queue_pause(req: QueuePauseReq) -> dict[str, Any]:
    queue_ctrl = app_attr("QUEUE_CTRL", None)
    paused = queue_ctrl.set_paused(bool(req.paused))
    auto_sd = app_attr("AUTO_SHUTDOWN", AUTO_SHUTDOWN)
    return {
        "ok": True,
        "paused": paused,
        "queue": queue_ctrl.snapshot(),
        "auto_shutdown": auto_sd.snapshot() if auto_sd is not None else {},
    }


@router.post("/api/queue/{task_id}/reorder")
def api_queue_reorder(task_id: str, req: QueueReorderReq) -> dict[str, Any]:
    queue_ctrl = app_attr("QUEUE_CTRL", None)
    moved = queue_ctrl.reorder_pending(task_id, req.direction)
    auto_sd = app_attr("AUTO_SHUTDOWN", AUTO_SHUTDOWN)
    return {
        "ok": moved,
        "queue": queue_ctrl.snapshot(),
        "auto_shutdown": auto_sd.snapshot() if auto_sd is not None else {},
    }


@router.delete("/api/queue/{task_id}")
def api_queue_remove(task_id: str) -> dict[str, Any]:
    queue_ctrl = app_attr("QUEUE_CTRL", None)
    tasks = app_attr("TASKS", None)
    auto_sd = app_attr("AUTO_SHUTDOWN", AUTO_SHUTDOWN)
    snap = queue_ctrl.snapshot()
    active = snap.get("active")
    if active and active.get("id") == task_id:
        if tasks is not None:
            tasks.cancel()
        return {
            "ok": True,
            "action": "canceling_active",
            "queue": queue_ctrl.snapshot(),
            "auto_shutdown": auto_sd.snapshot() if auto_sd is not None else {},
        }
    removed = queue_ctrl.remove_pending(task_id)
    if removed is None:
        raise HTTPException(status_code=404, detail="队列中找不到指定任务")
    return {
        "ok": True,
        "action": "removed_pending",
        "task": removed,
        "queue": queue_ctrl.snapshot(),
        "auto_shutdown": auto_sd.snapshot() if auto_sd is not None else {},
    }


@router.post("/api/queue/clear")
def api_queue_clear() -> dict[str, Any]:
    queue_ctrl = app_attr("QUEUE_CTRL", None)
    cleared = queue_ctrl.clear_pending()
    snap = queue_ctrl.snapshot()
    notify_ctrl = app_attr("COMPLETION_NOTIFY", COMPLETION_NOTIFY)
    auto_sd = app_attr("AUTO_SHUTDOWN", AUTO_SHUTDOWN)
    if notify_ctrl is not None:
        notify_ctrl.on_queue_cleared(cleared, snap)
    if auto_sd is not None:
        auto_sd.on_queue_cleared()
    return {
        "ok": True,
        "cleared": cleared,
        "queue": snap,
        "auto_shutdown": auto_sd.snapshot() if auto_sd is not None else {},
    }


@router.get("/api/queue/auto-shutdown")
def api_get_auto_shutdown() -> dict[str, Any]:
    auto_sd = app_attr("AUTO_SHUTDOWN", AUTO_SHUTDOWN)
    return auto_sd.snapshot()


@router.post("/api/queue/auto-shutdown")
def api_set_auto_shutdown(req: AutoShutdownArmReq) -> dict[str, Any]:
    auto_sd = app_attr("AUTO_SHUTDOWN", AUTO_SHUTDOWN)
    snap = auto_sd.arm(enabled=req.enabled, delay_sec=req.delay_sec)
    return {"ok": True, "auto_shutdown": snap}


@router.post("/api/queue/auto-shutdown/cancel")
def api_cancel_auto_shutdown(req: AutoShutdownCancelReq | None = None) -> dict[str, Any]:
    disable = True if req is None else bool(req.disable)
    auto_sd = app_attr("AUTO_SHUTDOWN", AUTO_SHUTDOWN)
    snap = auto_sd.cancel(disable=disable, reason="user")
    return {"ok": True, "auto_shutdown": snap}


@router.get("/api/history")
def api_get_history(kind: str = "", status: str = "", search: str = "", limit: int = 200) -> dict[str, Any]:
    task_history = app_attr("TASK_HISTORY", None)
    items = task_history.list_items(kind=kind, status=status, search=search, limit=min(max(1, limit), 500))
    return {"items": items, "total": task_history.count()}


@router.get("/api/history/{task_id}")
def api_get_history_detail(task_id: str) -> dict[str, Any]:
    queue_ctrl = app_attr("QUEUE_CTRL", None)
    item = queue_ctrl.get_task(task_id, sanitize_paths=False)
    if item is None:
        raise HTTPException(status_code=404, detail="找不到指定任务记录")
    return {"ok": True, "task": item}


@router.post("/api/history/{task_id}/rerun")
def api_history_rerun(task_id: str) -> dict[str, Any]:
    app_attr("enforce_task_integrity_or_raise", enforce_task_integrity_or_raise)("task")
    return rerun_history_task(task_id)


@router.delete("/api/history/{task_id}")
def api_history_delete_one(task_id: str) -> dict[str, Any]:
    task_history = app_attr("TASK_HISTORY", None)
    deleted = task_history.delete_one(task_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="找不到指定任务记录")
    return {"ok": True, "total": task_history.count()}


@router.post("/api/history/delete-many")
def api_history_delete_many(req: TaskIdsReq) -> dict[str, Any]:
    task_history = app_attr("TASK_HISTORY", None)
    removed = task_history.delete_many(req.ids)
    return {"ok": True, "deleted": removed, "total": task_history.count()}


@router.post("/api/history/clear")
def api_history_clear(req: TaskClearReq) -> dict[str, Any]:
    if not req.confirm:
        raise HTTPException(status_code=400, detail="清空历史任务需要二次确认")
    task_history = app_attr("TASK_HISTORY", None)
    removed = task_history.clear()
    return {"ok": True, "cleared": removed, "total": 0}


@router.post("/api/swap/watch-prompt")
def api_swap_watch_prompt(req: SwapWatchReq) -> dict[str, Any]:
    app_attr("enforce_task_integrity_or_raise", enforce_task_integrity_or_raise)("task")
    return run_swap_watch_prompt(req)


@router.get("/api/llm/local-agents")
def api_llm_local_agents(force: bool = False) -> dict[str, Any]:
    return run_llm_local_agents(force=force)


@router.post("/api/llm/unload-local")
def api_llm_unload_local() -> dict[str, Any]:
    return run_llm_unload_local()


@router.post("/api/llm/test")
def api_llm_test(req: LlmTestReq) -> dict[str, Any]:
    return run_llm_test(req)


@router.post("/api/llm/models")
def api_llm_models(req: LlmModelsReq) -> dict[str, Any]:
    return run_llm_models(req)


@router.post("/api/analyze-media")
def api_analyze_media(req: AnalyzeMediaReq) -> dict[str, Any]:
    app_attr("enforce_task_integrity_or_raise", enforce_task_integrity_or_raise)("task")
    return run_analyze_media(req)


@router.post("/api/ai-write-prompt")
def api_ai_write_prompt(req: AiWritePromptReq) -> dict[str, Any]:
    app_attr("enforce_task_integrity_or_raise", enforce_task_integrity_or_raise)("task")
    return run_ai_write_prompt(req)


@router.post("/api/polish-prompt")
def api_polish_prompt(req: PolishPromptReq) -> dict[str, Any]:
    app_attr("enforce_task_integrity_or_raise", enforce_task_integrity_or_raise)("task")
    return run_polish_prompt(req)


__all__ = [
    "api_ai_write_prompt",
    "api_analyze_media",
    "api_cancel_auto_shutdown",
    "api_extract_last_frame",
    "api_gen_image",
    "api_gen_swap",
    "api_gen_upscale",
    "api_gen_video",
    "api_get_auto_shutdown",
    "api_get_history",
    "api_get_history_detail",
    "api_get_queue",
    "api_history_clear",
    "api_history_delete_many",
    "api_history_delete_one",
    "api_history_rerun",
    "api_llm_local_agents",
    "api_llm_models",
    "api_llm_test",
    "api_polish_prompt",
    "api_queue_clear",
    "api_queue_pause",
    "api_queue_remove",
    "api_queue_reorder",
    "api_set_auto_shutdown",
    "api_storyboard_concat",
    "api_swap_watch_prompt",
    "router",
]
