# -*- coding: utf-8 -*-
"""Phase B & C: VRAM/window resource solver, CLI audit guards, L0-L3 validation, and prompt linter."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any, Protocol

from studio.compilers.media_grid import (
    PIKA_6STEP_KNOTS,
    VALID_SAMPLERS,
    _infer_is_baked_fast_ckpt,
    _infer_is_fasth3_omni,
    compute_window_for_beats,
    count_h3_windows,
    infer_ckpt_precision,
    infer_ckpt_role,
    infer_lora_family,
    infer_lora_role,
    seconds_to_h3_frames,
    snap_h3_window_frames,
    snap_h3_window_overlap,
    validate_knots_csv,
)
from studio.core.config_store import _normalize_text_quant
from studio.core.context import TELA_EXE, app_attr
from studio.core.hardware_doctor import (
    _device_cli_flags,
    _is_gpu_cc_supported,
    check_cublas_installed,
    compute_tela_capabilities as _default_compute_tela_capabilities,
    find_tool,
    tela_version_at_least,
)
from studio.model_registry import scan_models_directory


@dataclass(frozen=True)
class StageSizeChain:
    """Typed stage resolution progression from base generation to final upscale."""

    base_size: str
    stage2_size: str
    final_size: str
    final_w: int
    final_h: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_size": self.base_size,
            "stage2_size": self.stage2_size,
            "final_size": self.final_size,
            "final_w": self.final_w,
            "final_h": self.final_h,
        }


@dataclass(frozen=True)
class PlanDiagnostics:
    """Typed conflict severity summary for compiled execution plans."""

    ok: bool
    has_errors: bool
    has_hard_errors: bool
    has_warnings: bool

    @classmethod
    def from_conflicts(cls, conflicts: list[dict[str, Any]]) -> "PlanDiagnostics":
        has_hard_errors = any(c.get("severity") == "error" and c.get("hard") for c in conflicts)
        has_errors = any(c.get("severity") == "error" for c in conflicts)
        has_warnings = any(c.get("severity") == "warn" for c in conflicts)
        return cls(
            ok=not has_errors,
            has_errors=has_errors,
            has_hard_errors=has_hard_errors,
            has_warnings=has_warnings,
        )


class TaskCompilerProtocol(Protocol):
    """Callable contract implemented by every task compiler in ``TASK_COMPILER_REGISTRY``."""

    def __call__(self, req: Any, cfg: dict[str, Any], doc: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        ...


def estimate_resident_weight_gb(precision: str, dit_quant: str = "auto") -> float:
    dq = (dit_quant or "auto").strip().lower()
    eff = precision if dq in ("", "auto") else ("int4" if dq in ("w4a8", "w4a4", "int4") else ("nvfp4" if dq.startswith("nvfp4") else dq))
    if eff == "bf16":
        return 42.0
    if eff == "int8":
        return 24.2
    if eff == "nvfp4":
        return 13.8
    return 12.8


def _format_vram_budget_gb(gb: float, *, min_gb: float = 4.0) -> str:
    """Formats a GiB budget into a valid Tela --vram-budget flag (e.g., 3gb, 6gb, 4600mb, 24gb)."""
    floor_gb = 3.0 if min_gb <= 3.05 else 4.0
    val = max(floor_gb, float(gb))
    if abs(val - round(val)) < 0.05:
        return f"{int(round(val))}gb"
    mb = max(int(round(floor_gb * 1024)), int((val * 1024.0) // 100.0) * 100)
    return f"{mb}mb"


def compute_safe_vram_gb(vram_total_gb: float, vram_free_gb: float = 0.0) -> float:
    """Computes realistic safe VRAM ceiling after Windows desktop reserve & safety cushion."""
    if vram_total_gb <= 0:
        return 0.0
    if vram_total_gb >= 28.0:
        idle_desktop_reserve, safety_pad = 3.2, 0.8
    elif vram_total_gb >= 20.0:
        idle_desktop_reserve, safety_pad = 2.8, 0.8
    elif vram_total_gb >= 14.0:
        idle_desktop_reserve, safety_pad = 2.2, 0.8
    elif vram_total_gb >= 9.5:
        idle_desktop_reserve, safety_pad = 1.8, 0.6
    elif vram_total_gb > 7.0:
        idle_desktop_reserve, safety_pad = 1.2, 0.5
    else:
        idle_desktop_reserve, safety_pad = 1.1, 0.4
    idle_avail_gb = max(3.5, vram_total_gb - idle_desktop_reserve)
    if vram_free_gb > 0 and vram_free_gb >= vram_total_gb * 0.45:
        return round(max(3.5, min(idle_avail_gb, vram_free_gb) - safety_pad), 1)
    return round(max(3.5, idle_avail_gb - safety_pad), 1)


def compute_vram_budget_presets(
    vram_total_gb: float,
    vram_free_gb: float = 0.0,
    *,
    tela_version: str = "",
) -> dict[str, Any]:
    """Computes real-hardware Low / Recommended / High block-streaming safety lines for any GPU (6GB~96GB)."""
    total = max(0.0, float(vram_total_gb or 0.0))
    safe = compute_safe_vram_gb(total, vram_free_gb)
    min_custom = 3.0 if app_attr("tela_version_at_least", tela_version_at_least)(tela_version, (0, 5, 7)) else 4.0
    if total <= 0:
        return {
            "vram_total_gb": 0.0,
            "safe_vram_gb": 0.0,
            "low_gb": 6.0, "low_flag": "6gb",
            "recommended_gb": 12.0, "recommended_flag": "12gb",
            "high_gb": 16.0, "high_flag": "16gb",
            "min_custom_gb": min_custom,
            "max_custom_gb": 24.0,
        }

    if total <= 7.0:
        rec_gb = 4.5 if safe >= 4.4 else (4.2 if safe >= 4.1 else (3.5 if min_custom <= 3.0 else 4.0))
        low_gb = 3.0 if min_custom <= 3.0 else 4.0
        high_gb = round(min(total - 0.8, 5.0), 1)
    elif total <= 9.0:
        rec_gb = 6.0 if safe >= 5.9 else 5.0
        low_gb = 4.5
        high_gb = round(min(total - 1.2, 6.8), 1)
    elif total <= 11.0:
        rec_gb = float(max(6, min(8, int(math.floor(safe))))) if safe > 0 else 7.0
        low_gb = 5.5
        high_gb = round(min(total - 1.5, 8.5), 1)
    elif total <= 13.5:
        rec_gb = float(max(7, min(9, int(math.floor(safe))))) if safe > 0 else 9.0
        low_gb = 6.5
        high_gb = round(min(total - 1.5, 10.5), 1)
    elif total <= 17.5:
        rec_gb = float(max(10, min(12, int(math.floor(safe - 0.5))))) if safe > 0 else 12.0
        low_gb = 8.0
        high_gb = round(min(total - 2.0, 14.0), 1)
    elif total <= 27.5:
        rec_gb = float(max(12, min(int(math.floor(safe - 2.0)), int(math.floor(total - 6.0)))))
        low_gb = float(max(10, int(round(rec_gb * 0.67))))
        high_gb = float(max(rec_gb + 1.0, int(math.floor(total - 3.0))))
    else:
        rec_gb = float(max(16, min(int(math.floor(safe - 3.0)), int(math.floor(total - 7.0)))))
        low_gb = float(max(12, int(round(rec_gb * 0.75))))
        high_gb = float(max(rec_gb + 2.0, int(math.floor(total - 4.5))))

    low_gb = max(min_custom, min(low_gb, rec_gb))
    high_gb = max(rec_gb, high_gb)
    max_custom_gb = round(max(high_gb, total - (0.5 if total <= 13.5 else 1.3)), 1)
    return {
        "vram_total_gb": round(total, 1),
        "safe_vram_gb": safe,
        "low_gb": round(low_gb, 1),
        "low_flag": _format_vram_budget_gb(low_gb, min_gb=min_custom),
        "recommended_gb": round(rec_gb, 1),
        "recommended_flag": _format_vram_budget_gb(rec_gb, min_gb=min_custom),
        "high_gb": round(high_gb, 1),
        "high_flag": _format_vram_budget_gb(high_gb, min_gb=min_custom),
        "min_custom_gb": min_custom,
        "max_custom_gb": max_custom_gb,
    }


def _compute_streaming_budget(
    vram_total_gb: float,
    safe_vram_gb: float,
    vram_policy: str,
    est_active_gb: float,
    *,
    vram_free_gb: float = 0.0,
    vram_budget_mode: str = "recommended",
    vram_budget_custom_gb: float = 0.0,
    tela_version: str = "",
) -> tuple[str, float, bool, str]:
    """Computes adaptive block-streaming --vram-budget across ALL GPU tiers (6GB~96GB), honoring manual safety lines.
    Returns (budget_flag_str, budget_gb, anti_wddm_triggered, resolved_mode)."""
    presets = app_attr("compute_vram_budget_presets", compute_vram_budget_presets)(
        vram_total_gb, vram_free_gb, tela_version=tela_version
    )
    min_gb = float(presets["min_custom_gb"])
    bmode = (vram_budget_mode or "recommended").strip().lower()
    if bmode not in ("recommended", "low", "high", "custom", "unlimited"):
        bmode = "recommended"

    if bmode == "unlimited":
        return "", 0.0, False, "unlimited"

    # Explicit user custom GB safety line (always enforced!)
    if bmode == "custom" and float(vram_budget_custom_gb or 0.0) >= min_gb:
        gb = float(vram_budget_custom_gb)
        if vram_total_gb > 0:
            gb = min(float(presets["max_custom_gb"]), max(min_gb, round(gb, 1)))
        else:
            gb = max(min_gb, round(gb, 1))
        return _format_vram_budget_gb(gb, min_gb=min_gb), gb, False, "custom"

    # Explicit low_vram policy constrains recommended/low presets uniformly without inverting tiers
    if vram_policy == "low_vram" and bmode in ("recommended", "low"):
        cap_flag = "4600mb" if 0 < vram_total_gb <= 7.0 else "6gb"
        cap_gb = 4.5 if 0 < vram_total_gb <= 7.0 else 6.0
        low_gb = float(presets["low_gb"])
        if bmode == "low" and low_gb < cap_gb:
            return presets["low_flag"], low_gb, False, "low"
        return cap_flag, cap_gb, False, "low"

    # Explicit "low" conservative safety line (always enforced to reserve headroom for desktop/multitasking)
    if bmode == "low":
        return presets["low_flag"], float(presets["low_gb"]), False, "low"

    if vram_total_gb <= 0:
        return "", 0.0, False, bmode

    # Explicit "high" aggressive safety line (pushes closer to physical VRAM ceiling for max resident blocks)
    if bmode == "high":
        hi_gb = float(presets["high_gb"])
        if vram_total_gb <= 13.5:
            return presets["high_flag"], hi_gb, False, "high"
        if est_active_gb > hi_gb:
            return presets["high_flag"], hi_gb, True, "high"
        return "", 0.0, False, "high"

    # Default "recommended" safety line
    rec_gb = float(presets["recommended_gb"])
    if vram_total_gb <= 13.5:
        return presets["recommended_flag"], rec_gb, False, "recommended"
    if safe_vram_gb <= 0 or est_active_gb > safe_vram_gb:
        return presets["recommended_flag"], rec_gb, True, "recommended"
    return "", 0.0, False, "recommended"


def evaluate_vram_and_window(
    *,
    vram_total_gb: float,
    vram_free_gb: float,
    commit_avail_gb: float,
    ckpt_precision: str,
    dit_quant: str,
    width: int,
    height: int,
    frames: int,
    is_image: bool,
    is_swap: bool,
    has_video_ref: bool,
    ref_img_count: int,
    cfg: float,
    spark_off: bool,
    spark_warmup: float | None,
    has_dwd: bool,
    window_mode: str,
    window_frames: int,
    window_overlap: int,
    vram_policy: str,
    text_int4: bool,
    text_quant: str = "auto",
    text_encoder: str = "",
    prompt_beats: int = 1,
    vram_budget_mode: str = "recommended",
    vram_budget_custom_gb: float = 0.0,
    tela_version: str = "",
    refiner_host: bool = False,
) -> dict[str, Any]:
    """L4 + L5 real-VRAM planner: single-pass by default across 6GB~96GB GPUs using adaptive 50-block streaming
    (--vram-budget + --qkv-chunk auto + --preload-codecs off on <=13.5GB); supports manual Low/Recommended/High/Custom
    safety lines. Context windowing for video generation ONLY activates via explicit '||' prompt beats or manual mode."""
    mp_val = (max(256, width) * max(256, height)) / 1_000_000.0
    dur = max(0.5, frames / 24.0) if not is_image else 1.0
    resident_wt_gb = estimate_resident_weight_gb(ckpt_precision, dit_quant)
    if refiner_host:
        resident_wt_gb = max(1.0, round(resident_wt_gb - 1.2, 1))
    n_beats = max(1, int(prompt_beats or 1))

    safe_vram_gb = compute_safe_vram_gb(vram_total_gb, vram_free_gb)

    def _est_act_gb(seg_dur: float) -> float:
        if is_image:
            cfg_m = 1.55 if cfg > 1.0 else 1.0
            ref_m = 1.25 if ref_img_count >= 3 else (1.10 if ref_img_count >= 1 else 1.0)
            return round((0.8 + 0.25 * mp_val) * cfg_m * ref_m, 2)
        mp_sec = mp_val * max(1.0, seg_dur)
        dense_m = 1.45 if (spark_off or (spark_warmup is not None and spark_warmup >= 0.1 and mp_sec >= 5.0)) else 1.0
        cfg_m = 1.65 if cfg > 1.0 else 1.0
        ref_m = (
            (1.25 + 0.04 * min(6, max(0, ref_img_count - 3)))
            if (is_swap or has_video_ref or ref_img_count >= 3)
            else (1.10 if ref_img_count >= 1 else 1.0)
        )
        return round((0.75 + 0.42 * mp_sec) * dense_m * cfg_m * ref_m, 2)

    est_single_act_gb = _est_act_gb(dur)
    est_single_pass_gb = round(resident_wt_gb + est_single_act_gb, 1)

    wf = snap_h3_window_frames(window_frames)
    wo = snap_h3_window_overlap(window_overlap, wf)

    use_window = False
    auto_windowed = False
    single_pass_exceeds = bool(safe_vram_gb > 0 and est_single_pass_gb > safe_vram_gb)

    if not is_image:
        if window_mode == "manual":
            use_window = True
        elif window_mode == "auto":
            if is_swap:
                can_split = frames > wf and not has_dwd
                if can_split and ((dur >= 12.0 and single_pass_exceeds) or dur > 18.0):
                    use_window = True
                    auto_windowed = True
            else:
                if n_beats >= 2 and not has_dwd and frames > 73:
                    wf, wo = compute_window_for_beats(frames, n_beats, wo)
                    use_window = True
                    auto_windowed = True

    actual_windows = count_h3_windows(frames, wf, wo) if use_window else 1
    win_dur = wf / 24.0
    est_window_act_gb = _est_act_gb(win_dur)
    est_window_gb = round(resident_wt_gb + est_window_act_gb, 1)
    est_active_gb = est_window_gb if use_window else est_single_pass_gb
    est_active_act_gb = est_window_act_gb if use_window else est_single_act_gb

    # L5 Adaptive Block-Streaming --vram-budget (honors Low / Recommended / High / Custom safety lines)
    vram_budget, vram_budget_gb, anti_wddm_triggered, resolved_bmode = _compute_streaming_budget(
        vram_total_gb,
        safe_vram_gb,
        vram_policy,
        est_active_gb,
        vram_free_gb=vram_free_gb,
        vram_budget_mode=vram_budget_mode,
        vram_budget_custom_gb=vram_budget_custom_gb,
        tela_version=tela_version,
    )
    custom_near_ceiling = bool(
        resolved_bmode == "custom" and vram_total_gb > 0 and vram_budget_gb > 0 and vram_budget_gb >= vram_total_gb - 1.5
    )

    # Non-streamable working floor (resident=0: keep_mib + 2-block ring + activations)
    eff_prec = ckpt_precision
    dq_low = (dit_quant or "auto").strip().lower()
    if dq_low in ("w4a8", "w4a4", "int4"):
        eff_prec = "int4"
    elif dq_low.startswith("nvfp4"):
        eff_prec = "nvfp4"
    elif dq_low in ("int8", "bf16"):
        eff_prec = dq_low
    keep_ring_gb = 4.5 if eff_prec == "bf16" else (3.1 if eff_prec == "int8" else 2.2)
    est_stream_floor_gb = round(keep_ring_gb + est_active_act_gb, 1)
    stream_floor_tight = bool(
        not is_image and vram_budget and vram_budget_gb > 0 and est_stream_floor_gb > vram_budget_gb + 0.3
    )

    is_int8_like = ckpt_precision in ("int8", "bf16")
    tq_low = app_attr("_normalize_text_quant", _normalize_text_quant)(text_quant)
    te_low = (text_encoder or "").strip().lower()
    is_text_4bit = bool(
        text_int4
        or tq_low in ("int4", "w4a8", "nvfp4", "nvfp4a8")
        or ("int4" in te_low or "nvfp4" in te_low or "awq" in te_low)
    )
    need_commit_gb = (16 if is_text_4bit else 28) + (22 if is_int8_like else 13)
    commit_tight = bool(commit_avail_gb > 0 and commit_avail_gb < need_commit_gb)

    mode_cn = {
        "low": "最低保守",
        "recommended": "推荐安全",
        "high": "最高激进",
        "custom": "手动自定义",
        "unlimited": "不限制显存",
    }.get(resolved_bmode, "推荐安全")

    if commit_tight:
        level = "err"
        summary = f"提交内存偏紧：当前可用提交 {commit_avail_gb} GB（预计需 ~{need_commit_gb} GB），建议在设置开启 text=int4 或调大虚拟内存。"
    elif stream_floor_tight:
        level = "warn"
        summary = f"流式预算偏紧：当前安全线 ({mode_cn}) = {vram_budget}，但本任务全流式底噪约 ~{est_stream_floor_gb}G（建议降分辨率档位、调高安全线或用 || 分段）。"
    elif custom_near_ceiling:
        level = "warn"
        summary = f"自定义安全线偏高：已设定 --vram-budget {vram_budget}（接近 {vram_total_gb:.0f}G 物理上限，若开浏览器等可能触碰共享内存）。"
    elif not is_image and not is_swap and auto_windowed:
        level = "ok"
        b_note = f" + 按块流式 --vram-budget {vram_budget}({mode_cn})" if vram_budget else ""
        summary = f"按 || 提示词自动分窗：检测到 {n_beats} 段剧情，对齐 {actual_windows} 窗（每窗 {wf}f≈{win_dur:.1f}s，重叠 {wo}f）{b_note}。"
    elif anti_wddm_triggered:
        if not use_window and not is_swap and dur <= 22.0 and not stream_floor_tight:
            level = "ok"
            summary = f"单次整段直出 + 按块流式护航：预计峰值 ~{est_active_gb}G，已按「{mode_cn}」注入 --vram-budget {vram_budget}（已锁定单窗直出、剧情不重复）。"
        elif use_window:
            level = "warn"
            summary = f"防击穿流式保护：单窗峰值约 {est_active_gb}G > 安全显存 {safe_vram_gb}G，已启用滑窗 ({wf}/{wo}帧·{actual_windows}窗) + --vram-budget {vram_budget}。"
        else:
            level = "warn"
            summary = f"防击穿流式保护：单次直出峰值约 {est_active_gb}G > 安全显存 {safe_vram_gb}G，已按「{mode_cn}」注入 --vram-budget {vram_budget}。"
    elif auto_windowed:
        level = "warn"
        summary = f"长片自动滑窗：{mp_val:.2f}MP × {dur:.1f}s 单次预计 {est_single_pass_gb}G，已自动启用滑窗 ({wf}/{wo}帧·{actual_windows}窗)，单窗约 {est_window_gb}G。"
    elif vram_budget:
        level = "ok"
        mode_lbl = f"{mp_val:.1f}MP 单帧" if is_image else (f"手动滑窗 ({actual_windows}窗)" if use_window else "单次整段直出")
        preload_note = " + 按需卸载编解码" if (vram_policy == "low_vram" or (0 < vram_total_gb <= 13.5)) else ""
        summary = f"按块流式护航 ({mode_cn})：{vram_total_gb:.0f}G 显存 · 预算 {vram_budget}{preload_note} · 提交 {commit_avail_gb}G · {mode_lbl}。"
    else:
        level = "ok"
        mode_lbl = f"{mp_val:.1f}MP 单帧直出" if is_image else (f"手动滑窗 ({actual_windows}窗)" if use_window else "单次整段直出")
        summary = f"显存充裕 · {vram_total_gb}G 显存 (安全可用 ~{safe_vram_gb}G · 预计峰值 ~{est_active_gb}G) · 提交 {commit_avail_gb}G · {mode_lbl}"

    return {
        "level": level,
        "summary": summary,
        "vram_total_gb": vram_total_gb,
        "vram_free_gb": vram_free_gb,
        "safe_budget_gb": safe_vram_gb,
        "resident_weight_gb": resident_wt_gb,
        "est_single_pass_gb": est_single_pass_gb,
        "est_window_gb": est_window_gb,
        "est_active_gb": est_active_gb,
        "est_stream_floor_gb": est_stream_floor_gb,
        "stream_floor_tight": stream_floor_tight,
        "custom_near_ceiling": custom_near_ceiling,
        "commit_avail_gb": commit_avail_gb,
        "need_commit_gb": need_commit_gb,
        "commit_tight": commit_tight,
        "use_window": use_window,
        "auto_windowed": auto_windowed,
        "window_frames": wf,
        "window_overlap": wo,
        "prompt_beats": n_beats,
        "actual_windows": actual_windows,
        "vram_budget": vram_budget,
        "vram_budget_gb": vram_budget_gb,
        "vram_budget_mode": resolved_bmode,
        "anti_wddm_triggered": anti_wddm_triggered,
    }


def _enrich_vram_plan_policy(vplan: dict[str, Any], cmd: list[str]) -> None:
    """Annotates `vram_plan` with the actual effective runtime VRAM flags emitted in `cmd`."""
    if not isinstance(vplan, dict):
        return
    flags: list[str] = []
    i = 0
    tracked = {
        "--vram-budget",
        "--qkv-chunk",
        "--preload-codecs",
        "--gpu-limit",
        "--ram-budget",
        "--spill-dir",
        "--refiner-residency",
    }
    while i < len(cmd):
        tok = str(cmd[i])
        if tok in tracked and i + 1 < len(cmd):
            flags.append(f"{tok} {cmd[i + 1]}")
            i += 2
        else:
            i += 1
    has_budget = any(f.startswith("--vram-budget ") for f in flags)
    parts: list[str] = []
    if not has_budget:
        parts.append("全量显存调度")
    parts.extend(flags)
    parts.append("自动按阶段流式卸载")
    vplan["active_policy_flags"] = flags
    vplan["active_policy_summary"] = "生效显存策略：" + " · ".join(parts)


def should_auto_window(vram_total_gb: float, width: int, height: int, seconds: float) -> bool:
    """Backward-compatible wrapper using realistic INT8-safe single-pass limits."""
    eval_fn = app_attr("evaluate_vram_and_window", evaluate_vram_and_window)
    plan = eval_fn(
        vram_total_gb=vram_total_gb,
        vram_free_gb=0.0,
        commit_avail_gb=999.0,
        ckpt_precision="int8",
        dit_quant="auto",
        width=width,
        height=height,
        frames=seconds_to_h3_frames(seconds),
        is_image=False,
        is_swap=False,
        has_video_ref=False,
        ref_img_count=0,
        cfg=1.0,
        spark_off=False,
        spark_warmup=None,
        has_dwd=False,
        window_mode="auto",
        window_frames=141,
        window_overlap=39,
        vram_policy="auto",
        text_int4=False,
    )
    return bool(plan["use_window"])


_GUARDED_CLI_FLAGS = {
    "--device",
    "--checkpoint",
    "--quant",
    "--vram-budget",
    "--lora",
    "--dwd-adapter",
    "--sampler",
    "--steps",
    "--knots",
    "--cfg",
    "--shift",
    "--spark",
    "--spark-tau",
    "--spark-warmup",
    "--spark-min-rows",
    "--step-cache",
    "--window-frames",
    "--window-overlap",
    "--window-blend",
    "--window-rope",
    "--gpu-limit",
    "--ref-tokens",
    "--ref-cache",
    "--refmod",
    "--shots",
    "--canvas",
    "--mask",
    "--denoise",
    "--diff-diffusion",
    "--facefix",
    "--preset",
    "--remake",
    "--pins",
    "--keyframe-until",
    "--first-frame",
    "--last-frame",
    "--controlnet",
    "--control",
    "--latent-upscaler",
    "--dial",
    "--spark-reblock-reuse",
    "--dub",
    "--extend",
    "--guidance",
    "--slg",
    "--refiner-residency",
    "--metadata",
    "--spectral",
    "--video-codec",
    "--video-preset",
    "--from",
}


def _audit_extra_cli_args(extra_tokens: list[str], gpu_cc: int, tela_version: str = "") -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    if not extra_tokens:
        return issues
    ver_at_least = app_attr("tela_version_at_least", tela_version_at_least)
    overridden: list[str] = []
    for idx, tok in enumerate(extra_tokens):
        low = tok.lower()
        nxt = extra_tokens[idx + 1].lower() if idx + 1 < len(extra_tokens) else ""
        if low in _GUARDED_CLI_FLAGS and low not in overridden:
            overridden.append(low)
        if low == "--quant" and nxt:
            ampere_text_nvfp4_ok = (nxt == "text=nvfp4" and ver_at_least(tela_version, (0, 5, 11)) and (gpu_cc == 0 or gpu_cc >= 86))
            if nxt in ("dit=nvfp4", "dit=nvfp4a8", "attn=fp4", "attn-dense=fp4", "attn-sparse=fp4", "text=nvfp4", "text=nvfp4a8") and 0 < gpu_cc < 120 and not ampere_text_nvfp4_ok:
                issues.append({
                    "id": "extra_quant_nvfp4_gpu",
                    "layer": "L0",
                    "severity": "error",
                    "hard": True,
                    "message": f"附加 CLI 中的 `--quant {nxt}` 仅支持 RTX 50 系 (sm_120+)，当前显卡 sm_{gpu_cc} 会直接崩溃。",
                    "fix_label": "清空附加参数",
                    "fix_patch": {"extra_args": ""},
                })
            if nxt in ("attn=fp8", "attn-dense=fp8", "attn-sparse=fp8") and 0 < gpu_cc < 89:
                issues.append({
                    "id": "extra_quant_fp8_ada",
                    "layer": "L0",
                    "severity": "error",
                    "hard": True,
                    "message": f"附加 CLI 中的 `--quant {nxt}` 需 RTX 40 系 Ada 及以上 (sm_89+)，当前显卡 sm_{gpu_cc} 不支持 FP8 注意力。",
                    "fix_label": "清空附加参数",
                    "fix_patch": {"extra_args": ""},
                })
            if nxt in ("dit=w4a4", "vae-video-dec=int4") and gpu_cc >= 90:
                issues.append({
                    "id": "extra_quant_w4a4_sm90",
                    "layer": "L0",
                    "severity": "error",
                    "hard": True,
                    "message": f"附加 CLI 中的 `--quant {nxt}` 在 sm_{gpu_cc} (40/50 系) 已被硬件移除，会直接崩溃。",
                    "fix_label": "清空附加参数",
                    "fix_patch": {"extra_args": ""},
                })
            if nxt in ("vae-video-dec=int8:tile", "vae-video-dec=int4:tile") and ver_at_least(tela_version, (0, 4, 16)):
                issues.append({
                    "id": "extra_quant_tile_removed",
                    "layer": "L0",
                    "severity": "error",
                    "hard": True,
                    "message": f"附加 CLI 中的 `--quant {nxt}` 已在 tela v0.4.16+ 移除（现已默认使用无缝羽化解码），继续传入会报错。",
                    "fix_label": "清空附加参数",
                    "fix_patch": {"extra_args": ""},
                })
    if overridden:
        issues.append({
            "id": "extra_args_override",
            "layer": "L6",
            "severity": "warn",
            "hard": False,
            "message": f"附加 CLI 参数包含受保护项 ({', '.join(overridden)})，将追加在命令行末尾并可能覆盖中台保护策略。",
            "fix_label": "清空附加参数",
            "fix_patch": {"extra_args": ""},
        })
    return issues


def _format_cmd_display(cmd: list[str]) -> str:
    return " ".join(f'"{c}"' if (" " in c and not c.startswith('"')) else c for c in cmd)


def _add_conflict(
    conflicts: list[dict[str, Any]],
    *,
    cid: str,
    layer: str,
    severity: str,
    hard: bool,
    message: str,
    fix_label: str = "",
    fix_patch: dict[str, Any] | None = None,
    expert_override: bool = False,
) -> None:
    eff_sev = severity
    if severity == "error" and not hard and expert_override:
        eff_sev = "warn"
    conflicts.append({
        "id": cid,
        "layer": layer,
        "severity": eff_sev,
        "hard": hard,
        "message": message,
        "fix_label": fix_label,
        "fix_patch": fix_patch or {},
    })


def _add_model_readiness(
    conflicts: list[dict[str, Any]],
    scan: dict[str, Any],
    req: Any,
    checkpoint: str,
    preferred_role: str,
    lora: str,
    *,
    use_second_lora: bool = True,
    use_image_vae: bool = False,
) -> None:
    """Use the models that the command compiler selected, including supported fallbacks."""
    from studio.compilers.specs_features import _normalize_extra_loras

    norm_extras_fn = app_attr("_normalize_extra_loras", _normalize_extra_loras)

    def found(value: str, collection: str) -> bool:
        key = str(value or "").replace("\\", "/").casefold()
        if not key:
            return False
        return any(
            key in {str(item.get(field) or "").replace("\\", "/").casefold() for field in ("filename", "abs_path")}
            for item in scan.get(collection, [])
        )

    role_label = {
        "remake_edit": "Viggle 视频编辑主模型",
        "remake_swap": "Viggle 换人主模型",
        "ref2va": "Ref2VA / H3 主模型",
        "fl2va": "FL2VA / H3 主模型",
        "image": "H3 生图主模型",
    }[preferred_role]
    missing: list[str] = []
    if not found(checkpoint, "available_dit"):
        requested = str(req.checkpoint or "").strip()
        missing.append(role_label if requested in ("", "auto") else f"指定主模型 {requested}")
    elif preferred_role in ("remake_edit", "remake_swap") and infer_ckpt_role(checkpoint) != preferred_role:
        missing.append(role_label)
    if scan.get("remote"):
        # Remote engine: text encoders, VAEs and LoRAs are pinned when `tela serve` starts and
        # are never listed by /v1/models, so only the checkpoint itself can be verified here.
        if missing:
            _add_conflict(conflicts, cid="model_dependencies_missing", layer="L1", severity="error",
                          hard=True, message="缺少或无法读取：" + "、".join(missing))
        return
    text = str(getattr(req, "text_encoder", "") or "").strip()
    if text not in ("", "auto"):
        if not found(text, "available_text_encoders"):
            missing.append(f"指定文本编码器 {text}")
    elif not scan.get("available_text_encoders"):
        missing.append("Qwen3-VL 文本编码器")
    installed = {item["id"] for item in scan.get("catalog", []) if item["installed"]}
    if not use_image_vae:
        if "video_vae_int8" not in installed and "video_vae_fp16" not in installed:
            missing.append("视频 VAE")
        if "audio_vae_fp32" not in installed:
            missing.append("音频 VAE")
    if lora not in ("", "auto", "none") and not found(lora, "available_loras"):
        missing.append(f"LoRA {lora}")
    lora2 = str(getattr(req, "lora2", "") or "").strip()
    if use_second_lora:
        norm_extras = norm_extras_fn(
            getattr(req, "extra_loras", None),
            legacy_lora2=lora2,
            primary_lora=lora,
        )
        for ex in norm_extras:
            ex_f = str(ex.get("file") or "").strip()
            if ex_f and not found(ex_f, "available_loras"):
                if lora2 and ex_f.casefold() == lora2.casefold():
                    missing.append(f"第二个 LoRA {ex_f}")
                else:
                    missing.append(f"追加 LoRA {ex_f}")
    if use_image_vae:
        image_vae = str(getattr(req, "image_vae", "auto") or "auto").strip()
        if image_vae in ("", "auto"):
            if not scan.get("available_image_vaes"):
                missing.append("2D 生图 VAE")
        elif image_vae.lower() != "off" and not found(image_vae, "available_image_vaes"):
            missing.append(f"指定生图 VAE {image_vae}")
    if missing:
        _add_conflict(conflicts, cid="model_dependencies_missing", layer="L1", severity="error",
                      hard=True, message="缺少或无法读取：" + "、".join(missing))


_READINESS_CONFLICTS = {
    "model_dependencies_missing", "gpu_unsupported", "upscaler_requires_0519",
    "upscaler_ckpt_missing", "upscaler_vae_missing",
    "latent_upscaler_ckpt_missing", "controlnet_ckpt_missing",
    "relayvsr_x4_requires_0520", "latent_upscaler_requires_0520",
    "controlnet_requires_0520", "dial_requires_0520",
    "dub_requires_tela_0521", "extend_requires_tela_0521",
    "guidance_requires_tela_0521", "slg_requires_tela_0521",
    "vae_dec_fp16_requires_0522", "vae_dec_fp16_missing_weights",
    "text_w4a16_requires_0522", "text_int4_missing_prebuilt_0522",
    "attn_fp8_requires_ada",
    "spectral_requires_0523", "liteca_requires_0524", "taomate_requires_0524",
}


def _plan_readiness(plan: dict[str, Any], task_kind: str) -> dict[str, Any]:
    reasons = [c["message"] for c in plan.get("conflicts", [])
               if c["id"] in _READINESS_CONFLICTS or (c["hard"] and c["layer"] == "L0")]
    reasons.extend(c["message"] for c in plan.get("model_conflicts", []))
    tela_exe = app_attr("TELA_EXE", TELA_EXE)
    cublas_fn = app_attr("check_cublas_installed", check_cublas_installed)
    find_fn = app_attr("find_tool", find_tool)
    remote_scan: dict[str, Any] | None = None
    try:
        from studio.services.remote_engine import current_target as _remote_current_target

        if _remote_current_target() is not None:
            remote_scan = app_attr("scan_models_directory", scan_models_directory)(None)
    except Exception:
        remote_scan = None
    if remote_scan is not None:
        # Remote engine: the local binary and CUDA runtime are irrelevant, the server reports
        # its own readiness through /health (surfaced by the remote model scan).
        if remote_scan.get("remote_error"):
            reasons.insert(0, "无法连接远程引擎")
        elif not remote_scan.get("remote_ready") and not remote_scan.get("available_dit"):
            reasons.insert(0, "远程引擎尚未就绪")
    elif not tela_exe.is_file():
        reasons.insert(0, "未找到 Tela 引擎")
    elif not cublas_fn():
        reasons.insert(0, "缺少 Tela 所需的 CUDA 运行库")
    if task_kind in ("swap", "upscale") and not (find_fn("ffmpeg") and find_fn("ffprobe")):
        reasons.append("缺少 FFmpeg 或 ffprobe")
    return {"ready": not reasons, "reasons": reasons}


def _validate_l0_l2_l3_common(
    *,
    task_kind: str,  # "video" | "swap" | "image"
    submode: str,
    effective_ckpt: str,
    effective_lora: str,
    lora2_file: str,
    extra_loras: list[dict[str, Any]] | None = None,
    lora_mode: str,
    dwd_adapter: str,
    dit_quant: str,
    text_quant: str = "auto",
    attn_quant: str = "auto",
    vae_dec_quant: str = "int8",
    ref_cache: str = "off",
    swap_engine: str = "ref2va",
    sampler: str,
    steps: int,
    knots_raw: str,
    shift: str,
    cfg: float,
    step_cache: str,
    gpu_cc: int,
    tela_version: str = "",
    models_dir: str,
    expert_override: bool,
    tela_caps: dict[str, Any] | None = None,
    scan: dict[str, Any] | None = None,
    has_keyframes: bool = False,
) -> tuple[list[dict[str, Any]], str]:
    """Runs L0/L1/L2/L3 priority checks shared across Video, Swap, and Image."""
    conflicts: list[dict[str, Any]] = []
    cc_supported_fn = app_attr("_is_gpu_cc_supported", _is_gpu_cc_supported)
    ver_at_least = app_attr("tela_version_at_least", tela_version_at_least)
    scan_fn = app_attr("scan_models_directory", scan_models_directory)
    compute_tela_capabilities = app_attr("compute_tela_capabilities", _default_compute_tela_capabilities)

    ckpt_prec = infer_ckpt_precision(effective_ckpt)
    ckpt_role = infer_ckpt_role(effective_ckpt)
    lora_fam = infer_lora_family(effective_lora)
    lora_role = infer_lora_role(effective_lora)
    has_dwd = bool(dwd_adapter and dwd_adapter.strip().lower() not in ("", "none"))
    is_lowbit = ckpt_prec in ("nvfp4", "int4")
    is_remake = task_kind == "swap" and swap_engine in ("viggle_swap", "viggle_edit")

    # Validate knots syntax safely (L3 hard)
    valid_knots = ""
    knot_steps = 0
    if (knots_raw or "").strip():
        try:
            valid_knots = validate_knots_csv(knots_raw)
            knot_steps = len(valid_knots.split(",")) - 1
        except RuntimeError as exc:
            _add_conflict(
                conflicts,
                cid="invalid_knots",
                layer="L3",
                severity="error",
                hard=True,
                message=str(exc),
                fix_label="清空无效 Sigmas",
                fix_patch={"knots": ""},
            )

    # L0: GPU architecture & hardware quant gates
    turing_ok = cc_supported_fn(75, tela_version=tela_version, tela_caps=tela_caps)
    if gpu_cc > 0 and not cc_supported_fn(gpu_cc, tela_version=tela_version, tela_caps=tela_caps):
        min_sm = "75" if turing_ok else "86"
        _add_conflict(
            conflicts,
            cid="gpu_unsupported",
            layer="L0",
            severity="error",
            hard=True,
            message=(
                f"当前显卡架构 sm_{gpu_cc} 不受当前 Tela 内核支持"
                f"（{'升级 tela v0.5.20+ 并使用含 sm_75 编译版可支持 Turing；' if 75 <= gpu_cc < 86 and not turing_ok else ''}"
                f"需 sm_{min_sm}+）。"
            ),
        )
    elif 75 <= gpu_cc < 86:
        _add_conflict(
            conflicts,
            cid="gpu_turing_sm75_advisory",
            layer="L0",
            severity="warn",
            hard=False,
            message=(
                f"当前显卡为 Turing 架构 (sm_{gpu_cc})：tela v0.5.20 已新增 Turing 编译与运行时兼容，"
                "但 GitHub 官方预编译发布包仅含 sm_86/89/120，运行 Turing 需使用含 sm_75 的自编译 tela.exe。"
            ),
        )
    dq = (dit_quant or "auto").strip().lower()
    if (ckpt_prec == "nvfp4" or dq in ("nvfp4", "nvfp4a8")) and 0 < gpu_cc < 120:
        _add_conflict(
            conflicts,
            cid="nvfp4_requires_blackwell",
            layer="L0",
            severity="error",
            hard=True,
            message=f"NVFP4 仅支持 RTX 50 系 Blackwell (sm_120+)，当前显卡为 sm_{gpu_cc}，请换用 INT4/INT8 底座。",
            fix_label="切回自动底座与精度",
            fix_patch={"checkpoint": "auto", "dit_quant": "auto"},
        )
    if dq == "w4a4" and gpu_cc >= 90:
        _add_conflict(
            conflicts,
            cid="w4a4_removed_sm90",
            layer="L0",
            severity="error",
            hard=True,
            message=f"dit=w4a4 在 sm_{gpu_cc} (40/50 系) 已被硬件移除，请改用 dit=auto / w4a8 / nvfp4。",
            fix_label="DiT 精度切回自动",
            fix_patch={"dit_quant": "auto"},
        )
    aq_low = (attn_quant or "auto").strip().lower()
    if aq_low == "fp4":
        if 0 < gpu_cc < 120:
            _add_conflict(
                conflicts,
                cid="attn_fp4_requires_blackwell",
                layer="L0",
                severity="error",
                hard=True,
                message=f"NVFP4 注意力 (`attn=fp4`) 仅支持 RTX 50 系 Blackwell (sm_120+)，当前显卡为 sm_{gpu_cc}。",
                fix_label="注意力精度切回自动",
                fix_patch={"attn_quant": "auto"},
            )
        elif not ver_at_least(tela_version, (0, 4, 11)):
            _add_conflict(
                conflicts,
                cid="attn_fp4_requires_tela_0411",
                layer="L0",
                severity="error",
                hard=True,
                message=f"NVFP4 注意力 (`attn=fp4`) 需 tela v0.4.11+（当前本机为 tela {tela_version}），请升级 bin/tela.exe 或切回自动。",
                fix_label="注意力精度切回自动",
                fix_patch={"attn_quant": "auto"},
            )
    elif aq_low == "fp8" and 0 < gpu_cc < 89:
        _add_conflict(
            conflicts,
            cid="attn_fp8_requires_ada",
            layer="L0",
            severity="error",
            hard=True,
            message=f"FP8 注意力 (`attn=fp8`) 需 RTX 40 系 Ada 及以上 (sm_89+)，当前显卡为 sm_{gpu_cc}。",
            fix_label="注意力精度切回自动",
            fix_patch={"attn_quant": "auto"},
        )
    eff_caps = tela_caps if isinstance(tela_caps, dict) else compute_tela_capabilities(tela_version, probe_cli=True)
    eff_scan: dict[str, Any]
    if isinstance(scan, dict):
        eff_scan = scan
    elif models_dir and Path(models_dir).is_dir():
        eff_scan = scan_fn(Path(models_dir), gpu_cc=gpu_cc, tela_version=tela_version)
    else:
        eff_scan = {}

    eff_tq = app_attr("_normalize_text_quant", _normalize_text_quant)(text_quant)
    ampere_te_nvfp4_ok = eff_tq == "nvfp4" and ver_at_least(tela_version, (0, 5, 11)) and gpu_cc >= 86
    if eff_tq in ("nvfp4", "nvfp4a8") and 0 < gpu_cc < 120 and not ampere_te_nvfp4_ok:
        _add_conflict(
            conflicts,
            cid="text_nvfp4_requires_blackwell",
            layer="L0",
            severity="error",
            hard=True,
            message=(
                f"文本编码器量化 `text={eff_tq}` 需 RTX 50 系 (sm_120+){'，或升级 tela v0.5.11+ 以在 RTX 30/40 系 (sm_86+) 运行 NVFP4-AWQ' if eff_tq == 'nvfp4' else ''}，当前显卡为 sm_{gpu_cc}，请在设置切换 auto / w4a8 / int4。"
            ),
        )
    elif eff_tq == "w4a16" and not eff_caps.get("text_w4a16"):
        _add_conflict(
            conflicts,
            cid="text_w4a16_requires_0522",
            layer="L0",
            severity="error",
            hard=True,
            message=f"文本编码器量化 `text=w4a16` 需 tela v0.5.22+（当前为 tela {tela_version or '未知'}），请升级 bin/tela.exe 或切换 auto / int4。",
            fix_label="文本量化切回 auto",
            fix_patch={"text_quant": "auto"},
        )
    elif eff_tq in ("int4", "w4a8") and eff_caps.get("text_w4a16"):
        avail_tes = eff_scan.get("available_text_encoders") or []
        cat_entries_te = eff_scan.get("catalog") or []
        has_prebuilt_w4a8 = any(str(te.get("precision") or "").lower() == "w4a8" for te in avail_tes)
        int8_cat_on = any(e.get("id") == "qwen3vl_int8" and e.get("installed") for e in cat_entries_te)
        int4_cat_off = any(e.get("id") == "qwen3vl_int4" and not e.get("installed") for e in cat_entries_te)
        if (bool(avail_tes) and not has_prebuilt_w4a8) or (int8_cat_on and int4_cat_off):
            _add_conflict(
                conflicts,
                cid="text_int4_missing_prebuilt_0522",
                layer="L1",
                severity="error",
                hard=True,
                message=(
                    f"tela v0.5.22+ 中 `--quant text={eff_tq}` 严格路由到预量化文件 `qwen3vl_32b_minimax_h3_int4.safetensors` (14.7 GB)，"
                    "缺失时引擎会直接报错退出。请在『模型管家』下载 `qwen3vl_int4`，或在设置切换为 `auto` / `w4a16`（使用已有 INT8 权重的 CPU 实时重排）。"
                ),
                fix_label="文本量化切为 auto",
                fix_patch={"text_quant": "auto"},
            )

    vdq_low = (vae_dec_quant or "").strip().lower()
    if vdq_low == "int4" and gpu_cc >= 90:
        _add_conflict(
            conflicts,
            cid="vae_dec_int4_sm90",
            layer="L0",
            severity="warn",
            hard=False,
            message=f"vae-video-dec=int4 在 sm_{gpu_cc} (40/50 系) 不可用，已自动回退为 int8。",
            fix_label="VAE 解码切为 int8",
            fix_patch={"vae_dec_quant": "int8"},
        )
    elif vdq_low == "int8:bf16" and not ver_at_least(tela_version, (0, 4, 16)):
        _add_conflict(
            conflicts,
            cid="vae_dec_bf16_requires_tela_0416",
            layer="L0",
            severity="error",
            hard=True,
            message=f"`vae-video-dec=int8:bf16` 需 tela v0.4.16+（当前为 tela {tela_version}），请升级引擎或切回默认 int8。",
            fix_label="VAE 解码切为 int8",
            fix_patch={"vae_dec_quant": "int8"},
        )
    elif vdq_low == "fp16":
        if not eff_caps.get("vae_video_dec_fp16"):
            _add_conflict(
                conflicts,
                cid="vae_dec_fp16_requires_0522",
                layer="L0",
                severity="error",
                hard=True,
                message=f"`vae-video-dec=fp16` 原生无损解码需 tela v0.5.22+（当前为 tela {tela_version or '未知'}），请升级 bin/tela.exe 或切回默认 `int8`。",
                fix_label="VAE 解码切为 int8",
                fix_patch={"vae_dec_quant": "int8"},
            )
        else:
            cat_entries_vae = eff_scan.get("catalog") or []
            if cat_entries_vae and not any(e.get("id") == "video_vae_fp16" and e.get("installed") for e in cat_entries_vae):
                _add_conflict(
                    conflicts,
                    cid="vae_dec_fp16_missing_weights",
                    layer="L1",
                    severity="error",
                    hard=True,
                    message="`vae-video-dec=fp16` 原生无损解码需安装 `minimax_h3_video_vae_fp16.safetensors` (4.8 GB)，请在『模型管家』下载或切回默认 `int8`。",
                    fix_label="VAE 解码切为 int8",
                    fix_patch={"vae_dec_quant": "int8"},
                )

    rc_low = (ref_cache or "off").strip().lower()
    if rc_low not in ("", "off") and not ver_at_least(tela_version, (0, 4, 9)):
        _add_conflict(
            conflicts,
            cid="ref_cache_requires_tela_049",
            layer="L0",
            severity="error",
            hard=True,
            message=f"DnA 参考缓存 (`--ref-cache`) 需 tela v0.4.9+（当前为 tela {tela_version}），请升级引擎或关闭参考缓存。",
            fix_label="关闭参考缓存",
            fix_patch={"ref_cache": "off"},
        )

    if is_remake and not ver_at_least(tela_version, (0, 4, 19)):
        _add_conflict(
            conflicts,
            cid="viggle_remake_requires_tela_0419",
            layer="L0",
            severity="error",
            hard=True,
            message=f"Viggle Remake 模式 (`--remake` / `--pins`) 需 tela v0.4.19+（当前为 tela {tela_version}），请升级至 tela v0.4.21。",
            fix_label="切回 Ref2VA 换人",
            fix_patch={"swap_engine": "ref2va", "checkpoint": "auto"},
        )

    # L1: Task modality <-> Checkpoint role
    if task_kind in ("video", "image") and ckpt_role in ("remake_swap", "remake_edit"):
        _add_conflict(
            conflicts,
            cid="remake_ckpt_wrong_task",
            layer="L1",
            severity="error",
            hard=True,
            message=f"主模型 `{effective_ckpt}` 属于 Viggle Remake 专用底座，请在「视频换人」页的 Viggle Remake 模式中使用。",
            fix_label="切回自动底座",
            fix_patch={"checkpoint": "auto"},
        )
    elif task_kind in ("video", "swap") and ckpt_role == "image":
        _add_conflict(
            conflicts,
            cid="image_ckpt_in_video",
            layer="L1",
            severity="error",
            hard=True,
            message=f"主模型 `{effective_ckpt}` 是纯静态生图底座 (H3-Image)，无音频/视频流，在视频/换人模式下会直接崩溃。",
            fix_label="切回自动视频底座",
            fix_patch={"checkpoint": "auto"},
        )
    elif task_kind == "video" and submode == "fl2va" and ckpt_role == "ref2va":
        _add_conflict(
            conflicts,
            cid="fl2va_submode_ref_ckpt",
            layer="L1",
            severity="warn",
            hard=False,
            message="当前处于「首尾帧 (FL2VA)」子模式，但主模型为 Ref2VA 底座，首尾帧锁定效果会明显下降。",
            fix_label="自动匹配 FL2VA 底座",
            fix_patch={"checkpoint": "auto"},
        )
    elif task_kind == "video" and submode == "multiref" and ckpt_role == "fl2va" and not has_keyframes:
        _add_conflict(
            conflicts,
            cid="multiref_submode_fl2va_ckpt",
            layer="L1",
            severity="info",
            hard=False,
            message="当前处于「多参合拍」子模式，所选为 FL2VA 底座；多图融合建议改用 Ref2VA 底座以保持一致性（如仅需首尾帧锚定可忽略）。",
            fix_label="自动匹配 Ref2VA 底座",
            fix_patch={"checkpoint": "auto"},
        )
    elif task_kind == "swap" and is_remake:
        if ckpt_role not in ("remake_swap", "remake_edit"):
            _add_conflict(
                conflicts,
                cid="remake_requires_viggle_ckpt",
                layer="L1",
                severity="error",
                hard=True,
                message=f"Viggle Remake 模式必须使用 Viggle Remake 底座，当前所选 `{effective_ckpt}` 为普通 H3 底座。",
                fix_label="自动匹配 Viggle 底座",
                fix_patch={"checkpoint": "auto"},
            )
        elif swap_engine == "viggle_swap" and ckpt_role == "remake_edit":
            _add_conflict(
                conflicts,
                cid="remake_swap_edit_mismatch",
                layer="L1",
                severity="warn",
                hard=False,
                message="当前处于「Viggle 换人」模式，但底座选择了 `viggle_remake_edit`（视频编辑专用），建议切至「Viggle 视频编辑」或换回 swap 底座。",
                fix_label="切至 Viggle 视频编辑",
                fix_patch={"swap_engine": "viggle_edit"},
            )
        elif swap_engine == "viggle_edit" and ckpt_role == "remake_swap":
            _add_conflict(
                conflicts,
                cid="remake_edit_swap_mismatch",
                layer="L1",
                severity="warn",
                hard=False,
                message="当前处于「Viggle 视频编辑」模式，但底座选择了 `viggle_remake_swap`（换人专用），建议切至「Viggle 换人」或换回 edit 底座。",
                fix_label="切至 Viggle 换人",
                fix_patch={"swap_engine": "viggle_swap"},
            )
    elif task_kind == "swap" and not is_remake and ckpt_role in ("remake_swap", "remake_edit"):
        target_eng = "viggle_edit" if ckpt_role == "remake_edit" else "viggle_swap"
        _add_conflict(
            conflicts,
            cid="ref2va_mode_with_remake_ckpt",
            layer="L1",
            severity="error",
            hard=False,
            message=f"所选 `{effective_ckpt}` 是 Viggle Remake 专用底座，需开启对应的 Viggle Remake 引擎模式（自动配置 6 步曲线与 `--remake on`）。",
            fix_label="切换至 Viggle Remake 模式",
            fix_patch={"swap_engine": target_eng},
            expert_override=expert_override,
        )
    elif task_kind == "swap" and not is_remake and ckpt_role == "fl2va":
        _add_conflict(
            conflicts,
            cid="swap_fl2va_ckpt",
            layer="L1",
            severity="warn",
            hard=False,
            message="视频换人应使用 Ref2VA / Singularity 底座，当前所选为 FL2VA 底座。",
            fix_label="自动匹配 Ref2VA 底座",
            fix_patch={"checkpoint": "auto"},
        )

    # L2: Checkpoint file format <-> dit_quant <-> lora_mode <-> DWD
    if dq not in ("", "auto"):
        if ckpt_prec == "nvfp4" and dq not in ("nvfp4", "nvfp4a8"):
            _add_conflict(
                conflicts,
                cid="quant_mismatch_nvfp4",
                layer="L2",
                severity="error",
                hard=True,
                message=f"所选底座为预量化 NVFP4 文件，但 DiT 精度设为 `{dq}`，引擎仅接受 `nvfp4` / `nvfp4a8`。",
                fix_label="DiT 精度切回自动",
                fix_patch={"dit_quant": "auto"},
            )
        elif ckpt_prec == "int4" and dq not in ("w4a8", "w4a4", "int4"):
            _add_conflict(
                conflicts,
                cid="quant_mismatch_int4",
                layer="L2",
                severity="error",
                hard=True,
                message=f"所选底座为预量化 INT4 文件，但 DiT 精度设为 `{dq}`，引擎仅接受 `w4a8`。",
                fix_label="DiT 精度切回自动",
                fix_patch={"dit_quant": "auto"},
            )
        elif ckpt_prec == "int8" and dq in ("nvfp4", "nvfp4a8", "w4a8", "w4a4", "int4"):
            _add_conflict(
                conflicts,
                cid="quant_mismatch_int8",
                layer="L2",
                severity="error",
                hard=True,
                message=f"所选底座为 INT8 文件，不能直接以 `{dq}` 运行（需在模型管家先量化导出 NVFP4/INT4 文件）。",
                fix_label="DiT 精度切回自动",
                fix_patch={"dit_quant": "auto"},
            )

    norm_extra_loras = list(extra_loras or [])
    if not norm_extra_loras and lora2_file and lora2_file.strip().lower() not in ("", "none"):
        norm_extra_loras = [{"file": lora2_file.strip(), "strength": 1.0, "mode": lora_mode}]
    has_any_lora = (effective_lora or "none").strip().lower() not in ("", "none") or bool(norm_extra_loras)
    any_fold_mode = (lora_mode or "auto").strip().lower() == "fold" or any(
        str(ex.get("mode") or "").strip().lower() == "fold" for ex in norm_extra_loras
    )
    if is_lowbit and has_any_lora and any_fold_mode:
        _add_conflict(
            conflicts,
            cid="lowbit_lora_fold",
            layer="L2",
            severity="error",
            hard=True,
            message="NVFP4 / INT4 预量化底座不支持 `:fold` 融合挂载 LoRA，必须使用 `:branch` 模式。",
            fix_label="LoRA 模式切为 branch",
            fix_patch={"lora_mode": "branch", "extra_lora_mode": "branch"},
        )

    stacked_accel: list[str] = []
    if lora_fam in ("pika", "pika_8step", "lightx2v", "anyflow2"):
        stacked_accel.append(effective_lora)
    for ex in norm_extra_loras:
        ex_f = str(ex.get("file") or "").strip()
        if infer_lora_family(ex_f) in ("pika", "pika_8step", "lightx2v", "anyflow2"):
            stacked_accel.append(ex_f)
    if len(stacked_accel) >= 2:
        _add_conflict(
            conflicts,
            cid="multi_accel_lora_stack",
            layer="L3",
            severity="error",
            hard=False,
            message=f"同时叠加了多个步数加速/蒸馏 LoRA（{', '.join(stacked_accel[:3])}），可能导致画面过曝或运动塌陷；建议只保留 1 个加速 LoRA，其余改挂普通风格/角色 LoRA。",
            fix_label="只保留主 LoRA",
            fix_patch={"lora2": "", "extra_loras": []},
            expert_override=expert_override,
        )

    if has_dwd:
        if is_lowbit or ckpt_role != "fl2va":
            scan = scan_fn(Path(models_dir) if models_dir else None, gpu_cc=gpu_cc, tela_version=tela_version)
            fl2va_int8 = next(
                (d["filename"] for d in scan.get("available_dit", []) if d["role"] == "fl2va" and d["precision"] == "int8"),
                "",
            )
            fix_p = {"checkpoint": fl2va_int8} if fl2va_int8 else {"dwd_adapter": ""}
            fix_l = "切至 FL2VA INT8 底座" if fl2va_int8 else "关闭 DWD 适配器"
            _add_conflict(
                conflicts,
                cid="dwd_requires_fl2va_int8",
                layer="L2",
                severity="error",
                hard=True,
                message="pi-H3 1.5 DWD 适配器仅支持非低比特的 FL2VA INT8/BF16 底座（不能与 NVFP4/INT4 或 Ref2VA 混用）。",
                fix_label=fix_l,
                fix_patch=fix_p,
            )
        if has_any_lora:
            _add_conflict(
                conflicts,
                cid="dwd_with_lora",
                layer="L2",
                severity="error",
                hard=False,
                message="启用 pi-H3 DWD 4 步模式时不应同时叠加主/副 LoRA（可能触发 DiT adapter overlay 冲突或崩坏）。",
                fix_label="清空主/副 LoRA",
                fix_patch={"lora": "none", "lora2": "", "extra_loras": []},
                expert_override=expert_override,
            )
        samp_low = (sampler or "auto").strip().lower()
        if samp_low not in ("", "auto", "piflow") or valid_knots or (steps > 0 and steps != 4) or cfg > 1.0:
            _add_conflict(
                conflicts,
                cid="dwd_sampling_mismatch",
                layer="L3",
                severity="error",
                hard=False,
                message="pi-H3 DWD 需配合 `piflow` 采样器 + `4 步` + `CFG=1.0`（且留空手动 Sigmas）。",
                fix_label="套用 pi-H3 4步标准采样",
                fix_patch={"sampler": "piflow", "steps": 4, "knots": "", "shift": "", "cfg": 1.0, "step_cache": "off"},
                expert_override=expert_override,
            )

    # L3: Pipeline / LoRA <-> Sampler / Knots / Shift / CFG / TeaCache / LiteCa
    samp_low = (sampler or "auto").strip().lower()
    sc_low = (step_cache or "off").strip().lower()
    is_omni = _infer_is_fasth3_omni(effective_ckpt)

    if task_kind in ("video", "swap") and not is_remake and sc_low == "liteca":
        if isinstance(tela_caps, dict) and "step_cache_liteca" in tela_caps:
            liteca_ok = bool(tela_caps.get("step_cache_liteca"))
        else:
            liteca_ok = bool(compute_tela_capabilities(tela_version, probe_cli=True).get("step_cache_liteca"))
        if not liteca_ok:
            _add_conflict(
                conflicts,
                cid="liteca_requires_0524",
                layer="L0",
                severity="error",
                hard=True,
                message=f"LiteCa 加速缓存 (`--step-cache liteca`) 需 tela v0.5.24+（当前本机为 tela {tela_version or '未知'}）。",
                fix_label="改用 TeaCache",
                fix_patch={"step_cache": "tea"},
            )
        else:
            resolved_sc_steps = (
                knot_steps
                if valid_knots
                else (
                    int(steps)
                    if steps and int(steps) > 0
                    else (
                        4
                        if (has_dwd or lora_fam in ("dwd", "anyflow2") or (lora_fam == "lightx2v" and "4step" in (effective_lora or "").lower()))
                        else (
                            6
                            if lora_fam == "pika"
                            else (
                                8
                                if lora_fam in ("lightx2v", "pika_8step") or is_omni
                                else (
                                    (4 if "4step" in (effective_ckpt or "").lower() else 8)
                                    if _infer_is_baked_fast_ckpt(effective_ckpt)
                                    else 25
                                )
                            )
                        )
                    )
                )
            )
            if samp_low in VALID_SAMPLERS:
                resolved_sc_samp = samp_low
            elif has_dwd or lora_fam == "dwd":
                resolved_sc_samp = "piflow"
            elif lora_fam == "pika":
                resolved_sc_samp = "lcm"
            else:
                resolved_sc_samp = "euler"
            if resolved_sc_steps < 10 or resolved_sc_samp not in ("euler", "piflow", "res_multistep", "dpmpp_2m"):
                _add_conflict(
                    conflicts,
                    cid="liteca_auto_bypass_warn",
                    layer="L3",
                    severity="warn",
                    hard=False,
                    message=f"LiteCa 步缓存仅在总步数 ≥ 10 且采样器为 euler/piflow/res_multistep/dpmpp_2m 时激活（当前约为 {resolved_sc_steps} 步 · {resolved_sc_samp}），引擎将自动旁路 (bypass)。",
                )

    if samp_low not in ("", "auto", "lcm", "euler", "piflow"):
        if samp_low not in VALID_SAMPLERS:
            _add_conflict(
                conflicts,
                cid="invalid_sampler",
                layer="L3",
                severity="error",
                hard=True,
                message=f"不支持的采样器：`{sampler}`（可选 lcm / euler / piflow / euler_ancestral / res_2s / res_multistep / dpmpp_2m / dpmpp_2m_sde / er_sde / dpmpp_3m_sde）。",
                fix_label="切回自动采样器",
                fix_patch={"sampler": "auto"},
            )
        elif samp_low == "res_multistep" and not ver_at_least(tela_version, (0, 5, 3)):
            _add_conflict(
                conflicts,
                cid="sampler_requires_053",
                layer="L0",
                severity="error",
                hard=True,
                message=f"采样器 `{samp_low}` 需 tela v0.5.3+（当前本机为 tela {tela_version}），请升级引擎或切回 `euler`。",
                fix_label="切回 euler",
                fix_patch={"sampler": "euler"},
            )
        elif samp_low == "res_2s":
            if isinstance(tela_caps, dict) and "res_2s" in tela_caps:
                res2s_ok = bool(tela_caps.get("res_2s"))
            else:
                res2s_ok = bool(compute_tela_capabilities(tela_version, probe_cli=True).get("res_2s"))
            if not res2s_ok:
                _add_conflict(
                    conflicts,
                    cid="sampler_requires_0519",
                    layer="L0",
                    severity="error",
                    hard=True,
                    message=f"采样器 `res_2s` 需 tela main / v0.5.19+（当前本机为 tela {tela_version}），请升级引擎或切回 `euler`。",
                    fix_label="切回 euler",
                    fix_patch={"sampler": "euler"},
                )
        elif samp_low != "res_multistep" and not ver_at_least(tela_version, (0, 5, 5)):
            _add_conflict(
                conflicts,
                cid="sampler_requires_055",
                layer="L0",
                severity="error",
                hard=True,
                message=f"采样器 `{samp_low}` 需 tela v0.5.5+（当前本机为 tela {tela_version}），请升级引擎或切回 `euler`。",
                fix_label="切回 euler",
                fix_patch={"sampler": "euler"},
            )

    if task_kind == "image" and ckpt_role == "image" and lora_fam in ("pika", "pika_8step", "lightx2v", "codecopsd", "dwd"):
        _add_conflict(
            conflicts,
            cid="video_lora_on_image_ckpt",
            layer="L3",
            severity="error",
            hard=False,
            message=f"原生 H3-Image 生图底座已内置 6 步 PDD，不能挂视频加速 LoRA (`{effective_lora}`)。",
            fix_label="切为不使用 LoRA",
            fix_patch={"lora": "none"},
            expert_override=expert_override,
        )

    if task_kind in ("video", "swap") and lora_fam in ("codecopsd", "dwd"):
        _add_conflict(
            conflicts,
            cid="special_adapter_as_main_lora",
            layer="L3",
            severity="error",
            hard=True,
            message=f"`{effective_lora}` 属于专用适配器（CodecOPSD / DWD），请勿放在「主 LoRA」槽位。",
            fix_label="主 LoRA 切回自动",
            fix_patch={"lora": "auto"},
        )
    elif task_kind in ("video", "swap") and lora_role in ("fl2va", "ref2va") and ckpt_role in ("fl2va", "ref2va") and lora_role != ckpt_role:
        _add_conflict(
            conflicts,
            cid="lora_ckpt_role_mismatch",
            layer="L3",
            severity="error",
            hard=False,
            message=f"底座是 {ckpt_role.upper()}，但主 LoRA `{effective_lora}` 属于 {lora_role.upper()} 路线，跨线混挂会导致画面崩坏。",
            fix_label="自动匹配同线 LoRA",
            fix_patch={"lora": "auto"},
            expert_override=expert_override,
        )

    if task_kind in ("video", "swap") and not has_dwd and not is_remake:
        if lora_fam == "pika":
            if (valid_knots and knot_steps != 6) or (samp_low in ("euler", "piflow")) or (steps > 0 and steps != 6):
                _add_conflict(
                    conflicts,
                    cid="pika_sampling_conflict",
                    layer="L3",
                    severity="error",
                    hard=False,
                    message=f"Pika Flex 6 步蒸馏 LoRA 与当前采样参数冲突（采样器={samp_low or 'auto'}，Sigmas={knot_steps or steps}步），会严重拖慢且过采样发糊。",
                    fix_label="一键对齐 Pika 6步配置",
                    fix_patch={
                        "sampler": "lcm",
                        "steps": 0,
                        "knots": PIKA_6STEP_KNOTS,
                        "shift": "",
                        "cfg": 1.0,
                        "step_cache": "off",
                        "spark_tau": None,
                        "spark_warmup": None,
                        "spark_min_rows": None,
                    },
                    expert_override=expert_override,
                )
            if cfg > 1.0:
                _add_conflict(
                    conflicts,
                    cid="distill_cfg_gt_1",
                    layer="L3",
                    severity="error",
                    hard=False,
                    message="Pika 6 步蒸馏 LoRA 在 CFG=1.0 下训练，拉高 CFG 会导致画面过曝/畸变且耗时翻倍。",
                    fix_label="CFG 归 1.0",
                    fix_patch={"cfg": 1.0},
                    expert_override=expert_override,
                )
            if sc_low != "off":
                _add_conflict(
                    conflicts,
                    cid="teacache_on_short_steps",
                    layer="L3",
                    severity="warn",
                    hard=False,
                    message="6 步蒸馏流开启 TeaCache 跳步极易丢细节或闪烁，建议关闭。",
                    fix_label="关闭 TeaCache",
                    fix_patch={"step_cache": "off"},
                )
        elif lora_fam == "lightx2v":
            lx_target = 4 if "4step" in (effective_lora or "").lower() else 8
            if valid_knots or samp_low in ("lcm", "piflow") or (steps > 0 and steps != lx_target):
                _add_conflict(
                    conflicts,
                    cid="lightx2v_sampling_conflict",
                    layer="L3",
                    severity="error",
                    hard=False,
                    message=f"LightX2V {lx_target} 步 LoRA 需配合 `euler + {lx_target} 步 + Shift 6/3`（残留手动 Sigmas 会吞掉 Shift 并错配步数）。",
                    fix_label=f"一键对齐 LightX2V {lx_target}步",
                    fix_patch={
                        "sampler": "euler",
                        "steps": lx_target,
                        "knots": "",
                        "shift": "6/3",
                        "cfg": 1.0,
                        "step_cache": "off",
                        "spark_tau": None,
                        "spark_warmup": None,
                        "spark_min_rows": None,
                    },
                    expert_override=expert_override,
                )
            if cfg > 1.0:
                _add_conflict(
                    conflicts,
                    cid="distill_cfg_gt_1",
                    layer="L3",
                    severity="error",
                    hard=False,
                    message=f"LightX2V {lx_target} 步蒸馏 LoRA 要求 CFG=1.0，拉高 CFG 会画质崩坏且耗时翻倍。",
                    fix_label="CFG 归 1.0",
                    fix_patch={"cfg": 1.0},
                    expert_override=expert_override,
                )
            if sc_low != "off":
                _add_conflict(
                    conflicts,
                    cid="teacache_on_short_steps",
                    layer="L3",
                    severity="warn",
                    hard=False,
                    message=f"{lx_target} 步蒸馏流不建议叠加 TeaCache 跳步，易产生闪烁残影。",
                    fix_label="关闭 TeaCache",
                    fix_patch={"step_cache": "off"},
                )
        elif lora_fam == "anyflow2":
            if samp_low in ("lcm", "piflow") or (steps > 0 and steps not in (4, 6, 8)):
                _add_conflict(
                    conflicts,
                    cid="anyflow2_sampling_conflict",
                    layer="L3",
                    severity="warn",
                    hard=False,
                    message="AnyFlow 2.0 推荐使用 `euler + 4/6/8 步 + Shift 12/3 + CFG=1.0`。",
                    fix_label="对齐 AnyFlow 2.0 4步",
                    fix_patch={"sampler": "euler", "steps": 4, "knots": "", "shift": "12/3", "cfg": 1.0, "step_cache": "off"},
                )
            if cfg > 1.0:
                _add_conflict(
                    conflicts,
                    cid="distill_cfg_gt_1",
                    layer="L3",
                    severity="error",
                    hard=False,
                    message="AnyFlow 2.0 连续轨蒸馏在 CFG=1.0 下训练，拉高 CFG 会过曝或破坏运动轨迹。",
                    fix_label="CFG 归 1.0",
                    fix_patch={"cfg": 1.0},
                    expert_override=expert_override,
                )
        elif lora_fam == "none":
            is_baked_fast = _infer_is_baked_fast_ckpt(effective_ckpt)
            if samp_low in ("lcm", "piflow") and not (
                is_baked_fast and samp_low == "lcm" and "pika" in (effective_ckpt or "").lower()
            ):
                _add_conflict(
                    conflicts,
                    cid="native_wrong_sampler",
                    layer="L3",
                    severity="error",
                    hard=False,
                    message=f"未挂载蒸馏 LoRA / DWD 适配器，不能使用 `{samp_low}` 采样器，请切回 `euler`。",
                    fix_label="切回 euler 采样器",
                    fix_patch={"sampler": "euler"},
                    expert_override=expert_override,
                )
            if not is_omni and not is_baked_fast and ((valid_knots and knot_steps <= 8) or (not valid_knots and 0 < steps < 10)):
                _add_conflict(
                    conflicts,
                    cid="native_too_few_steps",
                    layer="L3",
                    severity="error",
                    hard=False,
                    message=f"无加速 LoRA 原生去噪仅跑 {knot_steps or steps} 步（疑似残留 6 步 Pika 曲线）无法收敛，建议用 CZX 15步或原生 25步。",
                    fix_label="切为原生 25步 + TeaCache",
                    fix_patch={"sampler": "euler", "knots": "", "steps": 25, "step_cache": "tea", "cfg": 1.0},
                    expert_override=expert_override,
                )

    if valid_knots and steps > 0:
        _add_conflict(
            conflicts,
            cid="knots_overrides_steps",
            layer="L3",
            severity="info",
            hard=False,
            message=f"已填写手动 Sigmas（{knot_steps} 步），其优先级高于步数框（{steps} 步），执行时以 Sigmas 为准。",
        )

    return conflicts, valid_knots


def _build_chained_post_upscale_cmd(
    *,
    stage2_in_str: str,
    final_out_str: str,
    upscaler_spec: str,
    models_args: list[str],
    doc: dict[str, Any],
    cfg: dict[str, Any],
    vram_budget: str,
    ram_flags: list[str],
    gpu_limit: int,
    crf: int,
    pix_fmt: str,
    preview_val: str = "on",
    video_codec_flags: list[str] | None = None,
) -> list[str]:
    """Builds Pass 2 standalone pixel upscaler command executed after Pass 1 latent upscaling."""
    tela_exe = app_attr("TELA_EXE", TELA_EXE)
    dev_flags_fn = app_attr("_device_cli_flags", _device_cli_flags)
    cmd: list[str] = [
        str(tela_exe),
        "render",
        *dev_flags_fn(doc, cfg),
        "-i",
        stage2_in_str,
        "--upscaler",
        upscaler_spec,
        *models_args,
    ]
    if vram_budget:
        cmd += ["--vram-budget", vram_budget]
    cmd += ram_flags
    if gpu_limit >= 10:
        cmd += ["--gpu-limit", f"{gpu_limit}%"]
    crf_val = max(0, min(51, int(crf)))
    if crf_val != 16:
        cmd += ["--crf", str(crf_val)]
    pf = (pix_fmt or "yuv420p").strip().lower()
    if pf in ("yuv420p", "yuv444p") and pf != "yuv420p":
        cmd += ["--pix-fmt", pf]
    if video_codec_flags:
        cmd += list(video_codec_flags)
    cmd += ["--preview", preview_val or "on", "-o", final_out_str]
    return cmd


_LINT_NEG_RE = re.compile(
    r"(?<![\w-])(never|not|no|without|cannot|can't|don't|do not|avoid|must not|"
    r"不要|不许|禁止|不能|不得|切勿|千万别)(?![\w-])",
    re.I,
)
_LINT_APPEAR_RE = re.compile(
    r"(face|hair|hairstyle|skin|complexion|garment|garments|clothing|outfit|costume|dress|robe|"
    r"accessories|accessory|blouse|skirt|apron|sleeve|collar|necklace|shoe|shoes)",
    re.I,
)
_LINT_SECTION_RE = re.compile(
    r"(subject_definitions|summary|retention_analysis|detailed_description|integrated_multimodal_description|"
    r"overall_soundscape|non_diegetic_music)\s*[:：]",
    re.I,
)
_LINT_ANCHOR_RE = re.compile(
    r"(?i)(appearance\s+is\s+decided\s+by\s+<picture\s*\d+>\s*alone[:：]?[^.]*\.?|"
    r"face,\s*hair,\s*skin,\s*body\s+proportions[^.]*\.?|"
    r"rebuilt\s+from\s+<picture\s*\d+>[^.]*\.?)"
)


def _strip_lint_anchor(s: str) -> str:
    return _LINT_ANCHOR_RE.sub(" ", s or "")


def _lint_prompt_density(
    text: str,
    *,
    cfg: float = 1.0,
    is_viggle_edit: bool = False,
) -> list[str]:
    """Non-blocking slot-density check respecting CFG<=1 positivity and Viggle edit exclusion."""
    body = (text or "").strip()
    if not body:
        return []
    warns: list[str] = []
    if float(cfg or 1.0) <= 1.0:
        scan = body
        for safe in ("without any rewrite", "without modifying", "are not retained", "is not retained", "remain intact", "no rewrite"):
            scan = re.sub(re.escape(safe), " ", scan, flags=re.I)
        negs = [m.group(1) for m in _LINT_NEG_RE.finditer(scan) if m.group(1).strip().upper() not in ("N/A", "NA")]
        if negs:
            uniq = sorted({n.lower() for n in negs})
            warns.append(
                f"提示词密度体检：检测到 {len(negs)} 处否定表述（{'、'.join(uniq[:5])}）。在 CFG≤1 时引擎易将否定词反向执行，建议改用正向限定（如 only / exactly as in <Picture N>）。"
            )
    if is_viggle_edit:
        return warns

    dd = ""
    m = re.search(r"(?:detailed_description|integrated_multimodal_description)\s*[:：]", body, re.I)
    if m:
        tail = body[m.end():]
        m2 = re.search(r"\n\s*(?:overall_soundscape|non_diegetic_music)\s*[:：]", tail, re.I)
        dd = tail[:m2.start()] if m2 else tail
    per_shot = 0
    for line in dd.splitlines():
        if re.match(r"\s*\[?\s*Shot\s*\d+\]?", line, re.I) and _LINT_APPEAR_RE.search(_strip_lint_anchor(line)):
            per_shot += 1
    if per_shot >= 2:
        warns.append(
            f"提示词密度体检：{per_shot} 个分镜段重复描写脸型/服装外观，易引发人物稀释；外观只写在 subject_definitions 一处即可。"
        )
    marks = list(_LINT_SECTION_RE.finditer(body))
    appear_segs = 0
    for idx, mk in enumerate(marks):
        end = marks[idx + 1].start() if idx + 1 < len(marks) else len(body)
        if _LINT_APPEAR_RE.search(_strip_lint_anchor(body[mk.end():end])):
            appear_segs += 1
    if appear_segs >= 4:
        warns.append(
            f"提示词密度体检：外观描写分散在 {appear_segs} 个区块，长镜头后半段易丢失服装细节，建议集中到 subject_definitions。"
        )
    return warns


__all__ = [
    "PlanDiagnostics",
    "StageSizeChain",
    "TaskCompilerProtocol",
    "_GUARDED_CLI_FLAGS",
    "_LINT_ANCHOR_RE",
    "_LINT_APPEAR_RE",
    "_LINT_NEG_RE",
    "_LINT_SECTION_RE",
    "_READINESS_CONFLICTS",
    "_add_conflict",
    "_add_model_readiness",
    "_audit_extra_cli_args",
    "_build_chained_post_upscale_cmd",
    "_compute_streaming_budget",
    "_enrich_vram_plan_policy",
    "_format_cmd_display",
    "_format_vram_budget_gb",
    "_lint_prompt_density",
    "_plan_readiness",
    "_strip_lint_anchor",
    "_validate_l0_l2_l3_common",
    "compute_safe_vram_gb",
    "compute_vram_budget_presets",
    "estimate_resident_weight_gb",
    "evaluate_vram_and_window",
    "should_auto_window",
]
