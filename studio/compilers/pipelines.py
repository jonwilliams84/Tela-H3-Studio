# -*- coding: utf-8 -*-
"""Task plan compilers (video, swap, image, upscale) and TASK_COMPILER_REGISTRY."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any

from studio.compilers.media_grid import (
    HARD_SINGLE_WINDOW_FRAMES,
    MAX_SAFE_SINGLE_PASS_SECONDS,
    MULTISTEP_SAMPLERS,
    _analyze_video_window_safety,
    _is_audio_path,
    _is_video_path,
    _parse_custom_size,
    _parse_ref_item_modifiers,
    _split_ref_item_spec,
    align32,
    ceil_h3_window_frames,
    compute_window_for_beats,
    count_h3_windows,
    count_prompt_window_beats,
    infer_ckpt_precision,
    infer_ckpt_role,
    infer_lora_family,
    parse_and_validate_pins,
    parse_extra_cli_args,
    probe_media_file,
    recommend_long_video_beats,
    resolve_image_size,
    resolve_video_size,
    seconds_to_h3_frames,
)
from studio.compilers.solver_guards import (
    PlanDiagnostics,
    TaskCompilerProtocol,
    _add_conflict,
    _add_model_readiness,
    _audit_extra_cli_args,
    _build_chained_post_upscale_cmd,
    _compute_streaming_budget,
    _enrich_vram_plan_policy,
    _format_cmd_display,
    _lint_prompt_density,
    _validate_l0_l2_l3_common,
    compute_safe_vram_gb,
    evaluate_vram_and_window,
)
from studio.compilers.specs_features import (
    _build_controlnet_cli_args,
    _build_extend_cli_spec,
    _build_latent_upscaler_cli_spec,
    _build_mask_cli_spec,
    _build_upscaler_cli_spec,
    _build_v0521_inference_flags,
    _compute_pipeline_stage_sizes,
    _infer_default_total_steps,
    _is_resolved_ckpt_unpruned,
    _normalize_extra_loras,
    _normalize_shots_payload,
    _parse_dial_entries,
    _parse_refmod_entries,
    _parse_window_blend,
    _resolve_auto_text_encoder_cli,
    _resolve_effective_sampler,
    _resolve_effective_video_vae_cli,
    _resolve_effective_video_vae_decode_cli,
    _resolve_guide_mp,
    _resolve_nested_catalog_vae,
    _validate_and_format_ref_list,
    _validate_and_resolve_spectral,
    resolve_auto_checkpoint_and_lora,
    resolve_dwd_adapter,
    resolve_preview_cli_value,
    select_quant_and_lora_flags,
)
from studio.core.config_store import (
    _fallback_model_roots,
    _normalize_gpu_limit,
    _normalize_text_quant,
    _normalize_video_codec,
    _normalize_video_preset,
)
from studio.core.context import TELA_EXE, app_attr
from studio.core.hardware_doctor import (
    _device_cli_flags,
    _is_gpu_cc_supported,
    compute_ram_budget_flags,
    compute_tela_capabilities as _default_compute_tela_capabilities,
    resolve_effective_vram_budget_gb,
    tela_version_at_least,
)
from studio.model_registry import resolve_model_cli_spec, scan_models_directory

if TYPE_CHECKING:
    from studio.schemas import ImageGenReq, SwapGenReq, UpscaleReq, VideoGenReq


@dataclass(frozen=True)
class _CompilerRuntimeContext:
    """Normalized request/config/doctor inputs shared across the four task compilers."""

    models_dir: str
    extra_roots: list[Path]
    gpu_cc: int
    tela_ver: str
    vram_gb: float
    vram_free_gb: float
    commit_avail_gb: float
    policy: str
    text_quant: str
    text_int4: bool
    gpu_limit: int
    models_args: list[str]
    raw_doc_caps: dict[str, Any] | None


def _remote_scan_needed() -> bool:
    """True when the model scan is answered by a remote engine (no local models dir needed)."""
    try:
        from studio.services.remote_engine import current_target
    except ImportError:
        return False
    try:
        return current_target() is not None
    except Exception:
        return False


def _build_compiler_context(
    cfg: dict[str, Any],
    doc: dict[str, Any],
    req: Any,
    *,
    gpu_limit_zero_passthrough: bool = False,
) -> _CompilerRuntimeContext:
    """Extracts normalized hardware, config, and path inputs once per plan compilation."""
    models_dir = cfg.get("models_dir", "")
    extra_roots = app_attr("_fallback_model_roots", _fallback_model_roots)(cfg, doc)
    norm_tq_fn = app_attr("_normalize_text_quant", _normalize_text_quant)
    norm_lim_fn = app_attr("_normalize_gpu_limit", _normalize_gpu_limit)

    text_quant = norm_tq_fn(str(cfg.get("text_quant") or "auto"))
    text_int4 = bool(cfg.get("text_int4", False) or text_quant == "int4")

    if gpu_limit_zero_passthrough:
        gpu_limit = int(req.gpu_limit if req.gpu_limit is not None else cfg.get("gpu_limit", 0) or 0)
        if gpu_limit != 0:
            gpu_limit = norm_lim_fn(gpu_limit)
    else:
        gpu_limit = norm_lim_fn(req.gpu_limit if req.gpu_limit is not None else cfg.get("gpu_limit"))

    raw_doc_caps = doc.get("tela_caps") if isinstance(doc.get("tela_caps"), dict) else None
    # P0-3: omit `--models` when ComfyUI fallback roots exist so tela keeps discovering
    # them (TELA_MODELS in _tela_runtime_env still pins the primary root).
    models_args: list[str] = [] if extra_roots else ["--models", models_dir]
    return _CompilerRuntimeContext(
        models_dir=models_dir,
        extra_roots=extra_roots,
        gpu_cc=int(doc.get("gpu_cc") or 0),
        tela_ver=str(doc.get("tela_version") or ""),
        vram_gb=float(doc.get("vram_total_gb") or 0.0),
        vram_free_gb=float(doc.get("vram_free_gb") or 0.0),
        commit_avail_gb=float(doc.get("commit_avail_gb") or 0.0),
        policy=cfg.get("vram_policy", "auto"),
        text_quant=text_quant,
        text_int4=text_int4,
        gpu_limit=gpu_limit,
        models_args=models_args,
        raw_doc_caps=raw_doc_caps,
    )


def _resolve_compiler_doctor_and_caps(
    cfg: dict[str, Any],
    doc: dict[str, Any],
    tela_ver: str,
) -> tuple[dict[str, Any], list[str]]:
    """Resolves `tela_caps` (with CLI probing fallback) and host RAM budget flags."""
    compute_tela_capabilities = app_attr("compute_tela_capabilities", _default_compute_tela_capabilities)
    caps = doc.get("tela_caps") if isinstance(doc.get("tela_caps"), dict) else compute_tela_capabilities(tela_ver, probe_cli=True)
    ram_flags = app_attr("compute_ram_budget_flags", compute_ram_budget_flags)(
        cfg,
        ram_budget_supported=bool(caps.get("ram_budget", False)),
        spill_dir_supported=bool(caps.get("spill_dir", False)),
    )
    return caps, ram_flags


_NVENC_PRESETS = ("p1", "p2", "p3", "p4", "p5", "p6", "p7")
_X264_PRESETS = (
    "ultrafast",
    "superfast",
    "veryfast",
    "faster",
    "fast",
    "medium",
    "slow",
    "slower",
    "veryslow",
    "placebo",
)


def _build_video_codec_flags(cfg: dict[str, Any], caps: dict[str, Any] | None) -> list[str]:
    """Emits `--video-codec` and `--video-preset` flags for video outputs when tela v0.5.24+ supports NVENC."""
    if not isinstance(caps, dict) or not caps.get("video_codec_nvenc", False):
        return []
    vc = app_attr("_normalize_video_codec", _normalize_video_codec)(cfg.get("video_codec"))
    vp = app_attr("_normalize_video_preset", _normalize_video_preset)(cfg.get("video_preset"))
    flags: list[str] = []
    if vc != "libx264":
        flags += ["--video-codec", vc]
    if vc == "h264_nvenc":
        if not vp:
            vp = "p4"
        if vp in _NVENC_PRESETS:
            flags += ["--video-preset", vp]
    elif vc == "auto":
        if vp:
            flags += ["--video-preset", vp]
    else:
        if vp in _X264_PRESETS:
            flags += ["--video-preset", vp]
    return flags


def _resolve_req_upscaler(
    req: Any,
    *,
    scan: dict[str, Any],
    models_dir: str,
    doc: dict[str, Any],
    conflicts: list[dict[str, Any]],
) -> tuple[str, str]:
    """Builds `--upscaler` spec from shared PostUpscalerMixin request fields."""
    build_up_fn = app_attr("_build_upscaler_cli_spec", _build_upscaler_cli_spec)
    return build_up_fn(
        upscaler=getattr(req, "upscaler", "off"),
        scale=float(getattr(req, "upscaler_scale", 2.0) or 2.0),
        quant=str(getattr(req, "upscaler_quant", "int8") or "int8"),
        detail=float(getattr(req, "upscaler_detail", 1.0) if getattr(req, "upscaler_detail", None) is not None else 1.0),
        interval=int(getattr(req, "upscaler_interval", 15) if getattr(req, "upscaler_interval", None) is not None else 15),
        color_fix=str(getattr(req, "upscaler_color_fix", "lab") or "lab"),
        batch_size=0,
        overlap=2,
        tile=int(getattr(req, "upscaler_tile", 0) or 0),
        tile_overlap=64,
        noise=1.0,
        seed=-1,
        scan=scan,
        models_dir=models_dir,
        doc=doc,
        conflicts=conflicts,
    )


def _resolve_req_controlnet(
    req: Any,
    *,
    scan: dict[str, Any],
    doc: dict[str, Any],
    conflicts: list[dict[str, Any]],
    is_preview: bool,
    effective_ckpt: str,
    extra_loras: list[dict[str, Any]],
    step_cache: str,
    eff_ref_tokens: str,
    use_window: bool,
    submode: str,
    is_remake: bool,
) -> tuple[str, str]:
    """Builds `--controlnet` + `--control` args from ControlNetMixin request fields."""
    build_cn_fn = app_attr("_build_controlnet_cli_args", _build_controlnet_cli_args)
    return build_cn_fn(
        controlnet=getattr(req, "controlnet", "off"),
        control_media=getattr(req, "control_media", ""),
        strength=float(getattr(req, "controlnet_strength", 1.0) if getattr(req, "controlnet_strength", None) is not None else 1.0),
        start=float(getattr(req, "controlnet_start", 0.0) if getattr(req, "controlnet_start", None) is not None else 0.0),
        end=float(getattr(req, "controlnet_end", 1.0) if getattr(req, "controlnet_end", None) is not None else 1.0),
        scan=scan,
        doc=doc,
        conflicts=conflicts,
        is_preview=is_preview,
        effective_ckpt=effective_ckpt,
        dit_quant=req.dit_quant,
        lora_mode=req.lora_mode,
        extra_loras=extra_loras,
        step_cache=step_cache,
        ref_cache=req.ref_cache,
        eff_ref_tokens=eff_ref_tokens,
        use_window=use_window,
        submode=submode,
        is_remake=is_remake,
    )


def _finalize_chained_upscale_commands(
    cmd: list[str],
    *,
    target_size: str,
    out_path_str: str,
    is_preview: bool,
    lu_spec: str,
    lu_meta: dict[str, Any],
    upscaler_spec: str,
    upscaler_scale: float,
    upscaler_fam: str,
    models_args: list[str],
    doc: dict[str, Any],
    cfg: dict[str, Any],
    vplan: dict[str, Any],
    ram_flags: list[str],
    gpu_limit: int,
    crf: int,
    pix_fmt: str,
    conflicts: list[dict[str, Any]],
    preview_val: str = "on",
    video_codec_flags: list[str] | None = None,
) -> tuple[dict[str, Any], bool, list[str], str, str]:
    """Finalizes `-o` and optional Pass-2 chained pixel-upscale command & display string."""
    stage_sizes = _compute_pipeline_stage_sizes(
        target_size,
        latent_upscaler_spec=lu_spec,
        latent_scale=float(lu_meta.get("scale") or 2.0),
        upscaler_spec=upscaler_spec,
        upscaler_scale=upscaler_scale,
        upscaler_family=upscaler_fam,
    )
    chained_two_pass = bool(lu_spec and upscaler_spec)
    post_upscale_cmd: list[str] = []
    stage2_tmp_path = ""
    if chained_two_pass:
        if max(stage_sizes["final_w"], stage_sizes["final_h"]) > 3840:
            _add_conflict(
                conflicts,
                cid="chained_lu_upscaler_highres_warn",
                layer="L5",
                severity="warn",
                hard=False,
                message=f"同时开启潜空间二采与像素超分后最终分辨率达 {stage_sizes['final_size']}（超过 4K），显存占用与耗时较高，建议原画布选择 0.5MP 或 480p 起步。",
            )
        if is_preview:
            stage2_tmp_path = "<stage2_latent_out.mp4>"
        else:
            out_p = Path(out_path_str)
            stage2_tmp_path = str(out_p.with_name(f"{out_p.stem}_stage2_tmp{out_p.suffix or '.mp4'}"))
        cmd += ["-o", stage2_tmp_path]
        chained_cmd_fn = app_attr("_build_chained_post_upscale_cmd", _build_chained_post_upscale_cmd)
        post_upscale_cmd = chained_cmd_fn(
            stage2_in_str=stage2_tmp_path,
            final_out_str=out_path_str,
            upscaler_spec=upscaler_spec,
            models_args=models_args,
            doc=doc,
            cfg=cfg,
            vram_budget=vplan["vram_budget"],
            ram_flags=ram_flags,
            gpu_limit=gpu_limit,
            crf=crf,
            pix_fmt=pix_fmt,
            preview_val=preview_val,
            video_codec_flags=video_codec_flags,
        )
        cmd_display = (
            f"# [阶段 1/2 · 一采 + 潜空间二采 (SelfLift) → {stage_sizes['stage2_size']}]\n"
            f"{_format_cmd_display(cmd)}\n"
            f"# [阶段 2/2 · 像素后处理超分 → {stage_sizes['final_size']}]\n"
            f"{_format_cmd_display(post_upscale_cmd)}"
        )
    else:
        cmd += ["-o", out_path_str]
        cmd_display = _format_cmd_display(cmd)
    return stage_sizes, chained_two_pass, post_upscale_cmd, stage2_tmp_path, cmd_display


def _build_compiled_plan_envelope(
    *,
    cmd: list[str],
    cmd_display: str,
    effective: dict[str, Any],
    vram_plan: dict[str, Any],
    conflicts: list[dict[str, Any]],
    extra_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Builds the canonical plan dict shared across all four task compilers."""
    diag = PlanDiagnostics.from_conflicts(conflicts)
    out: dict[str, Any] = {
        "ok": diag.ok,
        "cmd": cmd,
    }
    if extra_fields:
        for k in ("post_upscale_cmd", "stage2_tmp_path"):
            if k in extra_fields:
                out[k] = extra_fields[k]
    out["cmd_display"] = cmd_display
    out["effective"] = effective
    if extra_fields and "latent_upscaler_meta" in extra_fields:
        out["latent_upscaler_meta"] = extra_fields["latent_upscaler_meta"]
    out["vram_plan"] = vram_plan
    out["conflicts"] = conflicts
    if extra_fields and "model_conflicts" in extra_fields:
        out["model_conflicts"] = extra_fields["model_conflicts"]
    out["has_errors"] = diag.has_errors
    out["has_hard_errors"] = diag.has_hard_errors
    out["has_warnings"] = diag.has_warnings
    return out


SOURCE_SIZE_ASPECTS: frozenset[str] = frozenset({"source", "auto", "original", "原图"})
SOURCE_SIZE_MPS: frozenset[str] = frozenset({"source", "auto", "original", "原图"})
_IMAGE_MAX_PIXELS = 16_820_000
_ASPECT_RATIO_MAP: dict[str, float] = {
    "9:16": 9.0 / 16.0,
    "3:4": 3.0 / 4.0,
    "4:3": 4.0 / 3.0,
    "16:9": 16.0 / 9.0,
    "21:9": 21.0 / 9.0,
    "1:1": 1.0,
}


def _step_desc_from_cmd(cmd: list[str]) -> str:
    """Extracts human-readable step count description (`8步` / `6步(Sigmas)` / `自动步`) from a CLI cmd."""
    tokens = [str(t) for t in (cmd or [])]
    knots_val = ""
    steps_val = ""
    for idx, tok in enumerate(tokens):
        if tok == "--knots" and idx + 1 < len(tokens):
            knots_val = tokens[idx + 1]
        elif tok.startswith("--knots="):
            knots_val = tok.split("=", 1)[1]
        elif tok == "--steps" and idx + 1 < len(tokens):
            steps_val = tokens[idx + 1]
        elif tok.startswith("--steps="):
            steps_val = tok.split("=", 1)[1]
    if knots_val:
        parts = [p.strip() for p in knots_val.split(",") if p.strip()]
        if len(parts) >= 2:
            return f"{len(parts) - 1}步(Sigmas)"
    if steps_val:
        try:
            n = int(float(steps_val))
            if n > 0:
                return f"{n}步"
        except ValueError:
            pass
    return "自动步"


def _grid_size_for_source(w: int, h: int) -> tuple[int, int]:
    """Maps arbitrary source `(w, h)` onto nearest 32-multiple grid `<= 16_820_000` px without downscaling unless ceiling forces it."""
    if w <= 0 or h <= 0:
        return (1536, 2720)
    if w % 32 == 0 and h % 32 == 0 and w >= 256 and h >= 256 and w * h <= _IMAGE_MAX_PIXELS:
        return (w, h)
    target_ratio = w / float(h)
    min_scale = max(1.0, 256.0 / float(min(w, h)))
    sw_min = int(math.ceil(w * min_scale))
    sh_min = int(math.ceil(h * min_scale))
    min_gw = max(256, ((sw_min + 31) // 32) * 32)
    min_gh = max(256, ((sh_min + 31) // 32) * 32)
    if min_gw * min_gh <= _IMAGE_MAX_PIXELS:
        candidates: list[tuple[int, int]] = [(min_gw, min_gh)]
        gh_for_gw = max(min_gh, align32(int(round(min_gw / target_ratio))))
        for d in (-32, 0, 32):
            cand_h = gh_for_gw + d
            if cand_h >= min_gh and cand_h >= 256 and min_gw * cand_h <= _IMAGE_MAX_PIXELS:
                candidates.append((min_gw, cand_h))
        gw_for_gh = max(min_gw, align32(int(round(min_gh * target_ratio))))
        for d in (-32, 0, 32):
            cand_w = gw_for_gh + d
            if cand_w >= min_gw and cand_w >= 256 and cand_w * min_gh <= _IMAGE_MAX_PIXELS:
                candidates.append((cand_w, min_gh))
        return min(
            set(candidates),
            key=lambda wh: (
                abs((wh[0] / float(wh[1])) - target_ratio) / target_ratio,
                wh[0] * wh[1],
            ),
        )

    scale = math.sqrt(_IMAGE_MAX_PIXELS / float(w * h))
    base_w = max(256, (int(w * scale) // 32) * 32)
    base_h = max(256, (int(h * scale) // 32) * 32)
    ceil_cands: list[tuple[int, int]] = []
    for dw in (-64, -32, 0, 32, 64):
        for dh in (-64, -32, 0, 32, 64):
            cw = base_w + dw
            ch = base_h + dh
            if cw >= 256 and ch >= 256 and cw * ch <= _IMAGE_MAX_PIXELS:
                ceil_cands.append((cw, ch))
    if not ceil_cands:
        cw = max(256, min(6144, (base_w // 32) * 32))
        ch = max(256, min(6144, ((_IMAGE_MAX_PIXELS // cw) // 32) * 32))
        return (cw, ch)
    return min(
        set(ceil_cands),
        key=lambda wh: (
            abs((wh[0] / float(wh[1])) - target_ratio) / target_ratio,
            -(wh[0] * wh[1]),
        ),
    )


def _grid_size_for_aspect_and_pixels(ratio: float, target_pixels: float) -> tuple[int, int]:
    """Computes 32-aligned `(w, h)` matching *ratio* and *target_pixels* within `<= 16_820_000` px."""
    safe_ratio = max(0.1, min(10.0, float(ratio or 1.0)))
    safe_px = max(256.0 * 256.0, min(float(_IMAGE_MAX_PIXELS), float(target_pixels or 4_000_000)))
    ideal_w = math.sqrt(safe_px * safe_ratio)
    ideal_h = math.sqrt(safe_px / safe_ratio)
    w0 = max(256, align32(int(round(ideal_w))))
    h0 = max(256, align32(int(round(ideal_h))))
    cands: list[tuple[int, int]] = []
    for dw in (-64, -32, 0, 32, 64):
        for dh in (-64, -32, 0, 32, 64):
            cw = w0 + dw
            ch = h0 + dh
            if cw >= 256 and ch >= 256 and cw * ch <= _IMAGE_MAX_PIXELS:
                cands.append((cw, ch))
    if not cands:
        cw = max(256, min(6144, (int(ideal_w) // 32) * 32))
        ch = max(256, min(6144, ((int(_IMAGE_MAX_PIXELS) // cw) // 32) * 32))
        return (cw, ch)
    return min(
        set(cands),
        key=lambda wh: (
            abs((wh[0] / float(wh[1])) - safe_ratio) / safe_ratio
            + 0.35 * abs((wh[0] * wh[1]) - safe_px) / safe_px
        ),
    )


def _parse_aspect_ratio_value(aspect: str) -> float:
    raw = (aspect or "9:16").strip()
    if raw in _ASPECT_RATIO_MAP:
        return _ASPECT_RATIO_MAP[raw]
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)\s*", raw)
    if m and float(m.group(2)) > 0:
        return float(m.group(1)) / float(m.group(2))
    return 9.0 / 16.0


def _parse_mp_target_pixels(mp: str) -> float:
    raw = (mp or "4mp").strip().lower()
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:mp)?", raw)
    if m:
        val = float(m.group(1))
        if val > 0:
            return min(float(_IMAGE_MAX_PIXELS), val * 1_000_000.0)
    return 4_000_000.0


def _source_reference_dimensions(req: "ImageGenReq") -> tuple[int, int] | None:
    """Probes `canvas_path` first, then `ref_images`, then `ref_image` to find source `(w, h)`."""
    probe_fn = app_attr("probe_media_file", probe_media_file)
    candidates: list[str] = []
    canvas_p = (getattr(req, "canvas_path", "") or "").strip()
    if canvas_p:
        candidates.append(canvas_p)
    for item in (getattr(req, "ref_images", None) or []):
        s_item = str(item or "").strip()
        if s_item:
            candidates.append(s_item)
    ref_img = (getattr(req, "ref_image", "") or "").strip()
    if ref_img:
        candidates.append(ref_img)

    for raw in candidates:
        clean_p = _parse_ref_item_modifiers(raw)["path"]
        if not clean_p:
            continue
        info = probe_fn(Path(clean_p))
        w = int(info.get("width") or 0)
        h = int(info.get("height") or 0)
        if w > 0 and h > 0:
            return (w, h)
    return None


def resolve_image_render_size(req: "ImageGenReq") -> tuple[str, tuple[int, int] | None, bool]:
    """Resolves image render `WxH`, probed `source_dims`, and whether to LANCZOS-resize back to source."""
    raw_size = (getattr(req, "size", "") or "").strip()
    explicit_sz = _parse_custom_size(raw_size, min_side=256, max_side=6144)
    src_dims = _source_reference_dimensions(req)
    if explicit_sz:
        return explicit_sz, src_dims, False

    canvas_p = (getattr(req, "canvas_path", "") or "").strip()
    if canvas_p and src_dims is not None:
        sw, sh = src_dims
        gw, gh = _grid_size_for_source(sw, sh)
        return f"{gw}x{gh}", src_dims, (gw != sw or gh != sh)

    asp_raw = (getattr(req, "aspect", "9:16") or "9:16").strip()
    mp_raw = str(getattr(req, "megapixels", None) or getattr(req, "mp", "4mp") or "4mp").strip()
    asp_is_src = asp_raw.lower() in SOURCE_SIZE_ASPECTS
    mp_is_src = mp_raw.lower() in SOURCE_SIZE_MPS

    if asp_is_src and mp_is_src:
        if src_dims is None:
            return resolve_image_size("9:16", "4mp", ""), None, False
        sw, sh = src_dims
        gw, gh = _grid_size_for_source(sw, sh)
        return f"{gw}x{gh}", src_dims, (gw != sw or gh != sh)

    if asp_is_src:
        if src_dims is None:
            return resolve_image_size("9:16", mp_raw, ""), None, False
        sw, sh = src_dims
        gw, gh = _grid_size_for_aspect_and_pixels(sw / float(sh), _parse_mp_target_pixels(mp_raw))
        return f"{gw}x{gh}", src_dims, False

    if mp_is_src:
        if src_dims is None:
            return resolve_image_size(asp_raw, "4mp", ""), None, False
        sw, sh = src_dims
        gw, gh = _grid_size_for_aspect_and_pixels(_parse_aspect_ratio_value(asp_raw), float(sw * sh))
        return f"{gw}x{gh}", src_dims, False

    return resolve_image_size(asp_raw, mp_raw, raw_size), src_dims, False


def compile_video_plan(
    req: "VideoGenReq",
    cfg: dict[str, Any],
    doc: dict[str, Any],
    *,
    out_path_str: str = "outputs/videos/preview.mp4",
    prompt_arg: str = "@prompt.txt",
    neg_prompt_arg: str = "",
    shots_arg: str = "@storyboard.json",
    audio_resolved: str = "",
    is_preview: bool = False,
) -> dict[str, Any]:
    """Single source of truth for Video generation (L0 -> L6 priority compiler + preview + execution)."""
    ctx = _build_compiler_context(cfg, doc, req)
    models_dir = ctx.models_dir
    extra_roots = ctx.extra_roots
    gpu_cc = ctx.gpu_cc
    tela_ver = ctx.tela_ver
    vram_gb = ctx.vram_gb
    vram_free_gb = ctx.vram_free_gb
    commit_avail_gb = ctx.commit_avail_gb
    policy = ctx.policy
    text_quant = ctx.text_quant
    text_int4 = ctx.text_int4
    gpu_limit = ctx.gpu_limit
    tela_caps_vid, ram_flags_vid = _resolve_compiler_doctor_and_caps(cfg, doc, tela_ver)

    target_size = resolve_video_size(req.aspect, req.mp, req.size)
    tw, th = [int(x) for x in target_size.split("x")]
    frames = seconds_to_h3_frames(req.seconds)

    submode = (req.video_submode or "standard").strip().lower()
    if submode not in ("standard", "multiref", "fl2va", "inpaint", "shots", "dub", "extend"):
        submode = "standard"

    dub_p = (getattr(req, "dub_video", "") or "").strip()
    is_dub = (submode == "dub") or bool(dub_p)
    extend_p = (getattr(req, "extend_clip", "") or "").strip()
    is_extend = (submode == "extend") or bool(extend_p)

    if is_dub and dub_p and Path(dub_p).is_file():
        dub_meta = app_attr("probe_media_file", probe_media_file)(Path(dub_p))
        dw = int(dub_meta.get("width") or 0)
        dh = int(dub_meta.get("height") or 0)
        if dw > 0 and dh > 0:
            tw, th = dw, dh
            target_size = f"{dw}x{dh}"
        df = int(dub_meta.get("nb_frames") or 0)
        ddur = float(dub_meta.get("duration") or 0.0)
        dfps = float(dub_meta.get("fps") or 24.0)
        if df <= 0 and ddur > 0 and dfps > 0:
            df = int(round(ddur * dfps))
        if df > 0:
            frames = df
    elif is_extend and extend_p and Path(extend_p).is_file() and (req.aspect or "").strip().lower() == "auto":
        ext_meta = app_attr("probe_media_file", probe_media_file)(Path(extend_p))
        ew = int(ext_meta.get("width") or 0)
        eh = int(ext_meta.get("height") or 0)
        if ew > 0 and eh > 0:
            tw, th = align32(ew), align32(eh)
            target_size = f"{tw}x{th}"

    ver_at_least = app_attr("tela_version_at_least", tela_version_at_least)
    mv_win_supported = ver_at_least(tela_ver, (0, 5, 5))
    max_aud_refs = 16 if mv_win_supported else 1

    items = [x.strip() for x in req.ref_items if x.strip()]
    if submode == "multiref":
        img_refs = [x for x in items if not _is_video_path(x) and not _is_audio_path(x)][:9]
        vid_refs = [x for x in items if _is_video_path(x)][:16]
        aud_refs = [x for x in items if _is_audio_path(x)][:max_aud_refs]
    elif submode == "inpaint":
        img_refs = [x for x in items if not _is_video_path(x) and not _is_audio_path(x)][:6]
        if not img_refs and req.ref_image.strip():
            img_refs = [req.ref_image.strip()]
        vid_refs = [x for x in items if _is_video_path(x)][:1]
        aud_refs = [x for x in items if _is_audio_path(x)][:1]
    elif submode == "standard":
        img_refs = [req.ref_image.strip()] if req.ref_image.strip() else []
        vid_refs = []
        aud_refs = []
    elif submode == "shots":
        img_refs = [x for x in items if not _is_video_path(x) and not _is_audio_path(x)][:9]
        vid_refs = [x for x in items if _is_video_path(x)][:16]
        aud_refs = [x for x in items if _is_audio_path(x)][:max_aud_refs]
    else:
        img_refs = []
        vid_refs = []
        aud_refs = []

    scan_fn = app_attr("scan_models_directory", scan_models_directory)
    res_spec_fn = app_attr("resolve_model_cli_spec", resolve_model_cli_spec)
    scan_vid = scan_fn(
        Path(models_dir) if models_dir else None,
        gpu_cc=gpu_cc,
        extra_roots=extra_roots,
        tela_version=tela_ver,
    )
    refmod_entries = _parse_refmod_entries(req.refmods, scan_refmods=scan_vid.get("available_refmods"))

    follow_first = bool(getattr(req, "shots_follow_first", True))
    req_lora_in = req.lora
    req_sampler_in = req.sampler
    req_steps_in = int(req.steps or 0)
    req_knots_in = req.knots
    req_shift_in = req.shift
    req_cfg_in = float(req.cfg if req.cfg is not None else 1.0)
    raw_shots_list = req.shots if isinstance(req.shots, list) else []
    if submode == "shots" and follow_first and raw_shots_list and isinstance(raw_shots_list[0], dict):
        sh0 = raw_shots_list[0]
        if (not req_lora_in or req_lora_in == "auto") and str(sh0.get("lora") or "").strip():
            req_lora_in = str(sh0["lora"]).strip()
        if (not req_sampler_in or req_sampler_in == "auto") and str(sh0.get("sampler") or "").strip():
            req_sampler_in = str(sh0["sampler"]).strip()
        if req_steps_in <= 0 and sh0.get("steps") is not None and str(sh0.get("steps")).strip():
            try:
                req_steps_in = int(sh0["steps"])
            except (TypeError, ValueError):
                pass
        if not req_knots_in.strip() and str(sh0.get("knots") or "").strip():
            req_knots_in = str(sh0["knots"]).strip()
        if not req_shift_in.strip() and str(sh0.get("shift") or "").strip():
            req_shift_in = str(sh0["shift"]).strip()
        if abs(req_cfg_in - 1.0) < 1e-6 and sh0.get("cfg") is not None and str(sh0.get("cfg")).strip():
            try:
                req_cfg_in = float(sh0["cfg"])
            except (TypeError, ValueError):
                pass

    is_pure_t2v = submode in ("standard", "dub", "extend") and not img_refs and not items and not refmod_entries
    if submode == "inpaint":
        prefer_role = "ref2va"
    elif submode == "shots":
        shot_has_refs = bool(
            img_refs
            or vid_refs
            or aud_refs
            or refmod_entries
            or any(isinstance(sh, dict) and (sh.get("refmod") or sh.get("refmods") or sh.get("ref")) for sh in raw_shots_list)
        )
        prefer_role = "ref2va" if shot_has_refs else "fl2va"
    elif submode == "fl2va" or is_pure_t2v:
        prefer_role = "fl2va"
    else:
        prefer_role = "ref2va"

    resolved_dwd = app_attr("resolve_dwd_adapter", resolve_dwd_adapter)(
        models_dir,
        req.dwd_adapter,
        gpu_cc=gpu_cc,
        extra_roots=extra_roots,
        tela_version=tela_ver,
    )
    has_dwd = bool(resolved_dwd)
    has_cn_vid = (
        (getattr(req, "controlnet", "off") or "off").strip().lower() not in ("", "off", "none")
        or bool((getattr(req, "control_media", "") or "").strip())
    )
    prefer_prec = "int8" if (has_dwd or has_cn_vid) else ""

    effective_ckpt, effective_lora = app_attr("resolve_auto_checkpoint_and_lora", resolve_auto_checkpoint_and_lora)(
        models_dir,
        req.checkpoint,
        req_lora_in,
        prefer_role,
        gpu_cc=gpu_cc,
        prefer_precision=prefer_prec,
        allow_missing_for_preview=is_preview,
        extra_roots=extra_roots,
        tela_version=tela_ver,
        allow_same_family_role_map=(submode == "shots" and follow_first),
    )
    vid_extra_loras = _normalize_extra_loras(
        getattr(req, "extra_loras", None),
        legacy_lora2=req.lora2,
        legacy_lora2_strength=req.lora2_strength,
        default_mode=req.lora_mode,
        primary_lora=effective_lora,
    )
    for ex in vid_extra_loras:
        ex["cli_file"] = res_spec_fn(ex["file"], scan_vid.get("available_loras", []))

    conflicts, valid_knots = app_attr("_validate_l0_l2_l3_common", _validate_l0_l2_l3_common)(
        task_kind="video",
        submode=submode,
        effective_ckpt=effective_ckpt,
        effective_lora=effective_lora,
        lora2_file=req.lora2,
        extra_loras=vid_extra_loras,
        lora_mode=req.lora_mode,
        dwd_adapter=resolved_dwd,
        dit_quant=req.dit_quant,
        text_quant=text_quant,
        attn_quant=req.attn_quant,
        vae_dec_quant=req.vae_dec_quant,
        ref_cache=req.ref_cache,
        sampler=req_sampler_in,
        steps=req_steps_in,
        knots_raw=req_knots_in,
        shift=req_shift_in,
        cfg=req_cfg_in,
        step_cache=req.step_cache,
        gpu_cc=gpu_cc,
        tela_version=tela_ver,
        models_dir=models_dir,
        expert_override=bool(req.expert_override),
        tela_caps=ctx.raw_doc_caps,
        scan=scan_vid,
        has_keyframes=bool((req.first_frame or "").strip() or (req.last_frame or "").strip()),
    )

    if (req.aspect or "").strip().lower() == "custom" and (tw * th) / 1_000_000.0 > 2.2:
        _add_conflict(
            conflicts,
            cid="custom_size_high_mp",
            layer="L3",
            severity="warn",
            hard=False,
            message=f"自定义分辨率 {tw}×{th} ({(tw * th) / 1_000_000.0:.2f} MP) 超出视频官方 2.0MP 上限，显存需求与耗时将明显上升。",
            fix_label="切回 16:9",
            fix_patch={"aspect": "16:9"},
            expert_override=bool(req.expert_override),
        )

    if req.dwd_adapter and req.dwd_adapter.strip().lower() == "auto_pih3" and not resolved_dwd:
        _add_conflict(
            conflicts,
            cid="dwd_not_installed",
            layer="L2",
            severity="error",
            hard=True,
            message="本机未安装 pi-H3 1.5 4步 DWD 适配器，请先在「模型管家」下载，或切换其它流派。",
            fix_label="关闭 DWD 切回 LightX2V 8步",
            fix_patch={"recipe_id": "builtin_lightx2v8"},
        )

    # L1/L4: v0.5.1–v0.5.8 submode, multi-video, multi-audio (<Audio 1..16>), :w<spec>, inpaint & shots validation
    all_vid_refs = [x for x in items if _is_video_path(x)] if submode == "multiref" else vid_refs
    all_aud_refs = [x for x in items if _is_audio_path(x)] if submode == "multiref" else aud_refs
    if submode == "multiref":
        has_kf_mr = bool(req.first_frame.strip() or req.last_frame.strip())
        if not is_preview and not items and not refmod_entries and not has_kf_mr:
            _add_conflict(conflicts, cid="multiref_empty", layer="L1", severity="error", hard=True, message="多参模式下请至少添加 1 个参考素材或 RefMod 模块。")
        bad_aac = [x for x in items if Path(_split_ref_item_spec(x)[0]).suffix.lower() == ".aac"]
        if bad_aac:
            _add_conflict(conflicts, cid="bad_aac", layer="L1", severity="error", hard=True, message="Tela 不支持裸 .aac 音频，请转换为 .wav / .mp3 / .m4a / .flac / .ogg。")
        if len(all_vid_refs) > 16:
            _add_conflict(conflicts, cid="too_many_videos", layer="L1", severity="error", hard=True, message="多视频参考上限为 16 个（k_max_guides=16），请减少参考视频数量。")
        if len(all_aud_refs) > max_aud_refs:
            msg_aud = f"多参模式最多支持 {max_aud_refs} 个参考音频。" if max_aud_refs > 1 else "多参模式最多支持 1 个参考音频（升级 tela v0.5.5+ 可解锁 16 路）。"
            _add_conflict(conflicts, cid="too_many_audios", layer="L1", severity="error", hard=True, message=msg_aud)
        for it in items:
            _, _, wspec, wvalid = _split_ref_item_spec(it)
            if wspec:
                if not wvalid:
                    _add_conflict(conflicts, cid="invalid_ref_window_scope", layer="L3", severity="error", hard=True, message=f"窗口作用域 `:w` 格式无效：`{wspec}`（示例 `:w0`、`:w0-2`、`:w0,2`）。")
                    break
                if not mv_win_supported:
                    _add_conflict(conflicts, cid="ref_window_scope_requires_055", layer="L0", severity="error", hard=True, message=f"参考项作用域 `:{wspec}` 需 tela v0.5.5+（当前为 tela {tela_ver}）。")
                    break
    if len(all_vid_refs) > 1 and not ver_at_least(tela_ver, (0, 5, 0)):
        _add_conflict(
            conflicts,
            cid="multi_video_requires_050",
            layer="L0",
            severity="error",
            hard=True,
            message=f"多视频合拍 (<Video 1..{len(all_vid_refs)}>) 需 tela v0.5.0+（当前为 tela {tela_ver}）。",
        )

    if submode == "fl2va" and not is_preview and not req.first_frame.strip() and not req.last_frame.strip():
        _add_conflict(conflicts, cid="fl2va_empty", layer="L1", severity="error", hard=True, message="首尾帧模式下请至少上传一张『起始首帧图』或『结束尾帧图』。")

    canvas_p = (req.canvas_path or "").strip()

    mask_p = (req.mask_path or "").strip()
    denoise_val = float(req.denoise if req.denoise is not None else 0.85)
    if submode == "inpaint":
        if not ver_at_least(tela_ver, (0, 5, 0)):
            _add_conflict(conflicts, cid="inpaint_requires_050", layer="L0", severity="error", hard=True, message=f"局部重绘 (--canvas) 需 tela v0.5.0+（当前为 tela {tela_ver}）。")
        if not canvas_p and not is_preview:
            _add_conflict(conflicts, cid="inpaint_canvas_missing", layer="L1", severity="error", hard=True, message="局部重绘模式必须上传『原视频底板 (--canvas)』。")
        if req.facefix and not mask_p and not is_preview:
            _add_conflict(conflicts, cid="facefix_mask_missing", layer="L1", severity="error", hard=True, message="启用高清局部精修 (--facefix) 必须上传『黑白遮罩 (--mask)』。")
        if not (0.0 < denoise_val <= 1.0):
            _add_conflict(conflicts, cid="invalid_denoise", layer="L3", severity="error", hard=True, message="重绘强度 (`--denoise`) 必须在 (0, 1] 范围内。", fix_label="设为 0.85", fix_patch={"denoise": 0.85})
        if infer_ckpt_role(effective_ckpt) == "image":
            _add_conflict(conflicts, cid="inpaint_requires_ref2va", layer="L3", severity="error", hard=False, message="局部重绘需配合 Ref2VA / FL2VA 底座，不能使用 PDD 静帧底座。", fix_label="切回自动底座", fix_patch={"checkpoint": "auto", "lora": "auto"}, expert_override=bool(req.expert_override))

    norm_shots: list[dict[str, Any]] = []
    if submode == "shots":
        if not ver_at_least(tela_ver, (0, 5, 0)):
            _add_conflict(conflicts, cid="shots_requires_050", layer="L0", severity="error", hard=True, message=f"故事板连拍 (`--shots`) 需 tela v0.5.0+（当前为 tela {tela_ver}）。")
        norm_shots, shot_errs = _normalize_shots_payload(
            req.shots,
            shots_follow_first=follow_first,
            scan_refmods=scan_vid.get("available_refmods"),
            global_refmod_specs=[rm["spec"] for rm in refmod_entries],
        )
        if shot_errs and (not is_preview or any("prompt" not in e for e in shot_errs)):
            _add_conflict(conflicts, cid="invalid_shots", layer="L1", severity="error", hard=True, message="故事板参数错误：" + "；".join(shot_errs[:2]))
        elif not norm_shots and not is_preview:
            _add_conflict(conflicts, cid="shots_empty", layer="L1", severity="error", hard=True, message="故事板模式请至少添加 1 个分镜条目。")
        if not ver_at_least(tela_ver, (0, 5, 13)):
            for s_idx, sh in enumerate(norm_shots, 1):
                if not sh.get("ref"):
                    continue
                has_ff_conflict = bool(
                    sh.get("first_frame")
                    or sh.get("last_frame")
                    or (s_idx == 1 and req.first_frame.strip())
                    or (s_idx == len(norm_shots) and req.last_frame.strip())
                    or (s_idx > 1 and sh.get("chain") is not False)
                )
                if has_ff_conflict:
                    _add_conflict(
                        conflicts,
                        cid="shot_ref_frame_mutex",
                        layer="L3",
                        severity="error",
                        hard=True,
                        message=f"第 {s_idx} 镜同时使用了 ref 与首尾帧或承接上一镜（tela v0.5.13+ 可混用），请取消首尾帧并设 chain 为 false 或升级引擎。",
                    )
                    break

    if refmod_entries and not ver_at_least(tela_ver, (0, 5, 0)):
        _add_conflict(conflicts, cid="refmod_requires_050", layer="L0", severity="error", hard=True, message=f"`--refmod` 潜空间模块需 tela v0.5.0+（当前为 tela {tela_ver}）。")

    if is_dub:
        if not tela_caps_vid.get("dub", False):
            _add_conflict(
                conflicts,
                cid="dub_requires_tela_0521",
                layer="L1",
                severity="error",
                hard=True,
                message=f"无损音频配音 (`--dub`) 需 tela v0.5.21+（当前为 tela {tela_ver or '未知'}）。",
                fix_label="关闭配音" if submode != "dub" else "",
                fix_patch={"dub_video": ""} if submode != "dub" else None,
            )
        if not dub_p and not is_preview:
            _add_conflict(
                conflicts,
                cid="dub_missing_video",
                layer="L1",
                severity="error",
                hard=True,
                message="无损配音模式必须上传『待配音原视频 (--dub)』。",
            )
        if (req.audio_mode or "").strip().lower() in ("none", "forced"):
            _add_conflict(
                conflicts,
                cid="dub_invalid_audio_mode",
                layer="L3",
                severity="error",
                hard=True,
                message="--dub 无损配音需要生成新音轨，不能与静音 (none) 或全段保留原声 (forced) 同时使用。",
                fix_label="切为 AI 生成音轨",
                fix_patch={"audio_mode": "generate"},
            )
        dub_lu_active = (getattr(req, "latent_upscaler", "off") or "off").strip().lower() not in ("", "off", "none")
        dub_up_active = (getattr(req, "upscaler", "off") or "off").strip().lower() not in ("", "off", "none")
        dub_cn_active = (
            (getattr(req, "controlnet", "off") or "off").strip().lower() not in ("", "off", "none")
            or bool((getattr(req, "control_media", "") or "").strip())
        )
        dub_dwd_active = bool(resolved_dwd)
        if dub_lu_active or dub_up_active or dub_cn_active or dub_dwd_active or submode in ("inpaint", "shots"):
            dub_fix: dict[str, Any] = {}
            if dub_lu_active:
                dub_fix["latent_upscaler"] = "off"
            if dub_up_active:
                dub_fix["upscaler"] = "off"
            if dub_cn_active:
                dub_fix["controlnet"] = "off"
                if (getattr(req, "control_media", "") or "").strip():
                    dub_fix["control_media"] = ""
            if dub_dwd_active:
                dub_fix["dwd_adapter"] = ""
            if submode in ("inpaint", "shots"):
                dub_fix["video_submode"] = "dub"
            _add_conflict(
                conflicts,
                cid="dub_video_mod_mutex",
                layer="L3",
                severity="error",
                hard=True,
                message="--dub 无损配音直接无损复用原视频画面，与重绘、超分、ControlNet 及 DWD 等视频改写模块互斥。",
                fix_label="关闭视频改写模块",
                fix_patch=dub_fix,
            )

    if is_extend:
        if not tela_caps_vid.get("extend", False):
            _add_conflict(
                conflicts,
                cid="extend_requires_tela_0521",
                layer="L1",
                severity="error",
                hard=True,
                message=f"视频无缝续写 (`--extend`) 需 tela v0.5.21+（当前为 tela {tela_ver or '未知'}）。",
                fix_label="关闭续写" if submode != "extend" else "",
                fix_patch={"extend_clip": ""} if submode != "extend" else None,
            )
        if not extend_p and not is_preview:
            _add_conflict(
                conflicts,
                cid="extend_missing_clip",
                layer="L1",
                severity="error",
                hard=True,
                message="视频无缝续写模式必须上传『前续视频片段 (--extend)』。",
            )
        if is_dub:
            _add_conflict(
                conflicts,
                cid="extend_dub_mutex",
                layer="L3",
                severity="error",
                hard=True,
                message="`--extend` 视频无缝续写与 `--dub` 无损配音互斥，不能同时使用。",
                fix_label="清空续写片段" if submode == "dub" else "清空配音视频",
                fix_patch={"extend_clip": ""} if submode == "dub" else {"dub_video": ""},
            )
        has_canvas_ext = (submode == "inpaint") or bool(canvas_p)
        has_lu_ext = (getattr(req, "latent_upscaler", "off") or "off").strip().lower() not in ("", "off", "none")
        if not bool(getattr(req, "extend_soft", False)) and (has_canvas_ext or has_lu_ext):
            _add_conflict(
                conflicts,
                cid="extend_hard_mask_mutex",
                layer="L3",
                severity="error",
                hard=True,
                message="默认硬掩码续写 (`--extend` 未开启 `:soft`) 与 `--canvas` 局部重绘及 `--latent-upscaler` 潜空间二采互斥；请开启 `:soft` 软引导，或关闭重绘/潜空间二采。",
                fix_label="开启软引导 (:soft)",
                fix_patch={"extend_soft": True},
            )

    if gpu_limit >= 10 and not ver_at_least(tela_ver, (0, 4, 25)):
        _add_conflict(conflicts, cid="gpu_limit_requires_0425", layer="L0", severity="warn", hard=False, message=f"GPU 功耗限流 (`--gpu-limit`) 需 tela v0.4.25+，当前引擎 {tela_ver} 将不识别该参数。")

    spark_off = (req.spark_mode or "auto").strip().lower() == "off" or (
        (req.spark_mode or "auto").strip().lower() == "auto" and policy == "quality"
    )
    eff_cfg = req_cfg_in
    raw_wf = int(req.window_frames or 141)
    raw_wo = int(req.window_overlap or 39)
    eff_win_mode = "off" if ((len(all_vid_refs) > 1 and not mv_win_supported) or submode in ("inpaint", "shots") or is_dub) and req.window_mode == "auto" else req.window_mode
    prompt_beats = 1 if (submode in ("inpaint", "shots") or is_dub or (len(all_vid_refs) > 1 and not mv_win_supported)) else count_prompt_window_beats(req.prompt)
    resolved_vid_te_name = (
        req.text_encoder
        if req.text_encoder and req.text_encoder.strip() not in ("", "auto")
        else str(((scan_vid.get("available_text_encoders") or [{}])[0]).get("filename") or "")
    )
    refiner_host_vid = (getattr(req, "refiner_residency", "auto") or "auto").strip().lower() == "host" and bool(
        tela_caps_vid.get("refiner_residency", False)
    )
    vplan = app_attr("evaluate_vram_and_window", evaluate_vram_and_window)(
        vram_total_gb=vram_gb,
        vram_free_gb=vram_free_gb,
        commit_avail_gb=commit_avail_gb,
        ckpt_precision=infer_ckpt_precision(effective_ckpt),
        dit_quant=req.dit_quant,
        width=tw,
        height=th,
        frames=frames,
        is_image=False,
        is_swap=False,
        has_video_ref=bool(vid_refs),
        ref_img_count=len(img_refs),
        cfg=eff_cfg,
        spark_off=spark_off,
        spark_warmup=req.spark_warmup,
        has_dwd=has_dwd,
        window_mode=eff_win_mode,
        window_frames=raw_wf,
        window_overlap=raw_wo,
        vram_policy=policy,
        text_int4=text_int4,
        text_quant=text_quant,
        text_encoder=resolved_vid_te_name,
        prompt_beats=prompt_beats,
        vram_budget_mode=str(cfg.get("vram_budget_mode") or "recommended"),
        vram_budget_custom_gb=float(cfg.get("vram_budget_custom_gb") or 0.0),
        tela_version=tela_ver,
        refiner_host=refiner_host_vid,
    )

    use_window = bool(vplan["use_window"]) and not is_dub
    if is_dub:
        vplan["use_window"] = False
    wf = int(vplan["window_frames"])
    wo = int(vplan["window_overlap"])
    actual_windows = 1 if is_dub else int(vplan.get("actual_windows") or 1)

    if use_window and len(all_vid_refs) > 1 and not mv_win_supported:
        _add_conflict(
            conflicts,
            cid="multi_video_window_mutex",
            layer="L4",
            severity="error",
            hard=True,
            message="多视频参考 (>1) 在 tela <0.5.5 底层禁止启用分窗滑窗 (`--window-frames`)；升级至 v0.5.5+ 后自动放行。",
            fix_label="关闭分窗 (单次直出)",
            fix_patch={"window_mode": "off"},
        )
    if use_window and submode == "shots":
        use_window = False
        vplan["use_window"] = False
        actual_windows = 1

    valid_w_blend, w_blend_err = _parse_window_blend(req.window_blend)
    eff_sampler = _resolve_effective_sampler(req_sampler_in, effective_lora, resolved_dwd, effective_ckpt, bool(valid_knots))
    if use_window and w_blend_err:
        _add_conflict(
            conflicts,
            cid="invalid_window_blend",
            layer="L4",
            severity="error",
            hard=True,
            message=w_blend_err,
            fix_label="切回自动融合",
            fix_patch={"window_blend": "auto"},
        )
    elif use_window and eff_sampler in MULTISTEP_SAMPLERS and (
        valid_w_blend == "average"
        or valid_w_blend.startswith("warmup")
        or (valid_w_blend == "auto" and bool(vid_refs))
    ):
        _add_conflict(
            conflicts,
            cid="multistep_window_blend_pin_only",
            layer="L4",
            severity="error",
            hard=True,
            message=f"多步求解采样器 `{eff_sampler}` 在分窗渲染下仅支持 `--window-blend pin`（平均/warmup 会破坏跨窗积分历史）。",
            fix_label="接缝策略切为 pin",
            fix_patch={"window_blend": "pin"},
        )
    elif use_window and valid_w_blend.startswith("warmup") and not ver_at_least(tela_ver, (0, 4, 23)):
        _add_conflict(
            conflicts,
            cid="warmup_blend_requires_0423",
            layer="L0",
            severity="warn",
            hard=False,
            message=f"`--window-blend {valid_w_blend}` 需 tela v0.4.23+，当前 {tela_ver} 建议升级引擎或改用 `pin` / `auto`。",
            fix_label="改用 pin 锁定接缝",
            fix_patch={"window_blend": "pin"},
        )

    if req.window_mode == "manual" and (raw_wf != wf or raw_wo != wo):
        _add_conflict(
            conflicts,
            cid="window_phase_snapped",
            layer="L4",
            severity="warn",
            hard=False,
            message=f"手动滑窗参数已自动对齐 MiniMax-H3 17k+5 相位网格：{raw_wf}/{raw_wo} → {wf}/{wo} 帧（防引擎 phase 报错）。",
            fix_label=f"对齐为 {wf}/{wo}",
            fix_patch={"window_frames": wf, "window_overlap": wo},
        )

    if use_window and (eff_cfg > 1.0 or has_dwd):
        if req.window_mode == "manual":
            if has_dwd:
                _add_conflict(
                    conflicts,
                    cid="window_dwd_mutex",
                    layer="L4",
                    severity="error",
                    hard=True,
                    message="长视频分窗 (MultiDiffusion) 与 pi-H3 DWD 适配器引擎级互斥。",
                    fix_label="关闭分窗 (单次直出)",
                    fix_patch={"window_mode": "off"},
                )
            if eff_cfg > 1.0:
                _add_conflict(
                    conflicts,
                    cid="window_cfg_mutex",
                    layer="L4",
                    severity="error",
                    hard=True,
                    message="长视频分窗 (MultiDiffusion) 不支持 CFG > 1.0，必须将 CFG 设为 1.0 或关闭分窗。",
                    fix_label="CFG 归 1.0",
                    fix_patch={"cfg": 1.0},
                )
        else:
            if eff_cfg > 1.0:
                eff_cfg = 1.0
                _add_conflict(
                    conflicts,
                    cid="auto_window_cfg_downgrade",
                    layer="L4",
                    severity="warn",
                    hard=False,
                    message="按 || 分窗渲染不支持 CFG > 1.0，执行时已自动降回 CFG=1.0。",
                    fix_label="同步 CFG=1.0",
                    fix_patch={"cfg": 1.0},
                )
            if has_dwd:
                use_window = False
                vplan["use_window"] = False
                actual_windows = 1

    # Prompt-beat vs Window consistency foolproofing
    if req.window_mode == "auto" and prompt_beats >= 2 and has_dwd:
        _add_conflict(
            conflicts,
            cid="dwd_ignores_prompt_beats",
            layer="L4",
            severity="warn",
            hard=False,
            message=f"提示词包含 {prompt_beats} 段 || 分窗符，但 pi-H3 DWD 模式不支持分窗，将整段一次直出；如需按段分窗请切换 LightX2V / Pika / CZX 流派。",
            fix_label="切回 LightX2V 8步",
            fix_patch={"recipe_id": "builtin_lightx2v8"},
        )
    elif req.window_mode == "off" and prompt_beats >= 2:
        _add_conflict(
            conflicts,
            cid="single_pass_with_prompt_beats",
            layer="L4",
            severity="warn",
            hard=False,
            message=f"提示词包含 {prompt_beats} 段 || 分窗符，但当前选择了「强制单次直出」，不会按 || 分窗；如需分段接力请切回「智能模式」。",
            fix_label="切回智能模式",
            fix_patch={"window_mode": "auto"},
        )
    elif use_window and actual_windows >= 2 and prompt_beats <= 1:
        _add_conflict(
            conflicts,
            cid="window_without_prompt_beats",
            layer="L4",
            severity="warn",
            hard=False,
            message=f"当前手动滑窗会把视频拆成 {actual_windows} 个窗口，但提示词未用 || 分段——所有窗口都会演同一段剧情导致画面重复！建议切回「智能模式（单次整段直出）」，或在提示词中用 || 写出 {actual_windows} 段剧情。",
            fix_label="切回智能整段直出",
            fix_patch={"window_mode": "auto"},
        )
    if use_window and prompt_beats >= 2 and actual_windows != prompt_beats:
        ideal_wf, ideal_wo = compute_window_for_beats(frames, prompt_beats, wo)
        ideal_cnt = count_h3_windows(frames, ideal_wf, ideal_wo)
        if ideal_cnt == prompt_beats:
            _add_conflict(
                conflicts,
                cid="window_beat_count_mismatch",
                layer="L4",
                severity="warn",
                hard=False,
                message=f"提示词共有 {prompt_beats} 段 || 剧情，但当前滑窗 ({wf}/{wo}f) 会拆成 {actual_windows} 个窗口，段数不匹配。",
                fix_label=f"对齐为 {prompt_beats} 窗 ({ideal_wf}/{ideal_wo}f)",
                fix_patch={"window_frames": ideal_wf, "window_overlap": ideal_wo},
            )
        else:
            _add_conflict(
                conflicts,
                cid="window_beat_count_mismatch",
                layer="L4",
                severity="warn",
                hard=False,
                message=f"当前时长 {frames}f（{frames/24.0:.1f}s）最多拆出 {actual_windows} 个窗口（单窗下限 73f），但提示词写了 {prompt_beats} 段 ||，请拉长视频时长或合并部分 || 分段。",
            )
    elif not use_window and frames / 24.0 > MAX_SAFE_SINGLE_PASS_SECONDS:
        pass  # Evaluated uniformly via _analyze_video_window_safety guards below

    lint_fn = app_attr("_lint_prompt_density", _lint_prompt_density)
    if submode != "shots" and (req.prompt or "").strip():
        for dwarn in lint_fn(req.prompt, cfg=eff_cfg, is_viggle_edit=False):
            _add_conflict(
                conflicts,
                cid="prompt_density_warn",
                layer="L3",
                severity="warn",
                hard=False,
                message=dwarn,
                expert_override=bool(req.expert_override),
            )

    wsafe = _analyze_video_window_safety(req, cfg, vplan, frames, tw, th, use_window, vram_gb)
    dur_s = wsafe["dur"]
    rec_beats = recommend_long_video_beats(dur_s)
    vplan["est_tela_single_pass_gb"] = wsafe["est_tela_sp_gb"]
    vplan["effective_cli_budget_gb"] = wsafe["eff_cli_budget_gb"]
    vplan["single_pass_locked"] = bool(wsafe["single_pass_lock_wf"] > 0)
    vplan["single_pass_lock_wf"] = wsafe["single_pass_lock_wf"]
    vplan["recommended_beats"] = rec_beats

    if not wsafe["is_shots"] and not wsafe["is_inpaint"] and not is_dub:
        if dur_s > MAX_SAFE_SINGLE_PASS_SECONDS:
            if wsafe["has_multi_video"] and not mv_win_supported:
                _add_conflict(
                    conflicts,
                    cid="multi_video_long_duration_risk",
                    layer="L4",
                    severity="warn",
                    hard=False,
                    message=f"当前为多视频参考且时长达 {dur_s:.1f}s，tela <0.5.5 禁止多视频滑窗，超过 22 秒极易爆显存或重演，建议降至 20 秒以内或改用故事板。",
                    fix_label="降回 20s 安全时长",
                    fix_patch={"seconds": 20},
                )
            elif wsafe["prompt_beats"] <= 1 and not wsafe["has_explicit_wf_flag"]:
                _add_conflict(
                    conflicts,
                    cid="long_video_requires_prompt_beats",
                    layer="L4",
                    severity="error",
                    hard=True,
                    message=f"当前时长 {dur_s:.1f}s 已超 22 秒单段上限且未用 || 分段，直接生成会触发重复动作或爆显存！请至少拆为 {rec_beats} 段 || 或切换故事板。",
                    fix_label="AI 按时长自动拆 || 分段",
                    fix_patch={"ai_split_beats": rec_beats},
                )
                vplan["level"] = "err"
                vplan["summary"] = f"长视频（{dur_s:.1f}s）需先用 || 拆分为多段剧情，避免触发引擎重复执行单句提示词。"
            elif use_window and wf > HARD_SINGLE_WINDOW_FRAMES:
                _add_conflict(
                    conflicts,
                    cid="window_per_beat_too_long",
                    layer="L4",
                    severity="error",
                    hard=True,
                    message=f"当前 {dur_s:.1f}s 仅拆了 {wsafe['prompt_beats']} 段 ||，单窗长达 {wf/24.0:.1f}s（超过 22 秒上限），仍会重演或爆显存。请扩写为至少 {rec_beats} 段 ||。",
                    fix_label="AI 按时长自动拆 || 分段",
                    fix_patch={"ai_split_beats": rec_beats},
                )
                vplan["level"] = "err"
                vplan["summary"] = f"当前 || 分段过少导致单窗达 {wf/24.0:.1f}s，请增加分段避免重演或爆显存。"
            elif use_window and wf > 362:
                _add_conflict(
                    conflicts,
                    cid="window_per_beat_advisory",
                    layer="L4",
                    severity="warn",
                    hard=False,
                    message=f"当前单窗时长约 {wf/24.0:.1f}s（最佳为 6~10 秒），建议扩写到 {rec_beats} 段 || 以获得更连贯的动作演变与更低显存占用。",
                    fix_label="AI 按时长自动拆 || 分段",
                    fix_patch={"ai_split_beats": rec_beats},
                )
        elif not use_window and not wsafe["can_lock_single_pass"] and wsafe["tela_would_auto_window"] and not vplan.get("stream_floor_tight"):
            auto_beats = max(2, count_h3_windows(frames, 141, 39))
            _add_conflict(
                conflicts,
                cid="tela_auto_window_risk",
                layer="L5",
                severity="warn",
                hard=False,
                message=(
                    f"当前 {dur_s:.1f}s（含 {wsafe['img_cnt']} 张参考图）引擎负载约 {wsafe['est_tela_sp_gb']}G，"
                    f"已高于 {wsafe['eff_cli_budget_gb']:g}G 预算，直接单句运行会触发内部切窗导致剧情重复！请先降分辨率或改用 || 分段。"
                ),
                fix_label="AI 按时长自动拆 || 分段",
                fix_patch={"ai_split_beats": auto_beats},
            )
            if vplan.get("level") == "ok":
                vplan["level"] = "warn"
                vplan["summary"] = f"单次负载（~{wsafe['est_tela_sp_gb']}G）超出 {wsafe['eff_cli_budget_gb']:g}G 预算，可能触发自动分窗导致剧情重复，建议降分辨率或拆 ||。"

    # Spark warmup / dense high-load warning
    mp_sec = (tw * th / 1_000_000.0) * (frames / 24.0)
    if mp_sec >= 6.0 and (spark_off or (req.spark_warmup is not None and req.spark_warmup >= 0.1)):
        _add_conflict(
            conflicts,
            cid="high_load_dense_attn",
            layer="L4",
            severity="warn",
            hard=False,
            message=f"高像素长视频 ({tw}×{th} · {frames}帧) 下关闭 Spark 或开启 spark-warmup={req.spark_warmup} 会让前几步走 O(N²) 稠密注意力，显著推高显存与耗时。",
            fix_label="清空 warmup 走全稀疏加速",
            fix_patch={"spark_mode": "on", "spark_warmup": None},
        )

    # L5: Small-GPU resident=0 activation floor guard (warns before Tela is forced into internal windowing or OOM!)
    if vplan.get("stream_floor_tight"):
        cur_mp = (tw * th) / 1_000_000.0
        target_mp = "0.4" if vram_gb <= 7.0 else "0.5"
        fix_kw = (
            {"fix_label": f"降到 {target_mp} MP 安全档", "fix_patch": {"mp": target_mp}}
            if cur_mp > float(target_mp) + 0.08
            else {}
        )
        _add_conflict(
            conflicts,
            cid="small_vram_single_pass_tight",
            layer="L5",
            severity="warn",
            hard=False,
            message=(
                f"当前 {vram_gb:.0f}G 显存按块流式预算为 {vplan['vram_budget']}，即使 50 层全部流式卸载，"
                f"{cur_mp:.2f}MP × {frames/24.0:.1f}s 的单次激活显存仍约需 ~{vplan['est_stream_floor_gb']}G"
                "（超出预算，可能触发引擎内部强切窗导致剧情重复或爆显存）。建议降低像素档位、换用 INT4 底座，或在提示词用 || 写多段。"
            ),
            **fix_kw,
        )

    # Audio arg resolution (multi-video forced needs standalone audio; inpaint keeps canvas audio when available)
    audio_arg = audio_resolved.strip() if audio_resolved.strip() else (req.audio_mode or "generate")
    if not audio_resolved.strip():
        if audio_arg == "custom_file":
            audio_arg = req.audio_file.strip() if req.audio_file.strip() else "generate"
        elif audio_arg == "forced":
            if submode == "inpaint" and canvas_p:
                audio_arg = canvas_p
            elif len(aud_refs) >= 2:
                audio_arg = "generate"
                _add_conflict(
                    conflicts,
                    cid="multi_audio_forced_conflict",
                    layer="L1",
                    severity="warn",
                    hard=False,
                    message=f"检测到 {len(aud_refs)} 路独立人声参考 (<Audio 1..{len(aud_refs)}>)，引擎禁止与 `--audio forced` 混用，已自动切换为 AI 混合立体声 (`generate`)。",
                    fix_label="切为 AI 生成立体声",
                    fix_patch={"audio_mode": "generate"},
                )
            elif len(vid_refs) > 1 and not (aud_refs or req.audio_file.strip()):
                audio_arg = "generate"
                _add_conflict(
                    conflicts,
                    cid="multi_video_forced_audio_fallback",
                    layer="L1",
                    severity="warn",
                    hard=False,
                    message="多视频参考时 `--audio forced` 必须配合独立音轨，已自动切换为 AI 同步音频 (`generate`)。",
                )
            elif not vid_refs and not aud_refs:
                audio_arg = "generate"
        elif submode == "inpaint" and audio_arg == "auto":
            audio_arg = canvas_p or "generate"
        elif len(aud_refs) >= 2 and audio_arg not in ("generate", "none"):
            audio_arg = "generate"

    # Build real command (resolve nested ComfyUI subfolders directly without creating hardlinks)
    cli_ckpt = res_spec_fn(effective_ckpt, scan_vid.get("available_dit", []))
    cli_lora = res_spec_fn(effective_lora, scan_vid.get("available_loras", []))
    cli_lora2 = res_spec_fn(req.lora2, scan_vid.get("available_loras", [])) if req.lora2.strip() else ""
    cli_dwd = res_spec_fn(resolved_dwd, scan_vid.get("available_dwd_adapters", [])) if resolved_dwd else ""
    cli_te = (
        res_spec_fn(req.text_encoder, scan_vid.get("available_text_encoders", []))
        if req.text_encoder and req.text_encoder.strip() not in ("", "auto")
        else _resolve_auto_text_encoder_cli(scan_vid, models_dir, text_quant, text_int4)
    )
    cli_vvae = _resolve_effective_video_vae_cli(scan_vid, models_dir)
    cli_vvae_dec = _resolve_effective_video_vae_decode_cli(scan_vid, models_dir, req.vae_dec_quant)
    cli_avae = _resolve_nested_catalog_vae(scan_vid, "audio_vae_fp32", models_dir)

    srr_vid = (getattr(req, "spark_reblock_reuse", "on") or "on").strip().lower()
    if srr_vid == "off" and not tela_caps_vid.get("spark_reblock_reuse"):
        _add_conflict(
            conflicts,
            cid="spark_reblock_reuse_requires_0520",
            layer="L0",
            severity="warn",
            hard=False,
            message=f"`--spark-reblock-reuse off` 需 tela v0.5.20+（当前为 tela {tela_ver or '未知'}），本次将忽略该开关。",
            fix_label="切回自动复用 (on)",
            fix_patch={"spark_reblock_reuse": "on"},
        )

    is_unlimited_vid = (
        str(cfg.get("vram_budget_mode") or "").strip().lower() == "unlimited"
        or str(vplan.get("vram_budget_mode") or "").strip().lower() == "unlimited"
    )
    flags = app_attr("select_quant_and_lora_flags", select_quant_and_lora_flags)(
        effective_ckpt,
        effective_lora,
        vram_gb,
        policy,
        gpu_cc=gpu_cc,
        text_int4=text_int4,
        text_quant=text_quant,
        gpu_limit=gpu_limit,
        dit_quant=req.dit_quant,
        attn_quant=req.attn_quant,
        vae_enc_quant=req.vae_enc_quant,
        vae_dec_quant=req.vae_dec_quant,
        cuda_graph=req.cuda_graph,
        ref_vlm_drop=req.ref_vlm_drop,
        ref_cache=req.ref_cache,
        lora_strength=req.lora_strength,
        lora_mode=req.lora_mode,
        lora2_file=req.lora2,
        lora2_strength=req.lora2_strength,
        extra_loras=vid_extra_loras,
        dwd_adapter="" if is_dub else resolved_dwd,
        steps=req_steps_in,
        sampler=req_sampler_in,
        cfg=eff_cfg,
        shift=req_shift_in,
        knots=valid_knots,
        spark_mode=req.spark_mode,
        spark_tau=req.spark_tau,
        spark_warmup=req.spark_warmup,
        spark_min_rows=req.spark_min_rows,
        spark_topk=req.spark_topk,
        step_cache=req.step_cache,
        step_cache_thresh=req.step_cache_thresh,
        text_encoder=req.text_encoder,
        is_video=True,
        explicit_vram_budget="" if is_unlimited_vid else vplan["vram_budget"],
        cli_lora_file=cli_lora,
        cli_lora2_file=cli_lora2,
        cli_dwd_adapter="" if is_dub else cli_dwd,
        cli_text_encoder=cli_te,
        cli_video_vae=cli_vvae,
        cli_video_vae_decode=cli_vvae_dec,
        cli_audio_vae=cli_avae,
        skip_auto_vram_cap=True if is_unlimited_vid else not bool(vplan["vram_budget"]),
        ram_budget_flags=ram_flags_vid,
        spark_reblock_reuse=srr_vid,
        tela_caps=tela_caps_vid,
    )

    vid_models_args = ctx.models_args

    # P0-2: tela inpaint auto-derives full_frames = ((count-5)/17)*17+5 from the canvas
    # and hard-crashes when an explicit `--frames` exceeds it (e.g. 24fps 5.0s -> 124f
    # vs a 120-frame canvas). Omit `--frames` by default and only keep it when the user
    # explicitly requested a duration strictly shorter than the auto-aligned length.
    emit_frames_flag = (submode != "inpaint") and not is_dub
    eff_frames = frames
    if submode == "inpaint" and not is_dub:
        canvas_frame_count = 0
        if canvas_p and Path(canvas_p).is_file():
            canvas_meta = app_attr("probe_media_file", probe_media_file)(Path(canvas_p))
            canvas_frame_count = int(canvas_meta.get("nb_frames") or 0)
            if canvas_frame_count <= 0:
                canvas_dur = float(canvas_meta.get("duration") or 0.0)
                canvas_fps = float(canvas_meta.get("fps") or 0.0)
                if canvas_dur > 0 and canvas_fps > 0:
                    canvas_frame_count = int(round(canvas_dur * canvas_fps))
        if canvas_frame_count >= 5:
            auto_canvas_frames = ((canvas_frame_count - 5) // 17) * 17 + 5
            if frames < auto_canvas_frames:
                emit_frames_flag = True  # user explicitly chose a shorter duration
            else:
                emit_frames_flag = False
                eff_frames = auto_canvas_frames
                if frames > canvas_frame_count:
                    _add_conflict(
                        conflicts,
                        cid="inpaint_frames_auto_aligned",
                        layer="L3",
                        severity="info",
                        hard=False,
                        message=(
                            f"重绘底板约 {canvas_frame_count} 帧（{canvas_frame_count / 24.0:.1f}s），"
                            f"已交由 tela 引擎自动对齐为 {auto_canvas_frames} 帧，避免 `inpaint: canvas has {canvas_frame_count} frames, {frames} needed` 崩溃。"
                        ),
                    )
        else:
            # Canvas missing or unprobeable -> let tela auto-adapt to the real length.
            emit_frames_flag = False

    explicit_custom_size_dub = (req.aspect or "").strip().lower() == "custom" and bool((req.size or "").strip())
    emit_size_flag = (not is_dub) or explicit_custom_size_dub

    tela_exe = app_attr("TELA_EXE", TELA_EXE)
    dev_flags_fn = app_attr("_device_cli_flags", _device_cli_flags)
    cmd = [
        str(tela_exe),
        "render",
        *dev_flags_fn(doc, cfg),
        *vid_models_args,
        "--checkpoint",
        cli_ckpt,
        *flags,
        *(["--size", target_size] if emit_size_flag else []),
        *(["--frames", str(eff_frames)] if emit_frames_flag else []),
        "--audio",
        audio_arg,
        "--crf",
        str(max(0, min(51, int(req.crf if req.crf is not None else 16)))),
        "--pix-fmt",
        req.pix_fmt if req.pix_fmt in ("yuv420p", "yuv444p") else "yuv420p",
        "--seed",
        str(req.seed),
    ]

    if eff_cfg > 1.0 and neg_prompt_arg:
        cmd += ["--prompt-neg", neg_prompt_arg]

    _lu_raw_vid = (getattr(req, "latent_upscaler", "off") or "off").strip().lower()
    _lu_mode_vid = (getattr(req, "latent_upscaler_mode", "split") or "split").strip().lower()
    _lu_refvsr_vid = bool(
        "taomate" in _lu_raw_vid
        or "refvsr" in _lu_raw_vid
        or Path(_lu_raw_vid).name == "upsampler.safetensors"
    )
    _lu_is_split_vid = bool(
        _lu_raw_vid
        and _lu_raw_vid not in ("off", "none")
        and _lu_mode_vid == "split"
        and not _lu_refvsr_vid
    )
    if use_window and not is_dub:
        w_rope = req.window_rope if req.window_rope in ("local", "global") else "local"
        cmd += ["--window-frames", str(wf), "--window-overlap", str(wo), "--window-rope", w_rope, "--window-blend", valid_w_blend]
    elif not is_dub and wsafe.get("single_pass_lock_wf", 0) > 0 and not _lu_is_split_vid:
        cmd += ["--window-frames", str(wsafe["single_pass_lock_wf"])]

    for rm in refmod_entries:
        cmd += ["--refmod", rm["spec"]]

    extend_spec = ""
    if is_extend and not is_dub:
        extend_spec = app_attr("_build_extend_cli_spec", _build_extend_cli_spec)(
            extend_p or "<extend_clip>",
            extend_frames=int(getattr(req, "extend_frames", 0) or 0),
            extend_at=getattr(req, "extend_at", None),
            extend_no_audio=bool(getattr(req, "extend_no_audio", False)),
            extend_soft=bool(getattr(req, "extend_soft", False)),
        )

    val_refs_fn = app_attr("_validate_and_format_ref_list", _validate_and_format_ref_list)
    if is_dub:
        cmd += ["--dub", dub_p or "<dub_video>"]
    elif submode == "fl2va":
        if req.first_frame.strip():
            cmd += ["--first-frame", req.first_frame.strip()]
        if req.last_frame.strip():
            cmd += ["--last-frame", req.last_frame.strip()]
    elif submode == "inpaint":
        cmd += ["--canvas", canvas_p or "<canvas_video>"]
        mask_spec = _build_mask_cli_spec(mask_p, invert=req.mask_invert, grow=req.mask_grow, feather=req.mask_feather)
        if mask_spec:
            cmd += ["--mask", mask_spec]
        cmd += ["--denoise", f"{denoise_val:g}"]
        dd = (req.diff_diffusion or "auto").strip().lower()
        if dd in ("auto", "on", "off") and (dd != "auto" or mask_spec):
            cmd += ["--diff-diffusion", dd]
        if req.facefix:
            cmd += ["--facefix"]
        if img_refs:
            mp_cap = "0.92mp" if len(img_refs) <= 2 else "0.5mp"
            for rspec in val_refs_fn(
                img_refs,
                conflicts=conflicts,
                tela_caps=tela_caps_vid,
                tela_ver=tela_ver,
                allow_window=True,
                default_size_fn=lambda _: mp_cap,
            ):
                cmd += ["--ref", rspec]
        for rspec in val_refs_fn(
            vid_refs + aud_refs,
            conflicts=conflicts,
            tela_caps=tela_caps_vid,
            tela_ver=tela_ver,
            allow_window=True,
        ):
            cmd += ["--ref", rspec]
    elif submode == "multiref":
        ordered = img_refs + vid_refs + aud_refs
        mp_cap = "0.92mp" if len(img_refs) <= 2 else "0.5mp"
        for rspec in val_refs_fn(
            ordered,
            conflicts=conflicts,
            tela_caps=tela_caps_vid,
            tela_ver=tela_ver,
            allow_window=True,
            default_size_fn=lambda _: mp_cap,
        ):
            cmd += ["--ref", rspec]
        if req.first_frame.strip():
            cmd += ["--first-frame", req.first_frame.strip()]
        if req.last_frame.strip():
            cmd += ["--last-frame", req.last_frame.strip()]
    elif submode == "shots":
        ordered_shots_refs = img_refs + vid_refs + aud_refs
        if ordered_shots_refs:
            mp_cap_shots = "0.92mp" if len(img_refs) <= 2 else "0.5mp"
            for rspec in val_refs_fn(
                ordered_shots_refs,
                conflicts=conflicts,
                tela_caps=tela_caps_vid,
                tela_ver=tela_ver,
                allow_window=False,
                default_size_fn=lambda _: mp_cap_shots,
            ):
                cmd += ["--ref", rspec]
        if req.first_frame.strip():
            cmd += ["--first-frame", req.first_frame.strip()]
        if req.last_frame.strip():
            cmd += ["--last-frame", req.last_frame.strip()]
        cmd += ["--shots", shots_arg]
    else:
        if img_refs:
            for rspec in val_refs_fn(
                img_refs[:1],
                conflicts=conflicts,
                tela_caps=tela_caps_vid,
                tela_ver=tela_ver,
                allow_window=True,
                default_size_fn=lambda _: "0.92mp",
            ):
                cmd += ["--ref", rspec]

    extra_tokens = parse_extra_cli_args(req.extra_args)
    conflicts.extend(_audit_extra_cli_args(extra_tokens, gpu_cc, tela_version=tela_ver))
    if extend_spec:
        cmd += ["--extend", extend_spec]

    if is_dub:
        upscaler_spec, upscaler_fam = "", ""
        lu_spec, lu_meta = "", {"scale": 1.0, "size": "", "mode": "split", "s1": 0, "s2": 0, "refine_base_steps": 0, "refine_stage2_steps": 0}
        cn_spec, ctrl_spec = "", ""
    else:
        upscaler_spec, upscaler_fam = _resolve_req_upscaler(
            req,
            scan=scan_vid,
            models_dir=models_dir,
            doc=doc,
            conflicts=conflicts,
        )
        if submode == "shots" and len(norm_shots) > 1 and upscaler_spec and not tela_caps_vid.get("shots_upscaler_fixed"):
            _add_conflict(
                conflicts,
                cid="shots_chained_upscaler_compound",
                layer="L3",
                severity="error",
                hard=True,
                message="多镜故事板模式 (`--shots`) 在引擎中会逐镜迭代输出分辨率，直接串联 `--upscaler` 会导致后续镜头被连续倍增 (2×→4×→8×)；请先以 1× 渲染合并成片，再点舞台下方「→ 2× 超分」。",
                fix_label="关闭串联超分",
                fix_patch={"upscaler": "off"},
            )
        vid_default_steps = _infer_default_total_steps(
            effective_ckpt,
            effective_lora,
            req_sampler_in,
            infer_lora_family(effective_lora),
        )
        lu_spec, lu_meta = app_attr("_build_latent_upscaler_cli_spec", _build_latent_upscaler_cli_spec)(
            latent_upscaler=getattr(req, "latent_upscaler", "off"),
            mode=str(getattr(req, "latent_upscaler_mode", "split") or "split"),
            s1=int(getattr(req, "latent_upscaler_s1", 0) or 0),
            s2=int(getattr(req, "latent_upscaler_s2", 0) or 0),
            split_sigma=getattr(req, "latent_upscaler_split_sigma", None),
            denoise=float(getattr(req, "latent_upscaler_denoise", 0.45) if getattr(req, "latent_upscaler_denoise", None) is not None else 0.45),
            scale=float(getattr(req, "latent_upscaler_scale", 2.0) or 2.0),
            size=str(getattr(req, "latent_upscaler_size", "") or ""),
            scan=scan_vid,
            doc=doc,
            conflicts=conflicts,
            submode=submode,
            eff_steps=req_steps_in,
            valid_knots=valid_knots,
            default_total_steps=vid_default_steps,
            has_dwd=has_dwd,
            has_pixel_upscaler=bool(upscaler_spec),
            is_remake=False,
            denoise_val=denoise_val,
            audio_arg=audio_arg,
            use_window=bool(use_window or any(tok == "--window-frames" for tok in extra_tokens)),
            tela_caps=tela_caps_vid,
            steps=int(getattr(req, "latent_upscaler_steps", 0) or 0),
            mounted_loras=[effective_lora] + [x["file"] for x in vid_extra_loras],
        )
        chained_two_pass = bool(lu_spec and upscaler_spec)
        if upscaler_spec and not chained_two_pass:
            cmd += ["--upscaler", upscaler_spec]
        if lu_spec:
            cmd += ["--latent-upscaler", lu_spec]
        cn_spec, ctrl_spec = _resolve_req_controlnet(
            req,
            scan=scan_vid,
            doc=doc,
            conflicts=conflicts,
            is_preview=is_preview,
            effective_ckpt=effective_ckpt,
            extra_loras=vid_extra_loras,
            step_cache=req.step_cache,
            eff_ref_tokens="full",
            use_window=use_window,
            submode=submode,
            is_remake=False,
        )
        if cn_spec:
            cmd += ["--controlnet", cn_spec]
        if ctrl_spec:
            cmd += ["--control", ctrl_spec]
        if (bool(cn_spec) or bool(resolved_dwd)) and app_attr("_is_resolved_ckpt_unpruned", _is_resolved_ckpt_unpruned)(
            effective_ckpt, scan_vid, gpu_cc=gpu_cc
        ):
            _add_conflict(
                conflicts,
                cid="unpruned_ckpt_controlnet_dwd_mutex",
                layer="L3",
                severity="error",
                hard=True,
                message="未剪枝 Comfy-Org 原版底座通过加载期 AdaLN 投影兼容推理，不支持与 `--controlnet` 或 `--dwd-adapter` 联用（请改用带 pruned 底座，或关闭 ControlNet / DWD）。",
                fix_label="关闭 ControlNet / DWD",
                fix_patch={"controlnet": "off", "dwd_adapter": ""},
            )
    dial_specs = app_attr("_parse_dial_entries", _parse_dial_entries)(
        getattr(req, "dials", None), scan=scan_vid, doc=doc, conflicts=conflicts
    )
    for ds in dial_specs:
        cmd += ["--dial", ds]
    v0521_flags_vid, v0521_eff_vid = app_attr("_build_v0521_inference_flags", _build_v0521_inference_flags)(
        req,
        cfg=cfg,
        doc=doc,
        conflicts=conflicts,
        tela_caps=tela_caps_vid,
        eff_cfg=eff_cfg,
        use_window=use_window,
        controlnet_active=bool(cn_spec),
        task_kind="video",
    )
    cmd += v0521_flags_vid
    spectral_flags_vid, eff_spectral_vid = app_attr("_validate_and_resolve_spectral", _validate_and_resolve_spectral)(
        getattr(req, "spectral", "off"),
        task_kind="video",
        sampler_eff=eff_sampler,
        expert_override=bool(req.expert_override),
        tela_version=tela_ver,
        tela_caps=tela_caps_vid,
        conflicts=conflicts,
        use_window=bool(use_window or any(tok == "--window-frames" for tok in extra_tokens)),
        is_remake=False,
        is_dub=is_dub,
        is_extend=bool(extend_spec or is_extend),
        has_guidance=bool(v0521_eff_vid["guidance"]),
        has_slg=bool(v0521_eff_vid["slg"]),
        has_inpaint=bool(
            submode == "inpaint"
            or canvas_p
            or mask_p
            or getattr(req, "facefix", False)
            or (submode == "inpaint" and denoise_val < 1.0 - 1e-4)
        ),
        has_controlnet=bool(cn_spec),
        has_latent_upscaler=bool(lu_spec),
        has_pins_or_kf=False,
    )
    cmd += spectral_flags_vid
    vc_flags_vid = app_attr("_build_video_codec_flags", _build_video_codec_flags)(cfg, tela_caps_vid)
    cmd += vc_flags_vid
    cmd += extra_tokens
    vid_preview_val = resolve_preview_cli_value(cfg, scan_vid, tela_caps_vid)
    if "--preview" not in cmd:
        cmd += ["--preview", vid_preview_val]
    if submode != "shots" or is_dub:
        cmd += ["--prompt", prompt_arg]

    stage_sizes, chained_two_pass, post_upscale_cmd, stage2_tmp_path, cmd_display_vid = _finalize_chained_upscale_commands(
        cmd,
        target_size=target_size,
        out_path_str=out_path_str,
        is_preview=is_preview,
        lu_spec=lu_spec,
        lu_meta=lu_meta,
        upscaler_spec=upscaler_spec,
        upscaler_scale=float(getattr(req, "upscaler_scale", 2.0) or 2.0),
        upscaler_fam=upscaler_fam,
        models_args=vid_models_args,
        doc=doc,
        cfg=cfg,
        vplan=vplan,
        ram_flags=ram_flags_vid,
        gpu_limit=gpu_limit,
        crf=int(req.crf if req.crf is not None else 16),
        pix_fmt=str(req.pix_fmt or "yuv420p"),
        conflicts=conflicts,
        preview_val=vid_preview_val,
        video_codec_flags=vc_flags_vid,
    )

    _enrich_vram_plan_policy(vplan, cmd)
    model_conflicts: list[dict[str, Any]] = []
    app_attr("_add_model_readiness", _add_model_readiness)(
        model_conflicts, scan_vid, req, effective_ckpt, prefer_role, effective_lora
    )

    return _build_compiled_plan_envelope(
        cmd=cmd,
        cmd_display=cmd_display_vid,
        effective={
            "checkpoint": effective_ckpt,
            "ckpt_role": infer_ckpt_role(effective_ckpt),
            "ckpt_precision": infer_ckpt_precision(effective_ckpt),
            "lora": effective_lora,
            "lora_family": infer_lora_family(effective_lora),
            "extra_loras": [{"file": x["file"], "strength": x["strength"], "mode": x["mode"]} for x in vid_extra_loras],
            "dwd_adapter": resolved_dwd,
            "video_submode": submode,
            "shots_count": len(norm_shots),
            "shots_follow_first": follow_first,
            "refmods": [rm["spec"] for rm in refmod_entries],
            "size": target_size,
            "stage2_size": stage_sizes["stage2_size"],
            "final_size": stage_sizes["final_size"],
            "step_desc": _step_desc_from_cmd(cmd),
            "chained_post_upscaler": chained_two_pass,
            "frames": eff_frames,
            "cfg": eff_cfg,
            "use_window": use_window,
            "window_frames": wf,
            "window_overlap": wo,
            "prompt_beats": prompt_beats,
            "actual_windows": actual_windows,
            "vram_budget": vplan["vram_budget"],
            "audio_arg": audio_arg,
            "ref_cache": req.ref_cache,
            "attn_quant": req.attn_quant,
            "spark_reblock_reuse": srr_vid,
            "upscaler": upscaler_spec,
            "upscaler_family": upscaler_fam,
            "latent_upscaler": lu_spec,
            "latent_upscaler_scale": float(lu_meta.get("scale") or 2.0) if lu_spec else 1.0,
            "controlnet": cn_spec,
            "control": ctrl_spec,
            "dials": dial_specs,
            "dub_video": dub_p,
            "extend_spec": extend_spec,
            "guidance": v0521_eff_vid["guidance"],
            "slg": v0521_eff_vid["slg"],
            "refiner_residency": v0521_eff_vid["refiner_residency"],
            "metadata_mode": v0521_eff_vid["metadata_mode"],
            "spectral": eff_spectral_vid,
            "gpu_limit": gpu_limit,
            "gpu_device": int(doc.get("gpu_device") or 0),
            "gpu_count": int(doc.get("gpu_count") or 1),
        },
        vram_plan=vplan,
        conflicts=conflicts,
        extra_fields={
            "post_upscale_cmd": post_upscale_cmd,
            "stage2_tmp_path": stage2_tmp_path,
            "latent_upscaler_meta": lu_meta,
            "model_conflicts": model_conflicts,
        },
    )


def compile_swap_plan(
    req: "SwapGenReq",
    cfg: dict[str, Any],
    doc: dict[str, Any],
    *,
    target_size: str = "",
    clip_dur: float = 0.0,
    final_audio: str = "",
    guide_input_path_str: str = "<guide_video>",
    out_path_str: str = "outputs/swaps/preview.mp4",
    prompt_arg: str = "@prompt.txt",
    neg_prompt_arg: str = "",
    is_preview: bool = False,
) -> dict[str, Any]:
    """Single source of truth for Video Swap (L0 -> L6 priority compiler + preview + execution)."""
    ctx = _build_compiler_context(cfg, doc, req)
    models_dir = ctx.models_dir
    extra_roots = ctx.extra_roots
    gpu_cc = ctx.gpu_cc
    tela_ver = ctx.tela_ver
    vram_gb = ctx.vram_gb
    vram_free_gb = ctx.vram_free_gb
    commit_avail_gb = ctx.commit_avail_gb
    policy = ctx.policy
    text_quant = ctx.text_quant
    text_int4 = ctx.text_int4
    gpu_limit = ctx.gpu_limit
    tela_caps_swap, ram_flags_swap = _resolve_compiler_doctor_and_caps(cfg, doc, tela_ver)

    swap_engine = (req.swap_engine or "ref2va").strip().lower()
    if swap_engine not in ("ref2va", "viggle_swap", "viggle_edit"):
        swap_engine = "ref2va"
    is_remake = swap_engine in ("viggle_swap", "viggle_edit")

    if not target_size:
        asp_raw = (req.aspect or "").strip().lower()
        if asp_raw == "custom":
            target_size = resolve_video_size("custom", req.mp, req.size)
        else:
            asp = req.aspect if req.aspect and asp_raw != "auto" else "9:16"
            default_mp = "0.57" if is_remake else "0.98"
            target_size = resolve_video_size(asp, req.mp or default_mp, "")
    tw, th = [int(x) for x in target_size.split("x")]
    if clip_dur <= 0:
        clip_dur = 5.0 if req.duration_mode == "preview_5s" else 15.0
    frames = max(1, int(round(clip_dur * 24.0))) if is_remake else seconds_to_h3_frames(clip_dur)

    prefer_role = "remake_edit" if swap_engine == "viggle_edit" else ("remake_swap" if swap_engine == "viggle_swap" else "ref2va")
    has_cn_swap = (
        (getattr(req, "controlnet", "off") or "off").strip().lower() not in ("", "off", "none")
        or bool((getattr(req, "control_media", "") or "").strip())
    )
    final_ckpt, final_lora = app_attr("resolve_auto_checkpoint_and_lora", resolve_auto_checkpoint_and_lora)(
        models_dir,
        req.checkpoint,
        "none" if is_remake else req.lora,
        prefer_role,
        gpu_cc=gpu_cc,
        prefer_precision=("int8" if has_cn_swap and not is_remake else ""),
        allow_missing_for_preview=is_preview,
        extra_roots=extra_roots,
        tela_version=tela_ver,
    )

    scan_fn = app_attr("scan_models_directory", scan_models_directory)
    res_spec_fn = app_attr("resolve_model_cli_spec", resolve_model_cli_spec)
    scan_rm = scan_fn(
        Path(models_dir) if models_dir else None,
        gpu_cc=gpu_cc,
        extra_roots=extra_roots,
        tela_version=tela_ver,
    ) if (models_dir or _remote_scan_needed()) else {}
    swap_extra_loras = (
        []
        if is_remake
        else _normalize_extra_loras(
            getattr(req, "extra_loras", None),
            legacy_lora2=req.lora2,
            legacy_lora2_strength=req.lora2_strength,
            default_mode=req.lora_mode,
            primary_lora=final_lora,
        )
    )
    for ex in swap_extra_loras:
        ex["cli_file"] = res_spec_fn(ex["file"], scan_rm.get("available_loras", []))

    conflicts, valid_knots = app_attr("_validate_l0_l2_l3_common", _validate_l0_l2_l3_common)(
        task_kind="swap",
        submode=swap_engine,
        effective_ckpt=final_ckpt,
        effective_lora=final_lora,
        lora2_file="" if is_remake else req.lora2,
        extra_loras=swap_extra_loras,
        lora_mode=req.lora_mode,
        dwd_adapter="",
        dit_quant=req.dit_quant,
        text_quant=text_quant,
        attn_quant=req.attn_quant,
        vae_dec_quant=req.vae_dec_quant,
        ref_cache=req.ref_cache,
        swap_engine=swap_engine,
        sampler="euler" if is_remake else req.sampler,
        steps=0 if is_remake else req.steps,
        knots_raw=req.knots,
        shift="" if is_remake else req.shift,
        cfg=1.0 if is_remake else float(req.cfg or 1.0),
        step_cache="off" if is_remake else req.step_cache,
        gpu_cc=gpu_cc,
        tela_version=tela_ver,
        models_dir=models_dir,
        expert_override=bool(req.expert_override),
        tela_caps=ctx.raw_doc_caps,
        scan=scan_rm,
    )

    if (req.aspect or "").strip().lower() == "custom" and (tw * th) / 1_000_000.0 > 2.2:
        _add_conflict(
            conflicts,
            cid="custom_size_high_mp",
            layer="L3",
            severity="warn",
            hard=False,
            message=f"自定义换人分辨率 {tw}×{th} ({(tw * th) / 1_000_000.0:.2f} MP) 超出视频官方 2.0MP 上限，显存占用将升高。",
            fix_label="切回自动比例",
            fix_patch={"aspect": "auto"},
            expert_override=bool(req.expert_override),
        )

    extra_imgs = [p.strip() for p in req.extra_ref_images if p.strip()][:6]
    role_raw = (req.role_image or "").strip()
    has_role_raw = bool(role_raw)
    raw_ref_imgs = (1 if (has_role_raw and role_raw != "<role_image>") else 0) + len(extra_imgs)
    if is_preview and role_raw == "<role_image>":
        raw_ref_imgs = 1 + len(extra_imgs)

    refmod_entries = _parse_refmod_entries(req.refmods, scan_refmods=scan_rm.get("available_refmods"))
    visual_refmods = sum(1 for rm in refmod_entries if rm["has_visual"])
    total_ref_imgs = raw_ref_imgs + visual_refmods

    ver_at_least = app_attr("tela_version_at_least", tela_version_at_least)
    if refmod_entries and not ver_at_least(tela_ver, (0, 5, 0)):
        _add_conflict(conflicts, cid="refmod_requires_050", layer="L0", severity="error", hard=True, message=f"`--refmod` 潜空间模块需 tela v0.5.0+（当前为 tela {tela_ver}）。")
    if gpu_limit >= 10 and not ver_at_least(tela_ver, (0, 4, 25)):
        _add_conflict(conflicts, cid="gpu_limit_requires_0425", layer="L0", severity="warn", hard=False, message=f"GPU 功耗限流 (`--gpu-limit`) 需 tela v0.4.25+，当前引擎 {tela_ver} 将不识别该参数。")

    if not is_preview and (raw_ref_imgs + visual_refmods) == 0:
        _add_conflict(
            conflicts,
            cid="swap_ref_missing",
            layer="L1",
            severity="error",
            hard=True,
            message="请上传至少 1 张角色参考图（或在 v0.5.1+ 中挂载视觉 RefMod 模块）。",
        )

    # Check Viggle Remake model availability & `--pins` validation (supports `none` placeholders on tela >= 0.5.5)
    pins_list: list[int | str] = []
    numeric_pins: list[int] = []
    pins_csv = ""
    eff_keyframe_until = max(0.0, min(1.0, float(req.keyframe_until if req.keyframe_until is not None else 0.9)))
    if is_remake:
        if models_dir:
            has_match = any(d["filename"] == final_ckpt for d in scan_rm.get("available_dit", []))
            if not has_match:
                _add_conflict(
                    conflicts,
                    cid="viggle_remake_ckpt_missing",
                    layer="L1",
                    severity="error",
                    hard=True,
                    message=f"本机未安装 Viggle Remake 底座 `{final_ckpt}`，请先在「模型管家」下载（已有 11.8G INT4 轻量版）。",
                    fix_label="切回 Ref2VA 经典换人",
                    fix_patch={"swap_engine": "ref2va", "checkpoint": "auto"},
                )
        pins_list, pins_err = parse_and_validate_pins(req.pins)
        numeric_pins = [x for x in pins_list if isinstance(x, int)]
        has_none_pin = any(x == "none" for x in pins_list)
        # Viggle Remake renders on the 17k+5 grid: tela validates pins against
        # full_frames = ((count - 5) / 17) * 17 + 5 (geometry.cpp), not the raw clip count.
        remake_frames = ((max(5, frames) - 5) // 17) * 17 + 5 if frames > 0 else 0
        if pins_err:
            _add_conflict(
                conflicts,
                cid="invalid_pins",
                layer="L3",
                severity="error",
                hard=True,
                message=pins_err,
                fix_label="清空关键帧号",
                fix_patch={"pins": ""},
            )
        elif pins_list and not numeric_pins:
            # All entries are `none`: nothing anchors any reference sheet -> engine error.
            _add_conflict(
                conflicts,
                cid="pins_all_none",
                layer="L3",
                severity="error",
                hard=True,
                message="关键帧号不能全部为 none（至少 1 项需为数字帧号），否则没有任何参考图被锚定。",
                fix_label="清空关键帧号",
                fix_patch={"pins": ""},
            )
        elif pins_list:
            pins_csv = ",".join(str(x) for x in pins_list)
            if has_none_pin and not ver_at_least(tela_ver, (0, 5, 5)):
                _add_conflict(
                    conflicts,
                    cid="pins_none_requires_055",
                    layer="L0",
                    severity="error",
                    hard=True,
                    message=f"在 `--pins` 中使用 `none` 跳过单张锁帧需 tela v0.5.5+（当前为 tela {tela_ver}）。",
                    fix_label="清空关键帧号",
                    fix_patch={"pins": ""},
                )
            elif len(pins_list) != raw_ref_imgs:
                _add_conflict(
                    conflicts,
                    cid="pins_count_mismatch",
                    layer="L3",
                    severity="error",
                    hard=True,
                    message=f"关键帧号 (--pins {pins_csv}) 共有 {len(pins_list)} 个，但原始参考图共 {raw_ref_imgs} 张（注：RefMod 不占用 --pins 名额）；每张原始图需对应 1 项帧号或 none。",
                    fix_label="清空关键帧号",
                    fix_patch={"pins": ""},
                )
            elif numeric_pins and remake_frames > 0 and max(numeric_pins) >= remake_frames:
                fix_kw = (
                    {"fix_label": "切为完整原视频", "fix_patch": {"duration_mode": "full"}}
                    if req.duration_mode == "preview_5s"
                    else {"fix_label": "清空关键帧号", "fix_patch": {"pins": ""}}
                )
                _add_conflict(
                    conflicts,
                    cid="pins_out_of_range",
                    layer="L3",
                    severity="error",
                    hard=True,
                    message=f"关键帧号 {max(numeric_pins)} 超出当前片段对齐后总帧数（约 {remake_frames} 帧，合法范围 0..{max(0, remake_frames - 1)}）。",
                    **fix_kw,
                )
        elif swap_engine == "viggle_edit":
            _add_conflict(
                conflicts,
                cid="viggle_edit_recommend_pins",
                layer="L3",
                severity="info",
                hard=False,
                message="Viggle 视频编辑模式通常配合 `--pins`（如 0、12,190 或 none,0）锚定关键帧；留空则按非锚定模式参考。",
            )
        if numeric_pins and eff_keyframe_until > 0.0 and (req.ref_cache or "off").strip().lower() not in ("", "off"):
            _add_conflict(
                conflicts,
                cid="remake_pins_ref_cache_disabled",
                layer="L4",
                severity="info",
                hard=False,
                message="Viggle Remake 启用动态关键帧释放 (`--pins` + `keyframe-until > 0`) 时会自动跳过 `--ref-cache` 以确保画面稳定。",
            )

    spark_off = (req.spark_mode or "auto").strip().lower() == "off" or (
        not is_remake and (req.spark_mode or "auto").strip().lower() == "auto" and policy == "quality"
    )
    eff_cfg = 1.0 if is_remake else float(req.cfg or 1.0)
    raw_wf = int(req.window_frames or 141)
    raw_wo = int(req.window_overlap or 39)

    resolved_swap_te_name = (
        req.text_encoder
        if req.text_encoder and req.text_encoder.strip() not in ("", "auto")
        else str(((scan_rm.get("available_text_encoders") or [{}])[0]).get("filename") or "")
    )
    refiner_host_swap = (getattr(req, "refiner_residency", "auto") or "auto").strip().lower() == "host" and bool(
        tela_caps_swap.get("refiner_residency", False)
    )
    vplan = app_attr("evaluate_vram_and_window", evaluate_vram_and_window)(
        vram_total_gb=vram_gb,
        vram_free_gb=vram_free_gb,
        commit_avail_gb=commit_avail_gb,
        ckpt_precision=infer_ckpt_precision(final_ckpt),
        dit_quant=req.dit_quant,
        width=tw,
        height=th,
        frames=frames,
        is_image=False,
        is_swap=True,
        has_video_ref=True,
        ref_img_count=total_ref_imgs,
        cfg=eff_cfg,
        spark_off=spark_off,
        spark_warmup=req.spark_warmup,
        has_dwd=False,
        window_mode="off" if is_remake else req.window_mode,
        window_frames=raw_wf,
        window_overlap=raw_wo,
        vram_policy=policy,
        text_int4=text_int4,
        text_quant=text_quant,
        text_encoder=resolved_swap_te_name,
        vram_budget_mode=str(cfg.get("vram_budget_mode") or "recommended"),
        vram_budget_custom_gb=float(cfg.get("vram_budget_custom_gb") or 0.0),
        tela_version=tela_ver,
        refiner_host=refiner_host_swap,
    )

    use_window = bool(vplan["use_window"])
    wf = int(vplan["window_frames"])
    wo = int(vplan["window_overlap"])
    valid_w_blend, w_blend_err = _parse_window_blend(req.window_blend)
    eff_swap_sampler = "euler" if is_remake else _resolve_effective_sampler(req.sampler, final_lora, "", final_ckpt, bool(valid_knots))
    # Hard engine mutexes (pack.cpp): windowed MultiDiffusion rejects keyframe-until
    # release with numeric pins, and silently ignores --ref-mask.
    if use_window and is_remake and numeric_pins and eff_keyframe_until > 0.0:
        _add_conflict(
            conflicts,
            cid="window_keyframe_until_mutex",
            layer="L4",
            severity="error",
            hard=True,
            message="分窗换人与动态关键帧释放（--pins + keyframe-until > 0）引擎级互斥；请将 keyframe-until 归 0 或关闭分窗。",
            fix_label="keyframe-until 归 0",
            fix_patch={"keyframe_until": 0.0},
        )
    if use_window and (req.ref_mask or "").strip():
        _add_conflict(
            conflicts,
            cid="window_refmask_disabled",
            layer="L4",
            severity="warn",
            hard=False,
            message="长视频分窗换人下 `--ref-mask` 会被引擎忽略（pack.cpp），本次执行已自动跳过参考遮罩。",
            fix_label="清空参考遮罩",
            fix_patch={"ref_mask": ""},
        )
    if use_window and w_blend_err:
        _add_conflict(
            conflicts,
            cid="invalid_window_blend",
            layer="L4",
            severity="error",
            hard=True,
            message=w_blend_err,
            fix_label="切回自动融合",
            fix_patch={"window_blend": "auto"},
        )
    elif use_window and eff_swap_sampler in MULTISTEP_SAMPLERS and valid_w_blend != "pin" and not valid_w_blend.startswith("pin:"):
        _add_conflict(
            conflicts,
            cid="multistep_window_blend_pin_only",
            layer="L4",
            severity="error",
            hard=True,
            message=f"多步求解采样器 `{eff_swap_sampler}` 在分窗换人下仅支持 `--window-blend pin`。",
            fix_label="接缝策略切为 pin",
            fix_patch={"window_blend": "pin"},
        )

    if req.window_mode == "manual" and (raw_wf != wf or raw_wo != wo):
        _add_conflict(
            conflicts,
            cid="window_phase_snapped",
            layer="L4",
            severity="warn",
            hard=False,
            message=f"换人手动滑窗已自动对齐 17k+5 网格：{raw_wf}/{raw_wo} → {wf}/{wo} 帧。",
            fix_label=f"对齐为 {wf}/{wo}",
            fix_patch={"window_frames": wf, "window_overlap": wo},
        )

    if use_window and eff_cfg > 1.0:
        if req.window_mode == "manual":
            _add_conflict(
                conflicts,
                cid="window_cfg_mutex",
                layer="L4",
                severity="error",
                hard=True,
                message="长视频分窗换人不支持 CFG > 1.0。",
                fix_label="CFG 归 1.0",
                fix_patch={"cfg": 1.0},
            )
        else:
            eff_cfg = 1.0
            _add_conflict(
                conflicts,
                cid="auto_window_cfg_downgrade",
                layer="L4",
                severity="warn",
                hard=False,
                message="长视频自动分窗不支持 CFG > 1.0，已自动降回 CFG=1.0。",
                fix_label="同步 CFG=1.0",
                fix_patch={"cfg": 1.0},
            )

    # Hard engine rule (tela.dll): windowed MultiDiffusion & Viggle Remake reject codec/pcrg ref_tokens!
    rtok = (req.ref_tokens or "full").strip().lower()
    want_codec = (not is_remake) and (req.use_codecopsd or rtok == "codec")
    want_pcrg = (not is_remake) and rtok.startswith("pcrg")
    eff_ref_tokens = "full"
    codec_file = Path(models_dir) / "loras" / "codecopsd_minimax_h3_ref2va.safetensors" if models_dir else Path()
    codec_scanned = any(
        Path(str(l.get("filename") or "")).name.lower() == "codecopsd_minimax_h3_ref2va.safetensors"
        for l in (scan_rm.get("available_loras") or [])
    )
    if want_codec or want_pcrg:
        if use_window:
            _add_conflict(
                conflicts,
                cid="window_reftokens_mutex",
                layer="L4",
                severity="warn",
                hard=False,
                message="长视频分窗与参考 Token 裁剪（CodecOPSD / PCRG）引擎级互斥，执行时将自动回退全量参考 Token (full)。",
                fix_label="切回 full 参考 Token",
                fix_patch={"ref_tokens": "full"},
            )
            eff_ref_tokens = "full"
        elif want_codec:
            if doc.get("codec_gazer") is False:
                _add_conflict(
                    conflicts,
                    cid="codecopsd_no_gazer",
                    layer="L0",
                    severity="warn",
                    hard=False,
                    message="当前 tela 引擎未启用 CodecOPSD 码流分析器 (codec_gazer=false)，已自动回退 full；建议改用 `--ref-cache auto` 获取 1.45× 加速。",
                    fix_label="改用 DnA 参考缓存 (auto)",
                    fix_patch={"ref_tokens": "full", "ref_cache": "auto"},
                )
                eff_ref_tokens = "full"
            elif codec_scanned or codec_file.is_file():
                eff_ref_tokens = "codec"
            else:
                _add_conflict(
                    conflicts,
                    cid="codecopsd_missing",
                    layer="L3",
                    severity="warn",
                    hard=False,
                    message="未安装 codecopsd_minimax_h3_ref2va.safetensors，将回退全量参考 Token (full)。",
                    fix_label="切回 full",
                    fix_patch={"ref_tokens": "full"},
                )
                eff_ref_tokens = "full"
        elif want_pcrg:
            # options.cpp: exactly `pcrg[:drop[:sigma]]` with <=2 params, finite floats,
            # 0 < drop < 1 and 0 <= sigma <= 1. Anything else (bad prefix like "pcrgfoo",
            # extra colons, nan/inf) must hit the hard error branch and fall back to full.
            pcrg_ok = False
            pcrg_parts = rtok.split(":")
            if pcrg_parts[0] == "pcrg" and len(pcrg_parts) <= 3:
                try:
                    pcrg_drop = float(pcrg_parts[1]) if len(pcrg_parts) >= 2 and pcrg_parts[1].strip() else 0.70
                    pcrg_sigma = float(pcrg_parts[2]) if len(pcrg_parts) >= 3 and pcrg_parts[2].strip() else 0.40
                    pcrg_ok = (
                        math.isfinite(pcrg_drop)
                        and math.isfinite(pcrg_sigma)
                        and 0.0 < pcrg_drop < 1.0
                        and 0.0 <= pcrg_sigma <= 1.0
                    )
                except (TypeError, ValueError):
                    pcrg_ok = False
            if pcrg_ok:
                eff_ref_tokens = rtok
            else:
                _add_conflict(
                    conflicts,
                    cid="pcrg_invalid_params",
                    layer="L3",
                    severity="error",
                    hard=True,
                    message=f"`--ref-tokens {rtok}` 参数无效：drop 必须在 (0, 1) 内、sigma 必须在 [0, 1] 内（示例 pcrg:0.7:0.4）。",
                    fix_label="切回 full",
                    fix_patch={"ref_tokens": "full"},
                )
                eff_ref_tokens = "full"

    if vplan["anti_wddm_triggered"] and req.window_mode == "off" and frames > wf and eff_cfg <= 1.0:
        _add_conflict(
            conflicts,
            cid="forced_single_pass_wddm_guard",
            layer="L5",
            severity="warn",
            hard=False,
            message=f"换人强制单次直出峰值约 {vplan['est_single_pass_gb']}G 超出安全显存 {vplan['safe_budget_gb']}G，已注入 `--vram-budget {vplan['vram_budget']}` 防 WDDM 假死。",
            fix_label="切回自动滑窗",
            fix_patch={"window_mode": "auto"},
        )
    if vplan.get("stream_floor_tight"):
        cur_mp = (tw * th) / 1_000_000.0
        target_mp = "0.4" if vram_gb <= 7.0 else "0.5"
        fix_kw = (
            {"fix_label": f"降到 {target_mp} MP 安全档", "fix_patch": {"mp": target_mp}}
            if cur_mp > float(target_mp) + 0.08
            else {}
        )
        _add_conflict(
            conflicts,
            cid="small_vram_single_pass_tight",
            layer="L5",
            severity="warn",
            hard=False,
            message=(
                f"当前 {vram_gb:.0f}G 显存按块流式预算为 {vplan['vram_budget']}，"
                f"即使 50 层全流式卸载，换人单次激活仍约需 ~{vplan['est_stream_floor_gb']}G，建议降低分辨率档位。"
            ),
            **fix_kw,
        )

    lint_fn = app_attr("_lint_prompt_density", _lint_prompt_density)
    if (req.custom_prompt or "").strip():
        for dwarn in lint_fn(req.custom_prompt, cfg=eff_cfg, is_viggle_edit=(swap_engine == "viggle_edit")):
            _add_conflict(
                conflicts,
                cid="prompt_density_warn",
                layer="L3",
                severity="warn",
                hard=False,
                message=dwarn,
                expert_override=bool(req.expert_override),
            )

    cli_swap_ckpt = res_spec_fn(final_ckpt, scan_rm.get("available_dit", []))
    cli_swap_lora = res_spec_fn(final_lora, scan_rm.get("available_loras", []))
    cli_swap_lora2 = res_spec_fn(req.lora2, scan_rm.get("available_loras", [])) if (not is_remake and req.lora2.strip()) else ""
    cli_swap_te = (
        res_spec_fn(req.text_encoder, scan_rm.get("available_text_encoders", []))
        if req.text_encoder and req.text_encoder.strip() not in ("", "auto")
        else _resolve_auto_text_encoder_cli(scan_rm, models_dir, text_quant, text_int4)
    )
    cli_swap_vvae = _resolve_effective_video_vae_cli(scan_rm, models_dir)
    cli_swap_vvae_dec = _resolve_effective_video_vae_decode_cli(scan_rm, models_dir, req.vae_dec_quant)
    cli_swap_avae = _resolve_nested_catalog_vae(scan_rm, "audio_vae_fp32", models_dir)

    srr_swap = (getattr(req, "spark_reblock_reuse", "on") or "on").strip().lower()
    if srr_swap == "off" and not tela_caps_swap.get("spark_reblock_reuse"):
        _add_conflict(
            conflicts,
            cid="spark_reblock_reuse_requires_0520",
            layer="L0",
            severity="warn",
            hard=False,
            message=f"`--spark-reblock-reuse off` 需 tela v0.5.20+（当前为 tela {tela_ver or '未知'}），本次将忽略该开关。",
            fix_label="切回自动复用 (on)",
            fix_patch={"spark_reblock_reuse": "on"},
        )

    is_unlimited_sw = (
        str(cfg.get("vram_budget_mode") or "").strip().lower() == "unlimited"
        or str(vplan.get("vram_budget_mode") or "").strip().lower() == "unlimited"
    )
    flags = app_attr("select_quant_and_lora_flags", select_quant_and_lora_flags)(
        final_ckpt,
        final_lora,
        vram_gb,
        policy,
        gpu_cc=gpu_cc,
        text_int4=text_int4,
        text_quant=text_quant,
        gpu_limit=gpu_limit,
        dit_quant=req.dit_quant,
        attn_quant=req.attn_quant,
        vae_enc_quant=req.vae_enc_quant,
        vae_dec_quant=req.vae_dec_quant,
        cuda_graph=req.cuda_graph,
        ref_vlm_drop=req.ref_vlm_drop,
        ref_cache=req.ref_cache,
        remake_mode=swap_engine if is_remake else "",
        pins_csv=pins_csv,
        keyframe_until=eff_keyframe_until,
        lora_strength=req.lora_strength,
        lora_mode=req.lora_mode,
        lora2_file=req.lora2,
        lora2_strength=req.lora2_strength,
        extra_loras=swap_extra_loras,
        steps=req.steps,
        sampler=req.sampler,
        cfg=eff_cfg,
        shift=req.shift,
        knots=valid_knots,
        spark_mode=req.spark_mode,
        spark_tau=req.spark_tau,
        spark_warmup=req.spark_warmup,
        spark_min_rows=req.spark_min_rows,
        step_cache=req.step_cache,
        step_cache_thresh=req.step_cache_thresh,
        text_encoder=req.text_encoder,
        is_video=True,
        explicit_vram_budget="" if is_unlimited_sw else vplan["vram_budget"],
        cli_lora_file=cli_swap_lora,
        cli_lora2_file=cli_swap_lora2,
        cli_text_encoder=cli_swap_te,
        cli_video_vae=cli_swap_vvae,
        cli_video_vae_decode=cli_swap_vvae_dec,
        cli_audio_vae=cli_swap_avae,
        skip_auto_vram_cap=True if is_unlimited_sw else not bool(vplan["vram_budget"]),
        ram_budget_flags=ram_flags_swap,
        spark_reblock_reuse=srr_swap,
        tela_caps=tela_caps_swap,
    )

    swap_models_args = ctx.models_args
    tela_exe = app_attr("TELA_EXE", TELA_EXE)
    dev_flags_fn = app_attr("_device_cli_flags", _device_cli_flags)
    cmd = [
        str(tela_exe),
        "render",
        *dev_flags_fn(doc, cfg),
        *swap_models_args,
        "--checkpoint",
        cli_swap_ckpt,
        *flags,
    ]
    if eff_ref_tokens == "codec":
        codec_lora = res_spec_fn("codecopsd_minimax_h3_ref2va.safetensors", scan_rm.get("available_loras", []))
        cmd += ["--lora", f"{codec_lora.replace(chr(92), '/')}:1.0:ref", "--ref-tokens", "codec"]
    elif eff_ref_tokens.startswith("pcrg"):
        cmd += ["--ref-tokens", eff_ref_tokens]

    if req.ref_mask and req.ref_mask.strip() and not use_window:
        # pack.cpp: windowed renders silently drop --ref-mask; only emit it when it applies.
        cmd += ["--ref-mask", req.ref_mask.strip()]

    img_cap = "0.92mp" if not extra_imgs else "0.6mp"
    role_ref = req.role_image.strip()
    out_mp = round((tw * th) / 1_000_000.0, 2)
    guide_mp = app_attr("_resolve_guide_mp", _resolve_guide_mp)(
        req.guide_mp,
        req.char_type,
        is_remake=is_remake,
        has_pins=bool(pins_csv),
        output_mp=out_mp,
    )
    guide_ref_spec = f"{guide_input_path_str}:{guide_mp}mp" if guide_mp else guide_input_path_str
    eff_audio = final_audio or ("forced" if req.audio_mode in ("auto", "forced", "") else req.audio_mode)

    for rm in refmod_entries:
        cmd += ["--refmod", rm["spec"]]

    val_refs_fn = app_attr("_validate_and_format_ref_list", _validate_and_format_ref_list)
    swap_raw_refs = ([role_ref] if role_ref else []) + extra_imgs
    if is_remake:
        # Official Viggle Remake `--remake on`: guide first, then optional raw PNG sheets (0 raw sheets OK if visual RefMod present)
        cmd += ["--ref", guide_ref_spec]
        for rspec in val_refs_fn(
            swap_raw_refs,
            conflicts=conflicts,
            tela_caps=tela_caps_swap,
            tela_ver=tela_ver,
            allow_window=False,
            is_remake=True,
        ):
            cmd += ["--ref", rspec]
    else:
        for rspec in val_refs_fn(
            swap_raw_refs,
            conflicts=conflicts,
            tela_caps=tela_caps_swap,
            tela_ver=tela_ver,
            allow_window=True,
            is_remake=False,
            default_size_fn=(lambda idx: img_cap if (role_ref and idx == 0) else "0.5mp"),
        ):
            cmd += ["--ref", rspec]
        cmd += ["--ref", guide_ref_spec]

    cmd += [
        "--size",
        target_size,
        "--audio",
        eff_audio,
        "--crf",
        str(max(0, min(51, int(req.crf if req.crf is not None else 16)))),
        "--pix-fmt",
        req.pix_fmt if req.pix_fmt in ("yuv420p", "yuv444p") else "yuv420p",
        "--seed",
        str(req.seed),
    ]

    if eff_cfg > 1.0 and neg_prompt_arg:
        cmd += ["--prompt-neg", neg_prompt_arg]

    _lu_raw_sw = (getattr(req, "latent_upscaler", "off") or "off").strip().lower()
    _lu_mode_sw = (getattr(req, "latent_upscaler_mode", "split") or "split").strip().lower()
    _lu_refvsr_sw = bool(
        "taomate" in _lu_raw_sw
        or "refvsr" in _lu_raw_sw
        or Path(_lu_raw_sw).name == "upsampler.safetensors"
    )
    _lu_is_split_sw = bool(
        _lu_raw_sw
        and _lu_raw_sw not in ("off", "none")
        and _lu_mode_sw == "split"
        and not _lu_refvsr_sw
    )
    if use_window:
        w_rope = req.window_rope if req.window_rope in ("local", "global") else "local"
        cmd += ["--window-frames", str(wf), "--window-overlap", str(wo), "--window-rope", w_rope, "--window-blend", valid_w_blend]
    elif (
        (req.window_mode or "auto").strip().lower() == "off"
        and not _lu_is_split_sw
        and frames > 22
        and (frames / 24.0) <= MAX_SAFE_SINGLE_PASS_SECONDS
        and not vplan.get("stream_floor_tight")
        and not vplan.get("commit_tight")
        and not any(tok == "--window-frames" for tok in parse_extra_cli_args(req.extra_args))
        and app_attr("resolve_effective_vram_budget_gb", resolve_effective_vram_budget_gb)(
            vram_gb,
            policy,
            "" if is_unlimited_sw else vplan.get("vram_budget", ""),
            skip_auto_cap=is_unlimited_sw,
        ) > 0
    ):
        cmd += ["--window-frames", str(ceil_h3_window_frames(frames))]

    extra_tokens = parse_extra_cli_args(req.extra_args)
    conflicts.extend(_audit_extra_cli_args(extra_tokens, gpu_cc, tela_version=tela_ver))
    upscaler_spec, upscaler_fam = _resolve_req_upscaler(
        req,
        scan=scan_rm,
        models_dir=models_dir,
        doc=doc,
        conflicts=conflicts,
    )
    swap_default_steps = _infer_default_total_steps(
        final_ckpt,
        final_lora,
        req.sampler,
        infer_lora_family(final_lora),
        is_remake=is_remake,
    )
    lu_spec_sw, lu_meta_sw = app_attr("_build_latent_upscaler_cli_spec", _build_latent_upscaler_cli_spec)(
        latent_upscaler=getattr(req, "latent_upscaler", "off"),
        mode=str(getattr(req, "latent_upscaler_mode", "split") or "split"),
        s1=int(getattr(req, "latent_upscaler_s1", 0) or 0),
        s2=int(getattr(req, "latent_upscaler_s2", 0) or 0),
        split_sigma=getattr(req, "latent_upscaler_split_sigma", None),
        denoise=float(getattr(req, "latent_upscaler_denoise", 0.45) if getattr(req, "latent_upscaler_denoise", None) is not None else 0.45),
        scale=float(getattr(req, "latent_upscaler_scale", 2.0) or 2.0),
        size=str(getattr(req, "latent_upscaler_size", "") or ""),
        scan=scan_rm,
        doc=doc,
        conflicts=conflicts,
        submode=swap_engine,
        eff_steps=0 if is_remake else int(req.steps or 0),
        valid_knots=valid_knots,
        default_total_steps=swap_default_steps,
        has_dwd=False,
        has_pixel_upscaler=bool(upscaler_spec),
        is_remake=is_remake,
        denoise_val=1.0,
        audio_arg=eff_audio,
        use_window=bool(use_window or any(tok == "--window-frames" for tok in extra_tokens)),
        tela_caps=tela_caps_swap,
        steps=int(getattr(req, "latent_upscaler_steps", 0) or 0),
        mounted_loras=[final_lora] + [x["file"] for x in swap_extra_loras],
    )
    chained_two_pass_sw = bool(lu_spec_sw and upscaler_spec)
    if upscaler_spec and not chained_two_pass_sw:
        cmd += ["--upscaler", upscaler_spec]
    if lu_spec_sw:
        cmd += ["--latent-upscaler", lu_spec_sw]
    cn_spec_sw, ctrl_spec_sw = _resolve_req_controlnet(
        req,
        scan=scan_rm,
        doc=doc,
        conflicts=conflicts,
        is_preview=is_preview,
        effective_ckpt=final_ckpt,
        extra_loras=swap_extra_loras,
        step_cache="off" if is_remake else req.step_cache,
        eff_ref_tokens=eff_ref_tokens,
        use_window=use_window,
        submode=swap_engine,
        is_remake=is_remake,
    )
    if cn_spec_sw:
        cmd += ["--controlnet", cn_spec_sw]
    if ctrl_spec_sw:
        cmd += ["--control", ctrl_spec_sw]
    if bool(cn_spec_sw) and app_attr("_is_resolved_ckpt_unpruned", _is_resolved_ckpt_unpruned)(
        final_ckpt, scan_rm, gpu_cc=gpu_cc
    ):
        _add_conflict(
            conflicts,
            cid="unpruned_ckpt_controlnet_dwd_mutex",
            layer="L3",
            severity="error",
            hard=True,
            message="未剪枝 Comfy-Org 原版底座通过加载期 AdaLN 投影兼容推理，不支持与 `--controlnet` 联用（请改用带 pruned 底座，或关闭 ControlNet）。",
            fix_label="关闭 ControlNet / DWD",
            fix_patch={"controlnet": "off", "dwd_adapter": ""},
        )
    dial_specs_sw = app_attr("_parse_dial_entries", _parse_dial_entries)(
        getattr(req, "dials", None), scan=scan_rm, doc=doc, conflicts=conflicts
    )
    for ds in dial_specs_sw:
        cmd += ["--dial", ds]
    v0521_flags_sw, v0521_eff_sw = app_attr("_build_v0521_inference_flags", _build_v0521_inference_flags)(
        req,
        cfg=cfg,
        doc=doc,
        conflicts=conflicts,
        tela_caps=tela_caps_swap,
        eff_cfg=eff_cfg,
        use_window=use_window,
        controlnet_active=bool(cn_spec_sw),
        task_kind="swap",
    )
    cmd += v0521_flags_sw
    spectral_flags_sw, eff_spectral_sw = app_attr("_validate_and_resolve_spectral", _validate_and_resolve_spectral)(
        getattr(req, "spectral", "off"),
        task_kind="swap",
        sampler_eff=eff_swap_sampler,
        expert_override=bool(req.expert_override),
        tela_version=tela_ver,
        tela_caps=tela_caps_swap,
        conflicts=conflicts,
        use_window=bool(use_window or any(tok == "--window-frames" for tok in extra_tokens)),
        is_remake=is_remake,
        is_dub=False,
        is_extend=False,
        has_guidance=bool(v0521_eff_sw["guidance"]),
        has_slg=bool(v0521_eff_sw["slg"]),
        has_inpaint=False,
        has_controlnet=bool(cn_spec_sw),
        has_latent_upscaler=bool(lu_spec_sw),
        has_pins_or_kf=bool((getattr(req, "pins", "") or "").strip() or pins_csv or (is_remake and eff_keyframe_until > 0.0)),
    )
    cmd += spectral_flags_sw
    vc_flags_sw = app_attr("_build_video_codec_flags", _build_video_codec_flags)(cfg, tela_caps_swap)
    cmd += vc_flags_sw
    cmd += extra_tokens
    swap_preview_val = resolve_preview_cli_value(cfg, scan_rm, tela_caps_swap)
    if "--preview" not in cmd:
        cmd += ["--preview", swap_preview_val]
    cmd += ["--prompt", prompt_arg]

    stage_sizes_sw, chained_two_pass_sw, post_upscale_cmd_sw, stage2_tmp_path_sw, cmd_display_sw = _finalize_chained_upscale_commands(
        cmd,
        target_size=target_size,
        out_path_str=out_path_str,
        is_preview=is_preview,
        lu_spec=lu_spec_sw,
        lu_meta=lu_meta_sw,
        upscaler_spec=upscaler_spec,
        upscaler_scale=float(getattr(req, "upscaler_scale", 2.0) or 2.0),
        upscaler_fam=upscaler_fam,
        models_args=swap_models_args,
        doc=doc,
        cfg=cfg,
        vplan=vplan,
        ram_flags=ram_flags_swap,
        gpu_limit=gpu_limit,
        crf=int(req.crf if req.crf is not None else 16),
        pix_fmt=str(req.pix_fmt or "yuv420p"),
        conflicts=conflicts,
        preview_val=swap_preview_val,
        video_codec_flags=vc_flags_sw,
    )

    _enrich_vram_plan_policy(vplan, cmd)
    model_conflicts: list[dict[str, Any]] = []
    app_attr("_add_model_readiness", _add_model_readiness)(
        model_conflicts, scan_rm, req, final_ckpt, prefer_role, final_lora, use_second_lora=not is_remake
    )

    return _build_compiled_plan_envelope(
        cmd=cmd,
        cmd_display=cmd_display_sw,
        effective={
            "checkpoint": final_ckpt,
            "ckpt_role": infer_ckpt_role(final_ckpt),
            "ckpt_precision": infer_ckpt_precision(final_ckpt),
            "lora": final_lora,
            "lora_family": infer_lora_family(final_lora),
            "extra_loras": [{"file": x["file"], "strength": x["strength"], "mode": x["mode"]} for x in swap_extra_loras],
            "size": target_size,
            "stage2_size": stage_sizes_sw["stage2_size"],
            "final_size": stage_sizes_sw["final_size"],
            "step_desc": _step_desc_from_cmd(cmd),
            "chained_post_upscaler": chained_two_pass_sw,
            "frames": frames,
            "cfg": eff_cfg,
            "use_window": use_window,
            "window_frames": wf,
            "window_overlap": wo,
            "vram_budget": vplan["vram_budget"],
            "ref_tokens": eff_ref_tokens,
            "ref_cache": req.ref_cache,
            "attn_quant": req.attn_quant,
            "spark_reblock_reuse": srr_swap,
            "swap_engine": swap_engine,
            "refmods": [rm["spec"] for rm in refmod_entries],
            "pins": pins_csv,
            "keyframe_until": eff_keyframe_until if (is_remake and pins_csv) else 0.0,
            "guide_mp": guide_mp,
            "upscaler": upscaler_spec,
            "upscaler_family": upscaler_fam,
            "latent_upscaler": lu_spec_sw,
            "latent_upscaler_scale": float(lu_meta_sw.get("scale") or 2.0) if lu_spec_sw else 1.0,
            "controlnet": cn_spec_sw,
            "control": ctrl_spec_sw,
            "dials": dial_specs_sw,
            "guidance": v0521_eff_sw["guidance"],
            "slg": v0521_eff_sw["slg"],
            "refiner_residency": v0521_eff_sw["refiner_residency"],
            "metadata_mode": v0521_eff_sw["metadata_mode"],
            "spectral": eff_spectral_sw,
            "gpu_limit": gpu_limit,
            "gpu_device": int(doc.get("gpu_device") or 0),
            "gpu_count": int(doc.get("gpu_count") or 1),
        },
        vram_plan=vplan,
        conflicts=conflicts,
        extra_fields={
            "post_upscale_cmd": post_upscale_cmd_sw,
            "stage2_tmp_path": stage2_tmp_path_sw,
            "latent_upscaler_meta": lu_meta_sw,
            "model_conflicts": model_conflicts,
        },
    )


def compile_image_plan(
    req: "ImageGenReq",
    cfg: dict[str, Any],
    doc: dict[str, Any],
    *,
    out_path_str: str = "outputs/images/preview.png",
    prompt_arg: str = "@prompt.txt",
    neg_prompt_arg: str = "",
    is_preview: bool = False,
) -> dict[str, Any]:
    """Single source of truth for Still Image generation & Inpaint (L0 -> L6 priority compiler)."""
    ctx = _build_compiler_context(cfg, doc, req)
    models_dir = ctx.models_dir
    extra_roots = ctx.extra_roots
    gpu_cc = ctx.gpu_cc
    tela_ver = ctx.tela_ver
    vram_gb = ctx.vram_gb
    vram_free_gb = ctx.vram_free_gb
    commit_avail_gb = ctx.commit_avail_gb
    policy = ctx.policy
    text_quant = ctx.text_quant
    text_int4 = ctx.text_int4
    gpu_limit = ctx.gpu_limit
    tela_caps_img, ram_flags_img = _resolve_compiler_doctor_and_caps(cfg, doc, tela_ver)

    size, source_dims, resize_back_to_source = app_attr("resolve_image_render_size", resolve_image_render_size)(req)
    tw, th = [int(x) for x in size.split("x")]

    submode = (req.image_submode or "standard").strip().lower()
    if submode not in ("standard", "inpaint"):
        submode = "standard"
    canvas_p = (req.canvas_path or "").strip()
    if canvas_p and submode != "inpaint":
        submode = "inpaint"
    is_inpaint = submode == "inpaint"
    prefer_role = "ref2va" if is_inpaint else "image"

    scan_fn = app_attr("scan_models_directory", scan_models_directory)
    res_spec_fn = app_attr("resolve_model_cli_spec", resolve_model_cli_spec)
    scan_img = scan_fn(
        Path(models_dir) if models_dir else None,
        gpu_cc=gpu_cc,
        extra_roots=extra_roots,
        tela_version=tela_ver,
    )
    final_ckpt, final_lora = app_attr("resolve_auto_checkpoint_and_lora", resolve_auto_checkpoint_and_lora)(
        models_dir,
        req.checkpoint,
        req.lora,
        prefer_role,
        gpu_cc=gpu_cc,
        allow_missing_for_preview=is_preview,
        extra_roots=extra_roots,
        tela_version=tela_ver,
    )
    img_vae = (req.image_vae or "auto").strip()
    refs = [r.strip() for r in req.ref_images if r.strip()]
    if not refs and req.ref_image.strip():
        refs = [req.ref_image.strip()]
    refs = refs[:9]
    refmod_entries = _parse_refmod_entries(req.refmods, scan_refmods=scan_img.get("available_refmods"))

    img_extra_loras = _normalize_extra_loras(
        getattr(req, "extra_loras", None),
        legacy_lora2=req.lora2,
        legacy_lora2_strength=req.lora2_strength,
        default_mode=req.lora_mode,
        primary_lora=final_lora,
    )
    for ex in img_extra_loras:
        ex["cli_file"] = res_spec_fn(ex["file"], scan_img.get("available_loras", []))

    conflicts, valid_knots = app_attr("_validate_l0_l2_l3_common", _validate_l0_l2_l3_common)(
        task_kind="image",
        submode=submode,
        effective_ckpt=final_ckpt,
        effective_lora=final_lora,
        lora2_file=req.lora2,
        extra_loras=img_extra_loras,
        lora_mode=req.lora_mode,
        dwd_adapter="",
        dit_quant=req.dit_quant,
        text_quant=text_quant,
        attn_quant=req.attn_quant,
        vae_dec_quant="int8",
        sampler=req.sampler,
        steps=req.steps,
        knots_raw=req.knots,
        shift=req.shift,
        cfg=float(req.cfg or 1.0),
        step_cache="off",
        gpu_cc=gpu_cc,
        tela_version=tela_ver,
        models_dir=models_dir,
        expert_override=bool(req.expert_override),
        tela_caps=ctx.raw_doc_caps,
        scan=scan_img,
    )

    if (req.aspect or "").strip().lower() == "custom" and (tw * th) / 1_000_000.0 > 16.8:
        _add_conflict(
            conflicts,
            cid="custom_size_high_mp",
            layer="L3",
            severity="warn",
            hard=False,
            message=f"自定义生图分辨率 {tw}×{th} ({(tw * th) / 1_000_000.0:.1f} MP) 超出 16MP 推荐区间，请留意显存与编码内存。",
            fix_label="切回 9:16",
            fix_patch={"aspect": "9:16"},
            expert_override=bool(req.expert_override),
        )

    asp_low = (req.aspect or "9:16").strip().lower()
    mp_low = (req.megapixels or "4mp").strip().lower()
    if (
        (asp_low in SOURCE_SIZE_ASPECTS or mp_low in SOURCE_SIZE_MPS)
        and source_dims is None
        and not _parse_custom_size(req.size or "", min_side=256, max_side=6144)
    ):
        _add_conflict(
            conflicts,
            cid="source_size_requires_ref",
            layer="L1",
            severity="error",
            hard=True,
            message="选择跟随原图比例/像素需要先上传一张参考图。",
            fix_label="切回 9:16 · 4MP",
            fix_patch={"aspect": "9:16", "megapixels": "4mp"},
        )

    ver_at_least = app_attr("tela_version_at_least", tela_version_at_least)
    mask_p = (req.mask_path or "").strip()
    denoise_val = float(req.denoise if req.denoise is not None else 0.75)
    if is_inpaint:
        if not ver_at_least(tela_ver, (0, 5, 0)):
            _add_conflict(conflicts, cid="inpaint_requires_050", layer="L0", severity="error", hard=True, message=f"静帧局部重绘 (`--canvas`) 需 tela v0.5.0+（当前为 tela {tela_ver}）。")
        if not canvas_p and not is_preview:
            _add_conflict(conflicts, cid="inpaint_canvas_missing", layer="L1", severity="error", hard=True, message="静帧局部重绘模式请上传『待修改原图 (--canvas)』。")
        if req.facefix and not mask_p and not is_preview:
            _add_conflict(conflicts, cid="facefix_mask_missing", layer="L1", severity="error", hard=True, message="启用高清人脸/局部精修 (`--facefix`) 必须上传『黑白遮罩 (--mask)』。")
        if not (0.0 < denoise_val <= 1.0):
            _add_conflict(conflicts, cid="invalid_denoise", layer="L3", severity="error", hard=True, message="重绘强度 (`--denoise`) 必须在 (0, 1] 范围内。", fix_label="设为 0.75", fix_patch={"denoise": 0.75})
        if infer_ckpt_role(final_ckpt) == "image":
            _add_conflict(conflicts, cid="inpaint_image_requires_ref2va", layer="L3", severity="error", hard=False, message="静帧局部重绘 / FaceFix 需使用 `Ref2VA` 底座 + Pika LoRA，不能用 PDD H3-Image 底座。", fix_label="切回自动 Ref2VA 底座", fix_patch={"checkpoint": "auto", "lora": "auto"}, expert_override=bool(req.expert_override))

    if refmod_entries and not ver_at_least(tela_ver, (0, 5, 0)):
        _add_conflict(conflicts, cid="refmod_requires_050", layer="L0", severity="error", hard=True, message=f"`--refmod` 潜空间模块需 tela v0.5.0+（当前为 tela {tela_ver}）。")
    if gpu_limit >= 10 and not ver_at_least(tela_ver, (0, 4, 25)):
        _add_conflict(conflicts, cid="gpu_limit_requires_0425", layer="L0", severity="warn", hard=False, message=f"GPU 功耗限流 (`--gpu-limit`) 需 tela v0.4.25+。")

    resolved_img_te_name = (
        req.text_encoder
        if req.text_encoder and req.text_encoder.strip() not in ("", "auto")
        else str(((scan_img.get("available_text_encoders") or [{}])[0]).get("filename") or "")
    )
    refiner_host_img = (getattr(req, "refiner_residency", "auto") or "auto").strip().lower() == "host" and bool(
        tela_caps_img.get("refiner_residency", False)
    )
    vplan = app_attr("evaluate_vram_and_window", evaluate_vram_and_window)(
        vram_total_gb=vram_gb,
        vram_free_gb=vram_free_gb,
        commit_avail_gb=commit_avail_gb,
        ckpt_precision=infer_ckpt_precision(final_ckpt),
        dit_quant=req.dit_quant,
        width=tw,
        height=th,
        frames=1,
        is_image=True,
        is_swap=False,
        has_video_ref=False,
        ref_img_count=len(refs),
        cfg=float(req.cfg or 1.0),
        spark_off=False,
        spark_warmup=None,
        has_dwd=False,
        window_mode="off",
        window_frames=141,
        window_overlap=39,
        vram_policy=policy,
        text_int4=text_int4,
        text_quant=text_quant,
        text_encoder=resolved_img_te_name,
        vram_budget_mode=str(cfg.get("vram_budget_mode") or "recommended"),
        vram_budget_custom_gb=float(cfg.get("vram_budget_custom_gb") or 0.0),
        tela_version=tela_ver,
        refiner_host=refiner_host_img,
    )

    cli_img_ckpt = res_spec_fn(final_ckpt, scan_img.get("available_dit", []))
    cli_img_lora = res_spec_fn(final_lora, scan_img.get("available_loras", []))
    cli_img_lora2 = res_spec_fn(req.lora2, scan_img.get("available_loras", [])) if req.lora2.strip() else ""
    img_vaes = scan_img.get("available_image_vaes", [])
    if img_vae in ("", "auto") and img_vaes:
        top_ivae = img_vaes[0]
        if top_ivae.get("from_fallback") or ("/" in str(top_ivae.get("filename") or "")):
            cli_img_vae = str(top_ivae.get("abs_path") or top_ivae["filename"])
        else:
            cli_img_vae = "auto"
    else:
        cli_img_vae = res_spec_fn(img_vae, img_vaes)
    cli_img_te = (
        res_spec_fn(req.text_encoder, scan_img.get("available_text_encoders", []))
        if req.text_encoder and req.text_encoder.strip() not in ("", "auto")
        else _resolve_auto_text_encoder_cli(scan_img, models_dir, text_quant, text_int4)
    )
    cli_img_vvae = _resolve_effective_video_vae_cli(scan_img, models_dir)
    cli_img_avae = _resolve_nested_catalog_vae(scan_img, "audio_vae_fp32", models_dir)

    extra_tokens = parse_extra_cli_args(req.extra_args)
    is_unlimited_img = (
        str(cfg.get("vram_budget_mode") or "").strip().lower() == "unlimited"
        or str(vplan.get("vram_budget_mode") or "").strip().lower() == "unlimited"
    )
    flags = app_attr("select_quant_and_lora_flags", select_quant_and_lora_flags)(
        final_ckpt,
        final_lora,
        vram_gb,
        policy,
        gpu_cc=gpu_cc,
        text_int4=text_int4,
        text_quant=text_quant,
        gpu_limit=gpu_limit,
        dit_quant=req.dit_quant,
        attn_quant=req.attn_quant,
        cuda_graph=req.cuda_graph,
        lora_strength=req.lora_strength,
        lora_mode=req.lora_mode,
        lora2_file=req.lora2,
        lora2_strength=req.lora2_strength,
        extra_loras=img_extra_loras,
        steps=req.steps,
        sampler=req.sampler,
        cfg=float(req.cfg or 1.0),
        shift=req.shift,
        knots=valid_knots,
        spark_mode=("on" if (tw * th) >= 7_500_000 and "--spark" not in extra_tokens else "auto"),
        text_encoder=req.text_encoder,
        is_video=False,
        explicit_vram_budget="" if is_unlimited_img else vplan["vram_budget"],
        cli_lora_file=cli_img_lora,
        cli_lora2_file=cli_img_lora2,
        cli_text_encoder=cli_img_te,
        cli_video_vae=cli_img_vvae,
        cli_audio_vae=cli_img_avae,
        skip_auto_vram_cap=True if is_unlimited_img else not bool(vplan["vram_budget"]),
        ram_budget_flags=ram_flags_img,
        tela_caps=tela_caps_img,
    )

    img_models_args = ctx.models_args
    tela_exe = app_attr("TELA_EXE", TELA_EXE)
    dev_flags_fn = app_attr("_device_cli_flags", _device_cli_flags)
    cmd = [
        str(tela_exe),
        "render",
        *dev_flags_fn(doc, cfg),
        *img_models_args,
        "--checkpoint",
        cli_img_ckpt,
        "--image-vae",
        cli_img_vae,
        *flags,
        "--size",
        size,
        "--frames",
        "1",
        "--audio",
        "none",
        "--seed",
        str(req.seed),
    ]
    if float(req.cfg or 1.0) > 1.0 and neg_prompt_arg:
        cmd += ["--prompt-neg", neg_prompt_arg]
    for rm in refmod_entries:
        cmd += ["--refmod", rm["spec"]]
    if is_inpaint:
        cmd += ["--canvas", canvas_p or "<canvas_image>"]
        mask_spec = _build_mask_cli_spec(mask_p, invert=req.mask_invert, grow=req.mask_grow, feather=req.mask_feather)
        if mask_spec:
            cmd += ["--mask", mask_spec]
        cmd += ["--denoise", f"{denoise_val:g}"]
        dd = (req.diff_diffusion or "auto").strip().lower()
        if dd in ("auto", "on", "off") and (dd != "auto" or mask_spec):
            cmd += ["--diff-diffusion", dd]
        if req.facefix:
            cmd += ["--facefix"]
    val_refs_fn = app_attr("_validate_and_format_ref_list", _validate_and_format_ref_list)
    if refs:
        mp_cap = "0.92mp" if len(refs) <= 2 else "0.5mp"
        for rspec in val_refs_fn(
            refs,
            conflicts=conflicts,
            tela_caps=tela_caps_img,
            tela_ver=tela_ver,
            allow_window=False,
            is_remake=False,
            default_size_fn=lambda _: mp_cap,
        ):
            cmd += ["--ref", rspec]

    conflicts.extend(_audit_extra_cli_args(extra_tokens, gpu_cc, tela_version=tela_ver))
    upscaler_spec, upscaler_fam = _resolve_req_upscaler(
        req,
        scan=scan_img,
        models_dir=models_dir,
        doc=doc,
        conflicts=conflicts,
    )
    if upscaler_spec:
        cmd += ["--upscaler", upscaler_spec]
    dial_specs_img = app_attr("_parse_dial_entries", _parse_dial_entries)(
        getattr(req, "dials", None), scan=scan_img, doc=doc, conflicts=conflicts
    )
    for ds in dial_specs_img:
        cmd += ["--dial", ds]
    v0521_flags_img, v0521_eff_img = app_attr("_build_v0521_inference_flags", _build_v0521_inference_flags)(
        req,
        cfg=cfg,
        doc=doc,
        conflicts=conflicts,
        tela_caps=tela_caps_img,
        eff_cfg=float(req.cfg or 1.0),
        use_window=False,
        controlnet_active=False,
        task_kind="image",
    )
    eff_img_sampler = _resolve_effective_sampler(req.sampler, final_lora, "", final_ckpt, bool(valid_knots))
    spectral_flags_img, eff_spectral_img = app_attr("_validate_and_resolve_spectral", _validate_and_resolve_spectral)(
        getattr(req, "spectral", "off"),
        task_kind="image",
        sampler_eff=eff_img_sampler,
        expert_override=bool(req.expert_override),
        tela_version=tela_ver,
        tela_caps=tela_caps_img,
        conflicts=conflicts,
        use_window=False,
        is_remake=False,
        is_dub=False,
        is_extend=False,
        has_guidance=bool(v0521_eff_img["guidance"]),
        has_slg=bool(v0521_eff_img["slg"]),
        has_inpaint=bool(
            is_inpaint
            or canvas_p
            or mask_p
            or getattr(req, "facefix", False)
            or (is_inpaint and denoise_val < 1.0 - 1e-4)
        ),
        has_controlnet=False,
        has_latent_upscaler=False,
        has_pins_or_kf=False,
    )
    cmd += v0521_flags_img
    cmd += spectral_flags_img
    cmd += extra_tokens
    if "--preview" not in cmd:
        cmd += ["--preview", resolve_preview_cli_value(cfg, scan_img, tela_caps_img, is_image=True)]
    cmd += ["--prompt", prompt_arg, "-o", out_path_str]

    _enrich_vram_plan_policy(vplan, cmd)
    model_conflicts: list[dict[str, Any]] = []
    app_attr("_add_model_readiness", _add_model_readiness)(
        model_conflicts,
        scan_img,
        req,
        final_ckpt,
        prefer_role,
        final_lora,
        use_image_vae=infer_ckpt_role(final_ckpt) == "image",
    )

    return _build_compiled_plan_envelope(
        cmd=cmd,
        cmd_display=_format_cmd_display(cmd),
        effective={
            "checkpoint": final_ckpt,
            "ckpt_role": infer_ckpt_role(final_ckpt),
            "ckpt_precision": infer_ckpt_precision(final_ckpt),
            "lora": final_lora,
            "lora_family": infer_lora_family(final_lora),
            "extra_loras": [{"file": x["file"], "strength": x["strength"], "mode": x["mode"]} for x in img_extra_loras],
            "image_submode": submode,
            "upscaler": upscaler_spec,
            "upscaler_family": upscaler_fam,
            "dials": dial_specs_img,
            "guidance": v0521_eff_img["guidance"],
            "slg": v0521_eff_img["slg"],
            "refiner_residency": v0521_eff_img["refiner_residency"],
            "metadata_mode": v0521_eff_img["metadata_mode"],
            "spectral": eff_spectral_img,
            "refmods": [rm["spec"] for rm in refmod_entries],
            "size": size,
            "source_size": f"{source_dims[0]}x{source_dims[1]}" if source_dims else "",
            "resize_back_to_source": bool(resize_back_to_source),
            "step_desc": _step_desc_from_cmd(cmd),
            "frames": 1,
            "cfg": float(req.cfg or 1.0),
            "use_window": False,
            "vram_budget": vplan["vram_budget"],
            "gpu_limit": gpu_limit,
            "gpu_device": int(doc.get("gpu_device") or 0),
            "gpu_count": int(doc.get("gpu_count") or 1),
        },
        vram_plan=vplan,
        conflicts=conflicts,
        extra_fields={"model_conflicts": model_conflicts},
    )


def compile_upscale_plan(
    req: "UpscaleReq",
    cfg: dict[str, Any],
    doc: dict[str, Any],
    *,
    out_path_str: str = "<auto>",
    is_preview: bool = False,
) -> dict[str, Any]:
    """Builds validated standalone `--upscaler` CLI plan (RelayVSR / SeedVR2) without `--checkpoint` or `--prompt`."""
    ctx = _build_compiler_context(cfg, doc, req, gpu_limit_zero_passthrough=True)
    models_dir = ctx.models_dir
    up_extra_roots = ctx.extra_roots
    gpu_cc = ctx.gpu_cc
    vram_gb = ctx.vram_gb
    vram_free_gb = ctx.vram_free_gb
    tela_ver = ctx.tela_ver
    policy = ctx.policy
    gpu_limit = ctx.gpu_limit

    scan_up = app_attr("scan_models_directory", scan_models_directory)(
        Path(models_dir) if models_dir else None,
        gpu_cc=gpu_cc,
        extra_roots=up_extra_roots,
        tela_version=tela_ver,
    )
    caps_up, ram_flags_up = _resolve_compiler_doctor_and_caps(cfg, doc, tela_ver)
    cc_supported_fn = app_attr("_is_gpu_cc_supported", _is_gpu_cc_supported)
    conflicts: list[dict[str, Any]] = []
    turing_up_ok = cc_supported_fn(75, tela_version=tela_ver, tela_caps=caps_up)
    if gpu_cc > 0 and not cc_supported_fn(gpu_cc, tela_version=tela_ver, tela_caps=caps_up):
        min_sm = "75" if turing_up_ok else "86"
        _add_conflict(
            conflicts,
            cid="gpu_unsupported",
            layer="L0",
            severity="error",
            hard=True,
            message=f"当前显卡架构 sm_{gpu_cc} 不受当前 Tela 内核支持（需 sm_{min_sm}+）。",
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

    in_raw = (req.input_path or "").strip()
    if not in_raw and not is_preview:
        _add_conflict(
            conflicts,
            cid="upscale_input_missing",
            layer="L1",
            severity="error",
            hard=True,
            message="请先选择要超分的输入视频或图片文件。",
        )
    elif in_raw and not is_preview and not Path(in_raw).is_file():
        _add_conflict(
            conflicts,
            cid="upscale_input_not_found",
            layer="L1",
            severity="error",
            hard=True,
            message=f"找不到输入文件：{in_raw}",
        )

    up_choice = (req.upscaler or "relayvsr").strip()
    if up_choice.lower() in ("", "off", "none"):
        up_choice = "relayvsr"
    upscaler_spec, upscaler_fam = app_attr("_build_upscaler_cli_spec", _build_upscaler_cli_spec)(
        upscaler=up_choice,
        scale=float(req.scale or 2.0),
        quant=str(req.quant or "int8"),
        detail=float(1.0 if req.detail is None else req.detail),
        interval=int(req.interval if req.interval is not None else 15),
        color_fix=str(req.color_fix or "lab"),
        batch_size=int(req.batch_size or 0),
        overlap=int(req.overlap or 0),
        tile=int(req.tile or 0),
        tile_overlap=int(req.tile_overlap or 0),
        noise=float(req.noise or 0.0),
        seed=int(req.seed if req.seed is not None else -1),
        scan=scan_up,
        models_dir=models_dir,
        doc=doc,
        conflicts=conflicts,
        is_standalone=True,
    )

    safe_vram_gb = app_attr("compute_safe_vram_gb", compute_safe_vram_gb)(vram_total_gb=vram_gb, vram_free_gb=vram_free_gb)
    is_relay_x4 = upscaler_fam == "relayvsr" and (
        "x4" in (upscaler_spec or up_choice).lower()
        or "_4x" in (upscaler_spec or up_choice).lower()
        or abs(float(req.scale or 2.0) - 4.0) < 1e-3
    )
    eff_scale = 4.0 if is_relay_x4 else (2.0 if upscaler_fam == "relayvsr" else float(req.scale or 2.0))
    est_gb = 4.5 if is_relay_x4 else (3.0 if upscaler_fam == "relayvsr" else (18.4 if "7b" in (upscaler_spec or up_choice).lower() else 12.0))
    vram_budget, vram_budget_gb, _, resolved_bmode = app_attr("_compute_streaming_budget", _compute_streaming_budget)(
        vram_gb,
        safe_vram_gb,
        policy,
        est_gb,
        vram_free_gb=vram_free_gb,
        vram_budget_mode=str(cfg.get("vram_budget_mode") or "recommended"),
        vram_budget_custom_gb=float(cfg.get("vram_budget_custom_gb") or 0.0),
        tela_version=tela_ver,
    )

    if str(cfg.get("vram_budget_mode") or "").strip().lower() == "unlimited" or str(resolved_bmode) == "unlimited":
        vram_budget = ""
        vram_budget_gb = 0.0
    in_arg = in_raw or "<input_media>"
    is_vid_in = bool(in_raw and _is_video_path(in_raw))
    is_vid_upscale_target = is_vid_in or (
        not in_raw and not str(out_path_str or "").lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".gif"))
    )
    up_models_args = ctx.models_args
    tela_exe = app_attr("TELA_EXE", TELA_EXE)
    dev_flags_fn = app_attr("_device_cli_flags", _device_cli_flags)
    cmd: list[str] = [
        str(tela_exe),
        "render",
        *dev_flags_fn(doc, cfg),
        "-i",
        in_arg,
        "--upscaler",
        upscaler_spec or up_choice,
        *up_models_args,
    ]
    if vram_budget:
        cmd += ["--vram-budget", vram_budget]
    cmd += ram_flags_up
    if gpu_limit >= 10:
        cmd += ["--gpu-limit", f"{gpu_limit}%"]
    if is_vid_in or not in_raw:
        crf_val = max(0, min(51, int(req.crf if req.crf is not None else 16)))
        pix_fmt_val = (req.pix_fmt or "yuv420p").strip().lower()
        if crf_val != 16:
            cmd += ["--crf", str(crf_val)]
        if pix_fmt_val in ("yuv420p", "yuv444p") and pix_fmt_val != "yuv420p":
            cmd += ["--pix-fmt", pix_fmt_val]
    if is_vid_upscale_target:
        cmd += app_attr("_build_video_codec_flags", _build_video_codec_flags)(cfg, caps_up)

    extra_tokens = parse_extra_cli_args(req.extra_args)
    conflicts.extend(_audit_extra_cli_args(extra_tokens, gpu_cc, tela_version=tela_ver))
    cmd += extra_tokens
    if "--preview" not in cmd:
        cmd += ["--preview", resolve_preview_cli_value(cfg, scan_up, caps_up, is_image=bool(in_raw and not is_vid_in))]
    cmd += ["-o", out_path_str]

    mode_cn = {"low": "最低保守", "recommended": "推荐安全", "high": "最高激进", "custom": "手动自定义", "unlimited": "不限制显存"}.get(resolved_bmode, "推荐安全")
    summary = (
        f"独立原生超分 ({upscaler_fam or 'upscaler'} · {eff_scale:g}×)"
        + (f" · 显存安全线 {vram_budget} ({mode_cn})" if vram_budget else " · 显存全常驻模式")
    )

    return _build_compiled_plan_envelope(
        cmd=cmd,
        cmd_display=_format_cmd_display(cmd),
        effective={
            "upscaler": upscaler_spec or up_choice,
            "upscaler_family": upscaler_fam,
            "scale": eff_scale,
            "vram_budget": vram_budget,
            "gpu_limit": gpu_limit,
            "gpu_device": int(doc.get("gpu_device") or 0),
            "gpu_count": int(doc.get("gpu_count") or 1),
        },
        vram_plan={
            "level": "ok",
            "summary": summary,
            "vram_total_gb": vram_gb,
            "vram_free_gb": vram_free_gb,
            "safe_budget_gb": safe_vram_gb,
            "vram_budget": vram_budget,
            "vram_budget_gb": vram_budget_gb,
            "vram_budget_mode": resolved_bmode,
            "commit_tight": False,
            "use_window": False,
        },
        conflicts=conflicts,
    )


TASK_COMPILER_REGISTRY: dict[str, TaskCompilerProtocol] = {
    "video": compile_video_plan,
    "swap": compile_swap_plan,
    "image": compile_image_plan,
    "upscale": compile_upscale_plan,
}


__all__ = [
    "SOURCE_SIZE_ASPECTS",
    "SOURCE_SIZE_MPS",
    "TASK_COMPILER_REGISTRY",
    "_build_video_codec_flags",
    "_grid_size_for_source",
    "_source_reference_dimensions",
    "_step_desc_from_cmd",
    "compile_image_plan",
    "compile_swap_plan",
    "compile_upscale_plan",
    "compile_video_plan",
    "resolve_image_render_size",
]
