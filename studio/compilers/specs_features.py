# -*- coding: utf-8 -*-
"""Phase A: Feature, checkpoint, LoRA, quantization, upscaler, ControlNet, dial, and ref spec builders."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
from typing import Any

from studio.compilers.media_grid import (
    NATIVE_SAMPLERS,
    PIKA_6STEP_KNOTS,
    VALID_SAMPLERS,
    VIGGLE_EDIT_KNOTS,
    VIGGLE_SWAP_KNOTS,
    _format_ref_spec_with_modifiers,
    _infer_baked_fast_default_steps,
    _infer_is_baked_fast_ckpt,
    _infer_is_fasth3_omni,
    _is_audio_path,
    _is_video_path,
    _parse_ref_item_modifiers,
    infer_ckpt_precision,
    infer_ckpt_role,
    infer_lora_family,
    infer_lora_role,
    is_accel_lora,
    validate_knots_csv,
)
from studio.compilers.solver_guards import StageSizeChain, _add_conflict
from studio.core.config_store import _normalize_gpu_limit, _normalize_preview_mode, _normalize_text_quant
from studio.core.context import app_attr
from studio.core.hardware_doctor import (
    compute_tela_capabilities as _default_compute_tela_capabilities,
    compute_vram_budget_flags,
    tela_version_at_least,
)
from studio.model_registry import inspect_safetensors_header, resolve_model_cli_spec, scan_models_directory


def resolve_auto_checkpoint_and_lora(
    models_dir: str,
    requested_ckpt: str,
    requested_lora: str,
    prefer_role: str,  # "ref2va" | "fl2va" | "image"
    gpu_cc: int = 0,
    *,
    prefer_precision: str = "",
    allow_missing_for_preview: bool = False,
    extra_roots: list[Path] | None = None,
    tela_version: str = "",
    allow_same_family_role_map: bool = False,
) -> tuple[str, str]:
    """Resolves 'auto' checkpoint/LoRA while 100% respecting any explicit user selection."""
    scan = app_attr("scan_models_directory", scan_models_directory)(
        Path(models_dir) if models_dir else None,
        gpu_cc=gpu_cc,
        extra_roots=extra_roots,
        tela_version=tela_version,
    )
    dits = scan.get("available_dit", [])
    loras = scan.get("available_loras", [])

    def _pick_dit(role: str) -> str:
        cands = [d for d in dits if d["role"] == role]
        if prefer_precision:
            p_hit = next((d["filename"] for d in cands if d.get("precision") == prefer_precision), "")
            if p_hit:
                return p_hit
        return cands[0]["filename"] if cands else ""

    if not requested_ckpt or requested_ckpt == "auto":
        if prefer_role == "fl2va":
            picked = _pick_dit("fl2va") or _pick_dit("ref2va")
        elif prefer_role == "ref2va":
            picked = _pick_dit("ref2va") or _pick_dit("fl2va")
        elif prefer_role == "remake_swap":
            picked = _pick_dit("remake_swap")
        elif prefer_role == "remake_edit":
            picked = _pick_dit("remake_edit")
        else:
            picked = _pick_dit("image") or _pick_dit("ref2va") or _pick_dit("fl2va") or (dits[0]["filename"] if dits else "")
        final_ckpt = picked
    else:
        final_ckpt = requested_ckpt

    if not final_ckpt:
        if allow_missing_for_preview:
            fallback_map = {
                "fl2va": "minimax-h3-fl2va-nvfp4.safetensors" if gpu_cc >= 120 else "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                "ref2va": "minimax-h3-ref2va-nvfp4.safetensors" if gpu_cc >= 120 else "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
                "remake_swap": "viggle_remake_swap_pruned_int8_convrot.safetensors",
                "remake_edit": "viggle_remake_edit_pruned_int8_convrot.safetensors",
                "image": "minimax-h3-image-nvfp4.safetensors" if gpu_cc >= 120 else "minimax-h3-image-int4.safetensors",
            }
            final_ckpt = fallback_map.get(prefer_role, fallback_map["fl2va"])
        elif prefer_role in ("remake_swap", "remake_edit"):
            need_name = "viggle_remake_edit_pruned_int8_convrot.safetensors" if prefer_role == "remake_edit" else "viggle_remake_swap_pruned_int8_convrot.safetensors"
            raise RuntimeError(f"未检测到 Viggle Remake 底座 ({need_name})，请先在顶部『模型管家』下载 Viggle Remake 模型。")
        else:
            raise RuntimeError("未检测到可用的 MiniMax-H3 主模型，请先在顶部『模型管家』下载或关联 ComfyUI 目录。")

    if prefer_role in ("remake_swap", "remake_edit") or infer_ckpt_role(final_ckpt) in ("remake_swap", "remake_edit"):
        return final_ckpt, "none"

    ckpt_role = infer_ckpt_role(final_ckpt)
    role_want = "fl2va" if ckpt_role == "fl2va" else ("ref2va" if ckpt_role == "ref2va" else ("fl2va" if "fl2va" in final_ckpt.lower() else "ref2va"))

    req_lora = (requested_lora or "auto").strip()
    if req_lora == "auto_lightx2v":
        if role_want == "ref2va":
            matched = next((l["filename"] for l in loras if "ref2v_turbo_8step" in l["filename"].lower()), "")
            if not matched:
                matched = next((l["filename"] for l in loras if l["role"] == "ref2va" and infer_lora_family(l["filename"]) == "lightx2v"), "")
            if not matched:
                matched = next((l["filename"] for l in loras if "fl2v_turbo_8step" in l["filename"].lower()), "")
        else:
            matched = next((l["filename"] for l in loras if "fl2v_turbo_8step" in l["filename"].lower()), "")
        if not matched:
            matched = next((l["filename"] for l in loras if l["role"] == role_want and is_accel_lora(l["filename"])), "")
        if not matched:
            matched = next((l["filename"] for l in loras if l["role"] == "fl2va" and is_accel_lora(l["filename"])), "")
        final_lora = matched or "none"
    elif req_lora == "auto_lightx2v_4step":
        matched = next(
            (l["filename"] for l in loras if "4step" in l["filename"].lower() and ("lightx2v" in l["filename"].lower() or "turbo" in l["filename"].lower()) and l["role"] == role_want),
            "",
        )
        if not matched:
            matched = next(
                (l["filename"] for l in loras if "4step" in l["filename"].lower() and ("lightx2v" in l["filename"].lower() or "turbo" in l["filename"].lower())),
                "",
            )
        if not matched:
            matched = next((l["filename"] for l in loras if ("ref2v_turbo_8step" if role_want == "ref2va" else "fl2v_turbo_8step") in l["filename"].lower()), "")
        if not matched:
            matched = next((l["filename"] for l in loras if "fl2v_turbo_8step" in l["filename"].lower()), "")
        final_lora = matched or "none"
    elif req_lora == "auto_anyflow2":
        matched = next(
            (l["filename"] for l in loras if "anyflow" in l["filename"].lower() and l["role"] == role_want),
            "",
        )
        if not matched:
            matched = next((l["filename"] for l in loras if "anyflow" in l["filename"].lower()), "")
        final_lora = matched or "none"
    elif req_lora == "auto_pika_8step":
        matched = next(
            (l["filename"] for l in loras if "pika" in l["filename"].lower() and "8step" in l["filename"].lower() and l["role"] == role_want),
            "",
        )
        if not matched:
            matched = next((l["filename"] for l in loras if "pika" in l["filename"].lower() and "8step" in l["filename"].lower()), "")
        if not matched:
            matched = next((l["filename"] for l in loras if "pika" in l["filename"].lower() and l["role"] == role_want), "")
        final_lora = matched or "none"
    elif req_lora == "auto_pika":
        matched = next(
            (l["filename"] for l in loras if "pika" in l["filename"].lower() and "8step" not in l["filename"].lower() and l["role"] == role_want),
            "",
        )
        if not matched:
            matched = next(
                (l["filename"] for l in loras if "pika" in l["filename"].lower() and l["role"] == role_want),
                "",
            )
        if not matched:
            matched = next((l["filename"] for l in loras if l["role"] == role_want and is_accel_lora(l["filename"])), "")
        final_lora = matched or "none"
    elif not req_lora or req_lora == "auto":
        ckpt_low = final_ckpt.lower()
        if "image" in ckpt_low:
            final_lora = "none"
        elif ckpt_role == "fl2va":
            matched = next((l["filename"] for l in loras if "fl2v_turbo_8step" in l["filename"].lower()), "")
            if not matched:
                matched = next((l["filename"] for l in loras if l["role"] == "fl2va" and is_accel_lora(l["filename"])), "")
            final_lora = matched or "none"
        else:
            if prefer_role == "fl2va" and not allow_same_family_role_map and "hybrid" not in ckpt_low:
                final_lora = "none"
            else:
                matched = next((l["filename"] for l in loras if "ref2v_turbo_8step" in l["filename"].lower()), "")
                if not matched:
                    matched = next((l["filename"] for l in loras if l["role"] == "ref2va" and is_accel_lora(l["filename"])), "")
                final_lora = matched or "none"
    else:
        final_lora = req_lora
        if allow_same_family_role_map and role_want in ("fl2va", "ref2va"):
            l_role = infer_lora_role(req_lora)
            l_fam = infer_lora_family(req_lora)
            if l_role in ("fl2va", "ref2va") and l_role != role_want and l_fam in ("pika", "pika_8step", "anyflow2", "lightx2v"):
                if l_fam == "lightx2v":
                    step_tag = "4step" if "4step" in req_lora.lower() else "8step"
                    mapped = next(
                        (
                            l["filename"]
                            for l in loras
                            if step_tag in l["filename"].lower()
                            and l["role"] == role_want
                            and infer_lora_family(l["filename"]) == "lightx2v"
                        ),
                        "",
                    )
                    if not mapped:
                        mapped = next(
                            (l["filename"] for l in loras if l["role"] == role_want and infer_lora_family(l["filename"]) == "lightx2v"),
                            "",
                        )
                else:
                    fam_kw = "anyflow" if l_fam == "anyflow2" else ("8step" if l_fam == "pika_8step" else "pika")
                    mapped = next(
                        (l["filename"] for l in loras if fam_kw in l["filename"].lower() and l["role"] == role_want and infer_lora_family(l["filename"]) == l_fam),
                        "",
                    )
                    if not mapped and l_fam == "pika":
                        mapped = next((l["filename"] for l in loras if "pika" in l["filename"].lower() and l["role"] == role_want), "")
                if mapped:
                    final_lora = mapped

    return final_ckpt, final_lora


def _resolve_nested_catalog_vae(scan: dict[str, Any], cat_id: str, models_dir: str) -> str:
    """Returns absolute path for a catalog VAE only when nested or on fallback root (avoiding hardlinks)."""
    if not scan:
        return ""
    for entry in scan.get("catalog") or []:
        if entry.get("id") != cat_id or not entry.get("installed"):
            continue
        abs_p = str(entry.get("abs_path") or "").strip()
        fname = str(entry.get("matched_file") or entry.get("filename") or "").strip()
        if not abs_p:
            return ""
        if entry.get("from_fallback"):
            return abs_p
        if models_dir:
            try:
                if Path(abs_p).parent.resolve() != (Path(models_dir) / "vae").resolve():
                    return abs_p
            except OSError:
                if fname and "/" in fname:
                    return abs_p
        return ""
    return ""


def _resolve_default_nested_text_encoder(scan: dict[str, Any], models_dir: str) -> str:
    """If the highest-priority text encoder is in a nested subfolder or fallback root, pass its CLI spec explicitly."""
    tes = scan.get("available_text_encoders") or []
    if not tes:
        return ""
    top = tes[0]
    fname = str(top.get("filename") or "")
    if "/" in fname or top.get("from_fallback"):
        return app_attr("resolve_model_cli_spec", resolve_model_cli_spec)(fname, tes)
    return ""


# tela's bare `--quant text=<x>` filename defaults (h3/options.cpp:79-93) do NOT match
# the files Studio downloads (e.g. text=nvfp4 wants qwen3vl_..._nvfp4.safetensors while
# Studio ships ..._nvfp4_awq.safetensors; text=int4 wants ..._int8_convrot while Studio
# ships ..._int4.safetensors). Whenever a global text_quant is pinned, resolve the
# precision-compatible installed encoder and pass it explicitly.
_TEXT_QUANT_COMPAT_PRECISIONS: dict[str, tuple[str, ...]] = {
    "nvfp4": ("nvfp4", "nvfp4_awq"),
    "nvfp4a8": ("nvfp4", "nvfp4_awq"),
    "int4": ("w4a8",),
    "w4a8": ("w4a8",),
    "w4a16": ("int8",),
    "int8": ("int8",),
    "bf16": ("bf16",),
}


def _resolve_quant_text_encoder_cli(scan: dict[str, Any], text_quant: str) -> str:
    """Resolve an installed text encoder matching the pinned global text_quant precision."""
    eff_tq = app_attr("_normalize_text_quant", _normalize_text_quant)(str(text_quant or "auto"))
    if eff_tq == "auto":
        return ""
    compat = _TEXT_QUANT_COMPAT_PRECISIONS.get(eff_tq, ())
    tes = scan.get("available_text_encoders") or []
    res_spec = app_attr("resolve_model_cli_spec", resolve_model_cli_spec)
    for te in tes:
        if str(te.get("precision") or "").lower() in compat:
            return res_spec(str(te.get("filename") or ""), tes)
    return ""


def _resolve_auto_text_encoder_cli(
    scan: dict[str, Any],
    models_dir: str,
    text_quant: str,
    text_int4: bool = False,
) -> str:
    """Resolves the `--text-encoder` CLI spec for tasks without an explicit encoder.

    A pinned global text_quant (or the legacy ``text_int4`` flag) takes precedence:
    the precision-compatible installed encoder is resolved FIRST so a nested /
    higher-priority encoder of a DIFFERENT precision can never override the user's
    quantization choice. Only when nothing matches do we fall back to the plain
    nested-default resolution.
    """
    eff_tq = app_attr("_normalize_text_quant", _normalize_text_quant)(str(text_quant or "auto"))
    if eff_tq == "auto" and text_int4:
        eff_tq = "int4"
    if eff_tq != "auto":
        return (
            _resolve_quant_text_encoder_cli(scan, eff_tq)
            or _resolve_default_nested_text_encoder(scan, models_dir)
        )
    return _resolve_default_nested_text_encoder(scan, models_dir)


def _resolve_effective_video_vae_cli(scan: dict[str, Any], models_dir: str) -> str:
    """Resolves --video-vae prioritizing video_vae_int8 (even top-level) before video_vae_fp16."""
    for cid in ("video_vae_int8", "video_vae_fp16"):
        if any(e.get("id") == cid and e.get("installed") for e in (scan.get("catalog") or [])):
            return _resolve_nested_catalog_vae(scan, cid, models_dir)
    return ""


def _resolve_effective_video_vae_decode_cli(
    scan: dict[str, Any],
    models_dir: str,
    vae_dec_quant: str = "auto",
) -> str:
    """Resolves --video-vae-decode; vae-video-dec=fp16 strictly selects video_vae_fp16 only."""
    vdq = (vae_dec_quant or "auto").strip().lower()
    if vdq == "fp16":
        if any(e.get("id") == "video_vae_fp16" and e.get("installed") for e in (scan.get("catalog") or [])):
            return _resolve_nested_catalog_vae(scan, "video_vae_fp16", models_dir)
        return ""
    return _resolve_effective_video_vae_cli(scan, models_dir)


def resolve_preview_cli_value(
    cfg: dict[str, Any] | None,
    scan: dict[str, Any] | None = None,
    tela_caps: dict[str, Any] | None = None,
    *,
    is_image: bool = False,
) -> str:
    """Resolves unified --preview CLI value across tela < 0.5.22 and >= 0.5.22."""
    norm_pm = app_attr("_normalize_preview_mode", _normalize_preview_mode)
    pm = norm_pm((cfg or {}).get("preview_mode"))
    if not (tela_caps and tela_caps.get("preview_taeh3")):
        return "off" if pm == "off" else "on"

    scan_dict = scan if isinstance(scan, dict) else {}
    has_tae = bool(scan_dict.get("has_preview_taeh3"))
    tae_path = str(scan_dict.get("preview_taeh3_path") or "").strip()
    tae_fallback = bool(scan_dict.get("preview_taeh3_from_fallback"))
    tae_base = tae_path.replace("\\", "/") if (has_tae and tae_fallback and tae_path) else "on"

    if pm == "off":
        return "off"
    if pm == "linear":
        return "linear"
    if pm == "taeh3_24":
        return tae_base if is_image else f"{tae_base}:fps=24"
    if pm == "taeh3_12":
        return tae_base if is_image else f"{tae_base}:fps=12"
    if has_tae:
        return tae_base if is_image else f"{tae_base}:fps=12"
    return "linear"


def resolve_dwd_adapter(
    models_dir: str,
    requested_dwd: str,
    gpu_cc: int = 0,
    *,
    extra_roots: list[Path] | None = None,
    tela_version: str = "",
) -> str:
    raw = (requested_dwd or "").strip()
    if not raw or raw.lower() == "none":
        return ""
    if raw.lower() == "auto_pih3":
        scan = app_attr("scan_models_directory", scan_models_directory)(
            Path(models_dir) if models_dir else None,
            gpu_cc=gpu_cc,
            extra_roots=extra_roots,
            tela_version=tela_version,
        )
        dwds = scan.get("available_dwd_adapters", [])
        return dwds[0]["filename"] if dwds else ""
    return raw


def _format_lora_spec(lora_file: str, strength: float, lora_mode: str, is_lowbit_ckpt: bool) -> str:
    s = max(0.0, min(2.0, float(strength if strength is not None else 1.0)))
    mode = (lora_mode or "auto").strip().lower()
    # Hard engine rule (tela.dll): pre-quantized NVFP4/INT4 checkpoints NEVER support :fold
    if is_lowbit_ckpt:
        return f"{lora_file}:{s:g}:branch"
    if mode == "branch":
        return f"{lora_file}:{s:g}:branch"
    if mode == "fold":
        return f"{lora_file}:{s:g}:fold"
    if mode == "ref":
        return f"{lora_file}:{s:g}:ref"
    return f"{lora_file}:{s:g}"


def _normalize_extra_loras(
    extra_loras: list[Any] | None = None,
    *,
    legacy_lora2: str = "",
    legacy_lora2_strength: float = 1.0,
    default_mode: str = "auto",
    primary_lora: str = "",
) -> list[dict[str, Any]]:
    """Normalize arbitrary-count additional LoRAs while folding legacy lora2 and deduplicating."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    prim_low = (primary_lora or "").strip().lower()
    if prim_low and prim_low not in ("none", "auto"):
        seen.add(prim_low)

    def _push(raw_item: Any, fallback_strength: float = 1.0) -> None:
        if isinstance(raw_item, dict):
            f = str(raw_item.get("file") or raw_item.get("lora") or raw_item.get("name") or "").strip()
            s_raw = raw_item.get("strength", fallback_strength)
            m_raw = str(raw_item.get("mode") or default_mode or "auto").strip().lower()
        elif isinstance(raw_item, str):
            f = raw_item.strip()
            s_raw = fallback_strength
            m_raw = (default_mode or "auto").strip().lower()
        else:
            return
        low = f.lower()
        if not f or low in ("none", "auto") or low in seen:
            return
        try:
            s_val = float(s_raw if s_raw is not None else fallback_strength)
        except (TypeError, ValueError):
            s_val = fallback_strength
        s_val = round(max(0.0, min(2.0, s_val)), 3)
        mode_val = m_raw if m_raw in ("auto", "branch", "fold", "ref") else "auto"
        seen.add(low)
        out.append({"file": f, "strength": s_val, "mode": mode_val})

    if legacy_lora2 and legacy_lora2.strip():
        _push(legacy_lora2, legacy_lora2_strength)
    if isinstance(extra_loras, list):
        for item in extra_loras:
            _push(item)
    return out


def _resolve_effective_sampler(
    sampler: str,
    lora_file: str,
    dwd_adapter: str = "",
    checkpoint: str = "",
    has_knots: bool = False,
) -> str:
    samp = (sampler or "auto").strip().lower()
    if samp in VALID_SAMPLERS:
        return samp
    lora_low = (lora_file or "none").strip().lower()
    lora_fam = infer_lora_family(lora_file)
    has_dwd = bool(dwd_adapter and dwd_adapter.strip().lower() not in ("", "none"))
    if has_dwd or lora_fam == "dwd":
        return "piflow"
    if lora_fam == "pika":
        return "lcm"
    if lora_fam in ("lightx2v", "pika_8step", "anyflow2"):
        return "euler"
    if has_knots:
        return "lcm" if "pika" in lora_low else "euler"
    if lora_low == "none":
        return "" if "image" in (checkpoint or "").lower() else "euler"
    return ""


def select_quant_and_lora_flags(
    checkpoint: str,
    lora_file: str,
    vram_total_gb: float,
    vram_policy: str,
    *,
    gpu_cc: int = 0,
    text_int4: bool = False,
    text_quant: str = "auto",
    gpu_limit: int = 0,
    dit_quant: str = "auto",
    attn_quant: str = "auto",
    vae_enc_quant: str = "auto",
    vae_dec_quant: str = "auto",
    cuda_graph: str = "auto",
    ref_vlm_drop: str = "auto",
    ref_cache: str = "off",
    remake_mode: str = "",  # "" | "viggle_swap" | "viggle_edit"
    pins_csv: str = "",
    keyframe_until: float = 0.9,
    lora_strength: float = 1.0,
    lora_mode: str = "auto",
    lora2_file: str = "",
    lora2_strength: float = 1.0,
    extra_loras: list[dict[str, Any]] | None = None,
    dwd_adapter: str = "",
    steps: int = 0,
    sampler: str = "auto",
    cfg: float = 1.0,
    shift: str = "",
    knots: str = "",
    spark_mode: str = "auto",
    spark_tau: float | None = None,
    spark_warmup: float | None = None,
    spark_min_rows: int | None = None,
    spark_topk: float | None = None,
    step_cache: str = "off",
    step_cache_thresh: float | None = None,
    text_encoder: str = "",
    is_video: bool = True,
    explicit_vram_budget: str = "",
    cli_lora_file: str = "",
    cli_lora2_file: str = "",
    cli_dwd_adapter: str = "",
    cli_text_encoder: str = "",
    cli_video_vae: str = "",
    cli_video_vae_decode: str | None = None,
    cli_audio_vae: str = "",
    skip_auto_vram_cap: bool = False,
    ram_budget_flags: list[str] | None = None,
    spark_reblock_reuse: str = "on",
    tela_caps: dict[str, Any] | None = None,
) -> list[str]:
    """Compiles verified Tela v0.4.x CLI flags (never emits deprecated v0.3 flags)."""
    flags: list[str] = []
    ckpt_low = checkpoint.lower()
    is_nvfp4 = "nvfp4" in ckpt_low
    is_int4 = "int4" in ckpt_low
    is_bf16 = "bf16" in ckpt_low
    is_lowbit = is_nvfp4 or is_int4

    # 1. DiT quantization (strict v0.4.x vocabulary: nvfp4|nvfp4a8|w4a8|int8|bf16)
    dq = (dit_quant or "auto").strip().lower()
    if dq in ("", "auto"):
        if is_nvfp4:
            dq = "nvfp4"
        elif is_int4:
            dq = "w4a8"
        elif is_bf16:
            dq = "bf16"
        else:
            dq = "int8"
    elif dq == "int4":
        dq = "w4a8"
    elif dq == "w4a4" and gpu_cc >= 90:
        dq = "nvfp4" if is_nvfp4 and gpu_cc >= 120 else "w4a8"
    flags += ["--quant", f"dit={dq}"]

    # 1b. Explicit model paths MUST come before `--quant vae-video-dec=...`:
    # h3/options.cpp resets video_vae_decode to the bare int8 filename when the quant
    # flag is parsed while no explicit --video-vae-decode was seen yet (and an
    # --video-vae-decode appearing AFTER `--quant vae-video-dec=int4` downgrades the
    # precision back to int8), so nested/custom VAE paths only survive if emitted first.
    eff_te = (cli_text_encoder or (text_encoder if text_encoder and text_encoder.strip() not in ("", "auto") else "")).strip()
    if eff_te:
        flags += ["--text-encoder", eff_te]
    vdq = (vae_dec_quant or "auto").strip().lower()
    if cli_video_vae:
        flags += ["--video-vae", cli_video_vae]
    eff_dec_cli = (
        str(cli_video_vae_decode).strip()
        if cli_video_vae_decode is not None
        else ("" if (vdq == "fp16" and "int8" in cli_video_vae.lower()) else cli_video_vae)
    )
    if eff_dec_cli:
        flags += ["--video-vae-decode", eff_dec_cli]
    if cli_audio_vae:
        flags += ["--audio-vae", cli_audio_vae]

    # 2. Video VAE quantization (v0.4.21..v0.5.22: vae-video-enc=int8|fp16, vae-video-dec=int8|int8:bf16|int4|fp16)
    veq = (vae_enc_quant or "auto").strip().lower()
    if veq == "fp16" or (veq == "auto" and vram_policy == "quality" and vram_total_gb >= 20.0):
        flags += ["--quant", "vae-video-enc=fp16"]
    elif veq == "int8":
        flags += ["--quant", "vae-video-enc=int8"]

    if vdq == "fp16" and (tela_caps is None or tela_caps.get("vae_video_dec_fp16")):
        flags += ["--quant", "vae-video-dec=fp16"]
    elif vdq == "int8:bf16":
        flags += ["--quant", "vae-video-dec=int8:bf16"]
    elif vdq == "int4" and 0 < gpu_cc < 90:
        flags += ["--quant", "vae-video-dec=int4"]
    else:
        flags += ["--quant", "vae-video-dec=int8"]

    # 3. Attention, Text Encoder, CUDA Graph, Ref VLM Drop & DnA Ref Cache (v0.4.9–v0.5.20)
    aq = (attn_quant or "auto").strip().lower()
    if aq == "fp4" and (gpu_cc == 0 or gpu_cc >= 120):
        flags += ["--quant", "attn=fp4"]
    elif aq == "fp8" and (gpu_cc == 0 or gpu_cc >= 89):
        flags += ["--quant", "attn=fp8"]
    elif aq == "int8":
        flags += ["--quant", "attn=int8"]

    eff_tq = app_attr("_normalize_text_quant", _normalize_text_quant)(text_quant)
    if eff_tq == "auto" and text_int4:
        eff_tq = "int4"
    if eff_tq != "auto":
        flags += ["--quant", f"text={eff_tq}"]

    lim = app_attr("_normalize_gpu_limit", _normalize_gpu_limit)(gpu_limit)
    if lim >= 10:
        flags += ["--gpu-limit", f"{lim}%"]

    cg = (cuda_graph or "auto").strip().lower()
    if cg in ("on", "off", "auto"):
        # tela's built-in default is `off` (plan.h) — emit `auto` explicitly so the
        # UI selection survives instead of silently behaving like `off`.
        flags += ["--cuda-graph", cg]

    rvd = (ref_vlm_drop or "auto").strip().lower()
    if rvd in ("on", "off"):
        flags += ["--ref-vlm-drop", rvd]

    rc_val = (ref_cache or "off").strip().lower()
    is_remake = remake_mode in ("viggle_swap", "viggle_edit")
    if is_video and rc_val and rc_val != "off":
        if rc_val in ("auto", "dna") or rc_val.startswith("dna:"):
            if not (is_remake and pins_csv and float(keyframe_until or 0.0) > 0.0):
                flags += ["--ref-cache", rc_val]

    if is_remake:
        flags += ["--remake", "on"]
        if pins_csv:
            ku = max(0.0, min(1.0, float(keyframe_until if keyframe_until is not None else 0.9)))
            flags += ["--pins", pins_csv, "--keyframe-until", f"{ku:g}"]

    flags += app_attr("compute_vram_budget_flags", compute_vram_budget_flags)(
        vram_total_gb,
        vram_policy,
        explicit_budget=explicit_vram_budget,
        skip_auto_cap=skip_auto_vram_cap,
    )
    if ram_budget_flags:
        flags += list(ram_budget_flags)

    # 4. Spark sparse attention (must be explicit because --checkpoint skips presets/default.txt!)
    sm = (spark_mode or "auto").strip().lower()
    if is_video:
        if sm == "off":
            flags += ["--spark", "off"]
        elif sm == "on" or (sm == "auto" and (is_remake or vram_policy != "quality")):
            flags += ["--spark", "on"]
            if spark_tau is not None and float(spark_tau) > 0:
                flags += ["--spark-tau", f"{float(spark_tau):g}"]
            if spark_warmup is not None and 0.0 <= float(spark_warmup) <= 1.0:
                flags += ["--spark-warmup", f"{float(spark_warmup):g}"]
            if spark_min_rows is not None and int(spark_min_rows) > 0:
                flags += ["--spark-min-rows", str(int(spark_min_rows))]
            if spark_topk is not None and 0.0 < float(spark_topk) <= 1.0:
                flags += ["--spark-topk", f"{float(spark_topk):g}"]
            if (spark_reblock_reuse or "on").strip().lower() == "off" and (
                tela_caps is None or tela_caps.get("spark_reblock_reuse")
            ):
                flags += ["--spark-reblock-reuse", "off"]
    elif sm == "on":
        flags += ["--spark", "on"]
    elif sm == "off":
        flags += ["--spark", "off"]

    # 5. Step cache (TeaCache / Taylor / Reuse / LiteCa)
    sc = (step_cache or "off").strip().lower()
    if is_video and not is_remake and sc in ("tea", "taylor", "reuse", "reuse+tea", "reuse+taylor", "liteca"):
        liteca_blocked = (
            sc == "liteca"
            and isinstance(tela_caps, dict)
            and "step_cache_liteca" in tela_caps
            and not tela_caps.get("step_cache_liteca")
        )
        if not liteca_blocked:
            flags += ["--step-cache", sc]
            if sc != "liteca" and step_cache_thresh is not None and float(step_cache_thresh) > 0:
                flags += ["--step-cache-thresh", f"{float(step_cache_thresh):g}"]

    # 6. LoRAs & optional pi-H3 DWD adapter (--checkpoint skips preset LoRAs, so omit redundant `--lora none`)
    lora_low = "none" if is_remake else (lora_file or "none").strip().lower()
    lora_fam = "none" if is_remake else infer_lora_family(lora_file)
    if not is_remake:
        if lora_file and lora_low not in ("none", ""):
            lora_spec_name = (cli_lora_file or lora_file).strip().replace("\\", "/")
            flags += ["--lora", _format_lora_spec(lora_spec_name, lora_strength, lora_mode, is_lowbit)]
        if extra_loras is not None:
            for ex in extra_loras:
                ex_file = str(ex.get("cli_file") or ex.get("file") or "").strip().replace("\\", "/")
                if not ex_file or ex_file.lower() in ("none", "auto"):
                    continue
                ex_str = float(ex.get("strength", 1.0) if ex.get("strength") is not None else 1.0)
                ex_mode_raw = str(ex.get("mode") or "auto").strip().lower()
                ex_mode = ex_mode_raw if ex_mode_raw in ("branch", "fold", "ref") else lora_mode
                flags += ["--lora", _format_lora_spec(ex_file, ex_str, ex_mode, is_lowbit)]
        elif lora2_file and lora2_file.strip().lower() not in ("none", ""):
            lora2_spec_name = (cli_lora2_file or lora2_file).strip().replace("\\", "/")
            flags += ["--lora", _format_lora_spec(lora2_spec_name, lora2_strength, lora_mode, is_lowbit)]

    has_dwd = (not is_remake) and bool(dwd_adapter and dwd_adapter.strip().lower() not in ("", "none"))
    if has_dwd:
        flags += ["--dwd-adapter", (cli_dwd_adapter or dwd_adapter).strip()]

    # 7. Sampler, CFG, Shift, Knots / Steps
    valid_knots = validate_knots_csv(knots)
    if is_remake:
        remake_knots = valid_knots or (VIGGLE_EDIT_KNOTS if remake_mode == "viggle_edit" else VIGGLE_SWAP_KNOTS)
        flags += ["--sampler", "euler", "--cfg", "1.0", "--knots", remake_knots]
        return flags
    samp = _resolve_effective_sampler(sampler, lora_file, dwd_adapter, checkpoint, bool(valid_knots))
    if samp in VALID_SAMPLERS:
        flags += ["--sampler", samp]

    eff_cfg = float(cfg) if cfg is not None else 1.0
    is_omni = _infer_is_fasth3_omni(checkpoint)
    is_baked_fast = _infer_is_baked_fast_ckpt(checkpoint)
    if eff_cfg > 1.0:
        flags += ["--cfg", f"{eff_cfg:g}"]
    elif samp in NATIVE_SAMPLERS or lora_low == "none" or lora_fam in ("lightx2v", "pika", "pika_8step", "anyflow2") or has_dwd or is_omni or is_baked_fast:
        flags += ["--cfg", "1.0"]

    eff_shift = (shift or "").strip()
    if not eff_shift and not valid_knots:
        if lora_fam == "lightx2v":
            eff_shift = "6/3"
        elif lora_fam == "anyflow2":
            eff_shift = "12/3"
        elif is_omni and lora_low == "none":
            eff_shift = "6/3"
    if eff_shift and "/" not in eff_shift:
        # `--shift` requires `video/audio` (two positive floats) — normalize a bare
        # scalar (e.g. ComfyUI single-float shift) to "X/3".
        try:
            scalar_shift = float(eff_shift)
        except ValueError:
            scalar_shift = 0.0
        if scalar_shift > 0 and math.isfinite(scalar_shift):
            eff_shift = f"{scalar_shift:g}/3"
    if eff_shift:
        flags += ["--shift", eff_shift]

    if valid_knots:
        flags += ["--knots", valid_knots]
    elif steps and int(steps) > 0:
        flags += ["--steps", str(int(steps))]
    else:
        if has_dwd or lora_fam == "dwd":
            flags += ["--steps", "4"]
        elif lora_fam == "anyflow2":
            flags += ["--steps", "4"]
        elif lora_fam == "pika":
            flags += ["--knots", PIKA_6STEP_KNOTS]
        elif lora_fam in ("lightx2v", "pika_8step"):
            flags += ["--steps", "4" if (lora_fam == "lightx2v" and "4step" in lora_low) else "8"]
        elif is_omni and lora_low == "none":
            flags += ["--steps", "8"]
        elif is_baked_fast and lora_low == "none":
            flags += ["--steps", str(_infer_baked_fast_default_steps(checkpoint))]
        elif lora_low == "none" and "image" not in ckpt_low:
            flags += ["--steps", "25"]

    return flags


def _parse_window_blend(raw: str) -> tuple[str, str]:
    """Validate `auto | average | pin[:carry] | warmup[:steps[:carry]]` for tela v0.5.1."""
    val = (raw or "auto").strip().lower()
    if not val:
        return "auto", ""
    parts = val.split(":")
    mode = parts[0]
    if mode in ("auto", "average"):
        if len(parts) > 1:
            return "auto", f"`--window-blend {mode}` 不接收额外冒号参数。"
        return mode, ""
    if mode == "pin":
        if len(parts) > 2:
            return "auto", "pin 模式格式应为 `pin` 或 `pin:<carry帧数|full|auto>`。"
        if len(parts) == 2 and parts[1]:
            c = parts[1]
            if c not in ("auto", "full"):
                if not c.isdigit() or int(c) < 5:
                    return "auto", "`pin:<carry>` 的 carry 帧数必须 >= 5（或填 auto / full）。"
        return val, ""
    if mode == "warmup":
        if len(parts) > 3:
            return "auto", "warmup 模式格式应为 `warmup[:steps[:carry]]`（例如 `warmup` 或 `warmup:4:5`）。"
        if len(parts) >= 2 and parts[1] and parts[1] != "auto":
            if not parts[1].isdigit() or int(parts[1]) < 1:
                return "auto", "`warmup:<steps>` 的顺序步数必须 >= 1（若需 0 步请改用 average）。"
        if len(parts) == 3 and parts[2] and parts[2] != "auto":
            if not parts[2].isdigit() or int(parts[2]) < 5:
                return "auto", "`warmup:<steps>:<carry>` 的 carry 帧数必须 >= 5（或留空）。"
        return val, ""
    return "auto", f"不支持的接缝融合策略：{raw}（可选 auto / average / pin / warmup）。"


def _build_mask_cli_spec(mask_path: str, *, invert: bool = False, grow: int = 0, feather: int = 0) -> str:
    mp = (mask_path or "").strip()
    if not mp:
        return ""
    spec = mp
    if invert:
        spec += ":invert"
    g = int(grow or 0)
    if g > 0:
        spec += f":grow={g}"
    f = int(feather or 0)
    if f > 0:
        spec += f":feather={f}"
    return spec


def _parse_refmod_entries(raw_items: list[Any], *, scan_refmods: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    meta_by_name: dict[str, dict[str, Any]] = {}
    for r in (scan_refmods or []):
        if not isinstance(r, dict):
            continue
        for key in (
            str(r.get("name") or ""),
            str(r.get("rel_stem") or ""),
            Path(str(r.get("filename") or "")).stem,
        ):
            k_low = key.strip().replace("\\", "/").lower()
            if k_low and k_low not in meta_by_name:
                meta_by_name[k_low] = r
    entries: list[dict[str, Any]] = []
    for item in raw_items or []:
        name = ""
        strength = 1.0
        copies = 1
        if isinstance(item, dict):
            name = str(item.get("name") or item.get("path") or "").strip()
            try:
                strength = float(item.get("strength") if item.get("strength") is not None else 1.0)
            except (TypeError, ValueError):
                strength = 1.0
            try:
                copies = int(item.get("copies") if item.get("copies") is not None else 1)
            except (TypeError, ValueError):
                copies = 1
        elif isinstance(item, str) and item.strip():
            raw_s = item.strip()
            tail_start = max(raw_s.rfind("/"), raw_s.rfind("\\")) + 1
            tail = raw_s[tail_start:]
            pieces = tail.split(":")
            name = raw_s[:tail_start] + pieces[0]
            if len(pieces) >= 2 and pieces[1]:
                try:
                    strength = float(pieces[1])
                except ValueError:
                    strength = 1.0
            if len(pieces) >= 3 and pieces[2]:
                try:
                    copies = int(pieces[2])
                except ValueError:
                    copies = 1
        name = name.strip()
        if not name or name.lower() in ("none", "off"):
            continue
        strength = max(0.0, min(1.0, strength))
        copies = max(1, min(10, copies))
        cli_name = name
        rel_key = name.replace("\\", "/").lower()
        if rel_key.endswith(".safetensors"):
            rel_key = rel_key[:-12]
        stem_low = Path(name).stem.lower()
        rm_info = meta_by_name.get(rel_key) or meta_by_name.get(stem_low, {})
        has_visual = bool(rm_info.get("has_visual", True))
        if rm_info:
            abs_p = str(rm_info.get("abs_path") or "").strip()
            if abs_p and (rm_info.get("from_fallback") or ("/" in str(rm_info.get("filename") or ""))):
                cli_name = abs_p.replace("\\", "/")
            elif rm_info.get("name"):
                cli_name = str(rm_info["name"])
        spec = cli_name
        if copies != 1:
            spec = f"{cli_name}:{strength:g}:{copies}"
        elif abs(strength - 1.0) > 1e-6:
            spec = f"{cli_name}:{strength:g}"
        entries.append({"name": name, "spec": spec, "has_visual": has_visual})
    return entries


def _normalize_shots_payload(
    raw_shots: list[dict[str, Any]],
    *,
    shots_follow_first: bool = True,
    scan_refmods: list[dict[str, Any]] | None = None,
    global_refmod_specs: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    normalized: list[dict[str, Any]] = []
    errors: list[str] = []
    first_cfg: float | None = None
    any_shot_refmod = False
    for idx, sh in enumerate(raw_shots or [], 1):
        if not isinstance(sh, dict):
            errors.append(f"第 {idx} 镜格式必须是对象。")
            continue
        prompt = str(sh.get("prompt") or "").strip()
        if not prompt:
            errors.append(f"第 {idx} 镜缺少提示词 prompt。")
            continue
        obj: dict[str, Any] = {"prompt": prompt}
        if str(sh.get("prompt_neg") or "").strip():
            obj["prompt_neg"] = str(sh.get("prompt_neg") or "").strip()
        if sh.get("frames") is not None and str(sh.get("frames")).strip():
            try:
                fval = int(sh.get("frames"))
            except (TypeError, ValueError):
                fval = 0
            if fval < 5:
                errors.append(f"第 {idx} 镜 frames 必须 >= 5。")
            else:
                obj["frames"] = fval
        else:
            try:
                sec = float(sh.get("seconds") if sh.get("seconds") is not None else 5.0)
            except (TypeError, ValueError):
                sec = 0.0
            if sec <= 0 or not math.isfinite(sec):
                errors.append(f"第 {idx} 镜时长 seconds 必须大于 0。")
            elif sec > 120.0:
                # render_spec.cpp: 'seconds' must be in (0, 120]
                errors.append(f"第 {idx} 镜时长 seconds 不能超过 120 秒（当前 {sec:g}s）。")
            else:
                obj["seconds"] = sec
        if sh.get("seed") is not None and str(sh.get("seed")).strip() != "":
            try:
                obj["seed"] = int(sh.get("seed"))
            except (TypeError, ValueError):
                errors.append(f"第 {idx} 镜种子 seed 格式无效。")
        if sh.get("cfg") is not None and str(sh.get("cfg")).strip() != "":
            try:
                cval = float(sh.get("cfg"))
                if not math.isfinite(cval):
                    raise ValueError("non-finite")
            except (TypeError, ValueError):
                errors.append(f"第 {idx} 镜 CFG 数值无效。")
                cval = None
            if cval is not None:
                if idx == 1:
                    first_cfg = cval
                obj["cfg"] = first_cfg if (shots_follow_first and first_cfg is not None) else cval
        elif shots_follow_first and idx > 1 and first_cfg is not None:
            obj["cfg"] = first_cfg
        if sh.get("chain") is not None:
            obj["chain"] = bool(sh.get("chain"))
        if str(sh.get("first_frame") or "").strip():
            obj["first_frame"] = str(sh.get("first_frame") or "").strip()
        if str(sh.get("last_frame") or "").strip():
            obj["last_frame"] = str(sh.get("last_frame") or "").strip()
        rm = sh.get("refmod") if sh.get("refmod") is not None else sh.get("refmods")
        if isinstance(rm, list):
            rms = [e["spec"] for e in _parse_refmod_entries(rm, scan_refmods=scan_refmods)]
            if rms:
                obj["refmod"] = rms
                any_shot_refmod = True
        elif isinstance(rm, str) and rm.strip().lower() in ("none", "off"):
            # Explicit per-shot reset (idempotent across re-normalization rounds).
            obj["refmod"] = "none"
            any_shot_refmod = True
        elif isinstance(rm, str) and rm.strip():
            rms = [
                e["spec"]
                for e in _parse_refmod_entries([x.strip() for x in rm.split(",") if x.strip()], scan_refmods=scan_refmods)
            ]
            if rms:
                obj["refmod"] = rms
                any_shot_refmod = True
        rf = sh.get("ref")
        if isinstance(rf, list):
            rfs = [str(x).strip() for x in rf if str(x).strip()]
            if rfs:
                obj["ref"] = rfs
        elif isinstance(rf, str) and rf.strip():
            obj["ref"] = rf.strip()
        # Preserve per-shot sampling overrides verbatim (each key is a valid per-shot
        # spec field in render_spec.cpp); shot-1 sampling already flows through
        # follow_first handling in compile_video_plan.
        for str_key in ("lora", "sampler", "knots"):
            str_v = sh.get(str_key)
            if str_v is not None and str(str_v).strip():
                obj[str_key] = str(str_v).strip()
        # `--shift` requires `video/audio` (two positive floats) — normalize a bare
        # scalar to "X/3" and reject invalid pairs instead of crashing h3/options.cpp.
        shift_raw = str(sh.get("shift") or "").strip() if sh.get("shift") is not None else ""
        if shift_raw:
            if "/" not in shift_raw:
                try:
                    shift_scalar = float(shift_raw)
                except ValueError:
                    shift_scalar = 0.0
                if shift_scalar > 0 and math.isfinite(shift_scalar):
                    obj["shift"] = f"{shift_scalar:g}/3"
                else:
                    errors.append(f"第 {idx} 镜 shift 数值无效。")
            else:
                shift_a_str, _, shift_b_str = shift_raw.partition("/")
                try:
                    shift_a = float(shift_a_str)
                    shift_b = float(shift_b_str)
                except ValueError:
                    shift_a = shift_b = 0.0
                if (
                    shift_a > 0
                    and shift_b > 0
                    and math.isfinite(shift_a)
                    and math.isfinite(shift_b)
                ):
                    obj["shift"] = shift_raw
                else:
                    errors.append(f"第 {idx} 镜 shift 数值无效。")
        if sh.get("steps") is not None and str(sh.get("steps")).strip() != "":
            try:
                steps_val = int(sh.get("steps"))
            except (TypeError, ValueError):
                steps_val = None
                errors.append(f"第 {idx} 镜 steps 数值无效。")
            if steps_val is not None:
                if steps_val < 1:
                    errors.append(f"第 {idx} 镜 steps 必须大于 0。")
                else:
                    obj["steps"] = steps_val
        normalized.append(obj)
    # render.cpp keeps engine option state across shots: once any shot sets a refmod,
    # later shots without one would silently inherit it. Reset explicitly (fall back
    # to the global refmod list when one is attached to the whole storyboard).
    if any_shot_refmod:
        fallback_specs = [str(s) for s in (global_refmod_specs or []) if str(s).strip()]
        for obj in normalized:
            if not obj.get("refmod"):
                obj["refmod"] = list(fallback_specs) if fallback_specs else "none"
    return normalized, errors


def _build_upscaler_cli_spec(
    *,
    upscaler: str,
    scale: float,
    quant: str,
    detail: float,
    interval: int,
    color_fix: str,
    batch_size: int,
    overlap: int,
    tile: int,
    tile_overlap: int,
    noise: float,
    seed: int,
    scan: dict[str, Any],
    models_dir: str,
    doc: dict[str, Any],
    conflicts: list[dict[str, Any]],
    is_standalone: bool = False,
) -> tuple[str, str]:
    """Builds validated `--upscaler` CLI spec for RelayVSR / SeedVR2 (chained or standalone)."""
    raw = (upscaler or "off").strip()
    low = raw.lower()
    if not raw or low in ("off", "none"):
        return "", ""
    compute_tela_capabilities = app_attr("compute_tela_capabilities", _default_compute_tela_capabilities)
    tela_ver = str(doc.get("tela_version") or "")
    caps = doc.get("tela_caps") if isinstance(doc.get("tela_caps"), dict) else compute_tela_capabilities(tela_ver, probe_cli=True)
    if not caps.get("upscaler"):
        _add_conflict(
            conflicts,
            cid="upscaler_requires_0519",
            layer="L0",
            severity="error",
            hard=True,
            message=f"内置超分 (`--upscaler` RelayVSR / SeedVR2) 需 tela main / v0.5.19+（当前为 tela {tela_ver or '未知'}），请先升级 bin/tela.exe。",
            fix_label="关闭超分" if not is_standalone else "",
            fix_patch={"upscaler": "off"} if not is_standalone else None,
        )

    is_relay = low in ("relayvsr", "relayvsr-x2", "relayvsr-x4") or "relayvsr" in low
    fam = "relayvsr" if is_relay else "seedvr2"
    sc_in = float(scale if scale and scale > 0 else 2.0)
    want_relay_x4 = is_relay and (
        "x4" in low or "_4x" in low or (low == "relayvsr" and abs(sc_in - 4.0) < 1e-3)
    )
    up_list = scan.get("available_upscalers") or []
    matched_entry: dict[str, Any] = {}
    for u in up_list:
        fn = str(u.get("filename") or "")
        if not fn:
            continue
        fn_low = fn.lower()
        if raw.lower() == fn_low or raw.lower() == Path(fn).name.lower():
            matched_entry = u
            break
    if matched_entry and str(matched_entry.get("family") or "").lower() == "relayvsr":
        if int(matched_entry.get("scale_factor") or 2) == 4 or "x4" in str(matched_entry.get("filename") or "").lower():
            want_relay_x4 = True
    if want_relay_x4 and not caps.get("relayvsr_x4"):
        _add_conflict(
            conflicts,
            cid="relayvsr_x4_requires_0520",
            layer="L0",
            severity="error",
            hard=True,
            message=f"RelayVSR ×4 超分权重需 tela v0.5.20+（当前为 tela {tela_ver or '未知'}），请先升级引擎或改用 RelayVSR ×2。",
            fix_label="改用 RelayVSR ×2",
            fix_patch={"upscaler": "off"} if not is_standalone else {"upscaler": "relayvsr-x2", "scale": 2.0},
        )
    if not matched_entry:
        # Prefer exact family+variant (e.g. relayvsr-x4 -> scale_factor 4, seedvr2-3b -> 3b, seedvr2-7b -> 7b).
        for u in up_list:
            ufam = str(u.get("family") or "").lower()
            uvar = str(u.get("variant") or "").lower()
            fn_low = str(u.get("filename") or "").lower()
            usc = int(u.get("scale_factor") or (4 if "x4" in fn_low else 2))
            if is_relay and ufam == "relayvsr":
                if want_relay_x4 and usc == 4:
                    matched_entry = u
                    break
                if (not want_relay_x4) and usc == 2:
                    matched_entry = u
                    break
            if low == "seedvr2-3b" and ufam == "seedvr2" and uvar == "3b":
                matched_entry = u
                break
            if low == "seedvr2-7b" and ufam == "seedvr2" and uvar == "7b":
                matched_entry = u
                break
        if not matched_entry and low == "seedvr2":
            for pref_var in ("3b", "7b", ""):
                for u in up_list:
                    ufam = str(u.get("family") or "").lower()
                    uvar = str(u.get("variant") or "").lower()
                    if ufam == "seedvr2" and (not pref_var or uvar == pref_var):
                        matched_entry = u
                        break
                if matched_entry:
                    break
        if not matched_entry and not is_relay:
            for u in up_list:
                fn_low = str(u.get("filename") or "").lower()
                if low != "seedvr2" and low in fn_low:
                    matched_entry = u
                    break

    if matched_entry:
        if matched_entry.get("from_fallback") or ("/" in str(matched_entry.get("filename") or "")):
            base_token = str(matched_entry.get("abs_path") or matched_entry["filename"]).replace("\\", "/")
        else:
            base_token = str(matched_entry["filename"]).replace("\\", "/")
    else:
        if want_relay_x4:
            base_token = "relayvsr-x4"
        elif low in ("relayvsr", "relayvsr-x2", "seedvr2", "seedvr2-3b", "seedvr2-7b"):
            base_token = low
        else:
            base_token = raw.replace("\\", "/")

    vae_cat_id = "relayvsr_x4_vae" if want_relay_x4 else ("relayvsr_x2_vae" if is_relay else "seedvr2_ema_vae")
    vae_nested = _resolve_nested_catalog_vae(scan, vae_cat_id, models_dir)
    matched_vae_entry = None
    want_vae_sc = 4 if want_relay_x4 else 2
    for ve in scan.get("available_upscaler_vaes") or []:
        if str(ve.get("family") or "").lower() != fam:
            continue
        if is_relay:
            ve_fn_low = str(ve.get("filename") or "").lower()
            ve_sc = int(ve.get("scale_factor") or (4 if "x4" in ve_fn_low else 2))
            if ve_sc != want_vae_sc:
                continue
        matched_vae_entry = ve
        if not vae_nested and ve.get("abs_path"):
            fname_v = str(ve.get("filename") or "")
            try:
                in_top_vae = bool(models_dir) and Path(str(ve["abs_path"])).parent.resolve() == (Path(models_dir) / "vae").resolve()
            except OSError:
                in_top_vae = "/" not in fname_v
            if not in_top_vae:
                vae_nested = str(ve["abs_path"])
        break

    has_up_ckpt = bool(matched_entry) or (bool(raw) and Path(raw).is_file())
    if caps.get("upscaler") and not has_up_ckpt:
        pkg_label = "RelayVSR ×4" if want_relay_x4 else ("RelayVSR ×2" if is_relay else ("SeedVR2 7B Sharp" if "7b" in low else "SeedVR2 3B"))
        _add_conflict(
            conflicts,
            cid="upscaler_ckpt_missing",
            layer="L1",
            severity="error",
            hard=True,
            message=f"未检测到 `{pkg_label}` 超分模型权重，请先在「模型管家」一键下载配套超分包。",
            fix_label="关闭超分" if not is_standalone else "",
            fix_patch={"upscaler": "off"} if not is_standalone else None,
        )
    elif caps.get("upscaler") and not matched_vae_entry and not vae_nested and not (scan or {}).get("remote"):
        vae_label = "RelayVSR ×4 Flash VAE" if want_relay_x4 else ("RelayVSR ×2 Flash VAE" if is_relay else "SeedVR2 3D EMA VAE")
        _add_conflict(
            conflicts,
            cid="upscaler_vae_missing",
            layer="L1",
            severity="error",
            hard=True,
            message=f"已检测到超分模型，但缺少配套 `{vae_label}`，请在「模型管家」补全对应 VAE。",
            fix_label="关闭超分" if not is_standalone else "",
            fix_patch={"upscaler": "off"} if not is_standalone else None,
        )

    parts = [base_token]

    sc = sc_in
    if is_relay:
        eff_relay_scale = 4.0 if want_relay_x4 else 2.0
        if (not want_relay_x4) and abs(sc - 2.0) > 1e-3:
            _add_conflict(
                conflicts,
                cid="relayvsr_scale_x2_only",
                layer="L3",
                severity="warn",
                hard=False,
                message="RelayVSR ×2 权重固定为 2× 放大，已自动对齐为 x2（若需 4× 请选用 RelayVSR ×4）。",
                fix_label="倍率对齐 2×",
                fix_patch={"scale": 2.0, "upscaler_scale": 2.0},
            )
        elif want_relay_x4 and abs(sc - 4.0) > 1e-3 and abs(sc - 2.0) > 1e-3:
            _add_conflict(
                conflicts,
                cid="relayvsr_scale_x4_only",
                layer="L3",
                severity="warn",
                hard=False,
                message="RelayVSR ×4 权重固定为 4× 放大，已自动对齐为 x4。",
                fix_label="倍率对齐 4×",
                fix_patch={"scale": 4.0, "upscaler_scale": 4.0},
            )
        sc = eff_relay_scale
    else:
        if sc <= 0.0 or sc > 8.0:
            _add_conflict(
                conflicts,
                cid="upscaler_scale_range",
                layer="L3",
                severity="error",
                hard=True,
                message="SeedVR2 超分倍率必须在 (0, 8] 范围内。",
                fix_label="设为 2×",
                fix_patch={"scale": 2.0, "upscaler_scale": 2.0},
            )
            sc = 2.0
        elif abs(sc - 2.0) > 1e-3:
            parts.append(f"x{sc:g}")

    q_low = (quant or "int8").strip().lower()
    if q_low == "bf16":
        no_bf16 = bool(matched_entry) and (
            str(matched_entry.get("precision") or "").lower() == "int8"
            or not matched_entry.get("supports_bf16_optout")
        )
        if not matched_entry and "int8" in str(base_token).lower():
            no_bf16 = True
        if no_bf16:
            _add_conflict(
                conflicts,
                cid="upscaler_prequant_no_bf16",
                layer="L3",
                severity="error",
                hard=True,
                message="预压制 INT8 超分权重不支持 `:quant=bf16` 回退。",
                fix_label="切回 INT8",
                fix_patch={"quant": "int8", "upscaler_quant": "int8"},
            )
        else:
            parts.append("quant=bf16")

    if vae_nested:
        parts.append(f"vae={vae_nested.replace(chr(92), '/')}")

    det = float(1.0 if detail is None else detail)
    if is_relay:
        det_clamped = max(0.0, min(1.0, det))
        if abs(det_clamped - 1.0) > 1e-3:
            parts.append(f"detail={det_clamped:g}")
        iv = int(interval if interval is not None else 15)
        if iv >= 1 and iv != 15:
            parts.append(f"interval={iv}")
    else:
        # SeedVR2 tela defaults (seedvr2/options.h): temporal_overlap=2,
        # tile_overlap=64, noise_scale=1.0, tile=0 (auto). Emit only deltas.
        cf = (color_fix or "lab").strip().lower()
        if cf in ("wavelet", "adain", "off"):
            parts.append(f"color-fix={cf}")
        if int(batch_size or 0) > 0:
            bval = max(1, int(batch_size))
            if (bval - 1) % 4 != 0:
                bval = ((bval - 1) // 4 + 1) * 4 + 1
            parts.append(f"batch={bval}")
        ov_val = int(overlap) if overlap is not None else 2
        if ov_val != 2:
            parts.append(f"overlap={max(0, ov_val)}")
        t_val = int(tile or 0)
        if t_val != 0:
            if t_val < 64 or (t_val % 16) != 0:
                snapped_tile = max(64, ((max(1, t_val) + 15) // 16) * 16)
                _add_conflict(
                    conflicts,
                    cid="upscaler_tile_snapped",
                    layer="L3",
                    severity="warn",
                    hard=False,
                    message=f"SeedVR2 空域分块 tile 必须为 0（自动）或 ≥64 且为 16 的倍数，已自动对齐为 {snapped_tile}。",
                    fix_label=f"tile 对齐 {snapped_tile}",
                    fix_patch=({"tile": snapped_tile, "upscaler_tile": snapped_tile} if not is_standalone else {"tile": snapped_tile}),
                )
                t_val = snapped_tile
            parts.append(f"tile={t_val}")
            tov_val = int(tile_overlap) if tile_overlap is not None else 64
            if tov_val < 0 or (tov_val % 8) != 0:
                snapped_tov = max(0, (tov_val // 8) * 8)
                _add_conflict(
                    conflicts,
                    cid="upscaler_tile_overlap_snapped",
                    layer="L3",
                    severity="warn",
                    hard=False,
                    message=f"SeedVR2 分块重叠 tile-overlap 必须为 ≥0 且为 8 的倍数，已自动对齐为 {snapped_tov}。",
                    fix_label=f"tile-overlap 对齐 {snapped_tov}",
                    fix_patch={"tile_overlap": snapped_tov},
                )
                tov_val = snapped_tov
            parts.append(f"tile-overlap={tov_val}")
        ns_val = float(noise if noise is not None else 1.0)
        if abs(ns_val - 1.0) > 1e-3:
            parts.append(f"noise={max(0.0, min(2.0, ns_val)):g}")

    if is_standalone and not is_relay and int(seed if seed is not None else -1) >= 0:
        parts.append(f"seed={int(seed)}")

    return ":".join(parts), fam


def _has_audio_slice_suffix(audio_arg: str) -> bool:
    """Checks if `--audio` spec ends in `:START-END` range (rejected by `--latent-upscaler`)."""
    val = (audio_arg or "").strip()
    if not val or val.lower() in ("none", "generate", "forced"):
        return False
    return bool(re.search(r":[0-9]+(?:\.[0-9]+)?-[0-9]+(?:\.[0-9]+)?$", val))


def _infer_default_total_steps(
    effective_ckpt: str,
    effective_lora: str,
    sampler: str = "auto",
    lora_family: str = "",
    *,
    is_remake: bool = False,
) -> int:
    """Infers expected total diffusion step count for auto-aligning SelfLift `S1+S2`."""
    if is_remake:
        return 6
    ck_low = (effective_ckpt or "").lower()
    lr_low = (effective_lora or "").lower()
    sp_low = (sampler or "").lower()
    fam = (lora_family or "").lower()
    if "anyflow2" in lr_low or fam == "anyflow2" or sp_low == "piflow" or "dwd" in lr_low:
        return 4
    if "lightx2v" in lr_low or fam == "lightx2v" or "fasth3" in ck_low:
        return 4 if "4step" in lr_low else 8
    if "pika" in lr_low or fam == "pika" or "ref2va" in lr_low:
        return 6
    if lr_low in ("", "none"):
        return _infer_baked_fast_default_steps(effective_ckpt) if _infer_is_baked_fast_ckpt(effective_ckpt) else 25
    return 0


def _auto_split_latent_steps(total_steps: int) -> tuple[int, int]:
    """Allocates high-noise low-res (`S1`) and low-noise high-res (`S2`) steps cleanly."""
    t = int(total_steps or 0)
    if t < 2:
        return 2, 1
    preset_splits = {
        2: (1, 1),
        3: (2, 1),
        4: (3, 1),
        5: (3, 2),
        6: (4, 2),
        8: (6, 2),
        15: (10, 5),
        25: (17, 8),
    }
    if t in preset_splits:
        return preset_splits[t]
    s2 = max(1, int(round(t * 0.3)))
    s1 = max(1, t - s2)
    return s1, s2


def _compute_pipeline_stage_sizes(
    base_size: str,
    *,
    latent_upscaler_spec: str = "",
    latent_scale: float = 2.0,
    upscaler_spec: str = "",
    upscaler_scale: float = 2.0,
    upscaler_family: str = "",
) -> dict[str, Any]:
    """Computes `base -> stage2 (latent) -> final (pixel)` resolutions in strict execution order."""
    m = re.match(r"^(\d+)x(\d+)$", str(base_size or "").strip(), re.IGNORECASE)
    if not m:
        return StageSizeChain(
            base_size=base_size,
            stage2_size=base_size,
            final_size=base_size,
            final_w=0,
            final_h=0,
        ).to_dict()
    bw, bh = int(m.group(1)), int(m.group(2))
    s2w, s2h = bw, bh
    if latent_upscaler_spec:
        m_lsz = re.search(r":size=(\d+)x(\d+)", latent_upscaler_spec, re.I)
        if m_lsz:
            s2w, s2h = int(m_lsz.group(1)), int(m_lsz.group(2))
        else:
            lsc = max(1.0, float(latent_scale or 2.0))
            s2w = max(1, int(round(bw * lsc)))
            s2h = max(1, int(round(bh * lsc)))
    stage2_size = f"{s2w}x{s2h}"

    fw, fh = s2w, s2h
    if upscaler_spec:
        is_relay = upscaler_family == "relayvsr" or "relayvsr" in upscaler_spec.lower()
        is_relay_x4 = is_relay and (
            "x4" in upscaler_spec.lower()
            or "_4x" in upscaler_spec.lower()
            or abs(float(upscaler_scale or 2.0) - 4.0) < 1e-3
        )
        psc = (4.0 if is_relay_x4 else 2.0) if is_relay else max(0.5, float(upscaler_scale or 2.0))
        fw = max(1, int(round(s2w * psc)))
        fh = max(1, int(round(s2h * psc)))
    final_size = f"{fw}x{fh}"
    return StageSizeChain(
        base_size=base_size,
        stage2_size=stage2_size,
        final_size=final_size,
        final_w=fw,
        final_h=fh,
    ).to_dict()


def _build_latent_upscaler_cli_spec(
    *,
    latent_upscaler: str,
    mode: str,
    s1: int,
    s2: int,
    split_sigma: float | None,
    denoise: float,
    scale: float,
    size: str,
    scan: dict[str, Any],
    doc: dict[str, Any],
    conflicts: list[dict[str, Any]],
    submode: str = "standard",
    eff_steps: int = 0,
    valid_knots: str = "",
    default_total_steps: int = 0,
    has_dwd: bool = False,
    has_pixel_upscaler: bool = False,
    is_remake: bool = False,
    denoise_val: float = 1.0,
    audio_arg: str = "",
    use_window: bool = False,
    tela_caps: dict[str, Any] | None = None,
    steps: int = 0,
    mounted_loras: list[str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Builds validated `--latent-upscaler` CLI spec (`split`, `refine`, `upscale_only`, or TaoMate-RefVSR)."""
    raw = (latent_upscaler or "off").strip()
    low = raw.lower()
    if not raw or low in ("off", "none"):
        return "", {
            "scale": 1.0,
            "size": "",
            "mode": "split",
            "s1": 0,
            "s2": 0,
            "refine_base_steps": 0,
            "refine_stage2_steps": 0,
            "is_taomate_refvsr": False,
            "steps": 0,
        }

    compute_tela_capabilities = app_attr("compute_tela_capabilities", _default_compute_tela_capabilities)
    tela_ver = str(doc.get("tela_version") or "")
    caps = tela_caps if isinstance(tela_caps, dict) else (doc.get("tela_caps") if isinstance(doc.get("tela_caps"), dict) else compute_tela_capabilities(tela_ver, probe_cli=True))
    if not caps.get("latent_upscaler"):
        _add_conflict(
            conflicts,
            cid="latent_upscaler_requires_0520",
            layer="L0",
            severity="error",
            hard=True,
            message=f"H3 二段潜空间超分 (`--latent-upscaler`) 需 tela v0.5.20+（当前为 tela {tela_ver or '未知'}）。",
            fix_label="关闭潜空间超分",
            fix_patch={"latent_upscaler": "off"},
        )

    lu_list = scan.get("available_latent_upscalers") or []
    matched: dict[str, Any] = {}
    want_taomate = low in ("taomate", "taomate_refvsr", "taomate-refvsr", "refvsr")
    want_lms = low in ("lms_v01", "lms-v01", "lms")
    want_3dconv = low in ("3d_conv_v1", "3dconv_v1", "3d-conv-v1")
    for u in lu_list:
        fn = str(u.get("filename") or "")
        if not fn:
            continue
        if low == fn.lower() or low == Path(fn).name.lower():
            matched = u
            break
    if not matched and want_taomate:
        for u in lu_list:
            fn_low = str(u.get("filename") or "").lower()
            if (
                str(u.get("variant") or "").lower() == "taomate_refvsr"
                or "taomate" in fn_low
                or "refvsr" in fn_low
                or Path(fn_low).name == "upsampler.safetensors"
            ):
                matched = u
                break
    elif not matched and want_lms:
        for u in lu_list:
            if str(u.get("variant") or "").lower() == "lms_v01" or "lms" in str(u.get("filename") or "").lower():
                matched = u
                break
    elif not matched and want_3dconv:
        for u in lu_list:
            fn_low = str(u.get("filename") or "").lower()
            var_low = str(u.get("variant") or "").lower()
            if var_low == "3d_conv_v1" or (
                var_low != "taomate_refvsr"
                and "lms" not in fn_low
                and "taomate" not in fn_low
                and "refvsr" not in fn_low
                and Path(fn_low).name != "upsampler.safetensors"
            ):
                matched = u
                break
    elif not matched and low in ("auto", "default", "3dconv", "3d-conv") and lu_list:
        matched = lu_list[0]
    if matched:
        if matched.get("from_fallback") or ("/" in str(matched.get("filename") or "")):
            base_tok = str(matched.get("abs_path") or matched["filename"]).replace("\\", "/")
        else:
            base_tok = str(matched["filename"]).replace("\\", "/")
    else:
        base_tok = raw.replace("\\", "/")
        if caps.get("latent_upscaler") and not Path(raw).is_file():
            if want_taomate:
                miss_msg = "未检测到 TaoMate-RefVSR 2K 潜空间放大器权重，请在「模型管家」下载（`models/latent_upscale_models/taomate_refvsr_upsampler.safetensors`）。"
            elif want_lms:
                miss_msg = "未检测到 H3 LMS v0.1 锐度潜空间二采模型，请在「模型管家」下载对应权重（`models/latent_upscale_models/`）。"
            elif want_3dconv:
                miss_msg = "未检测到 H3 3D-Conv v1 潜空间二采模型，请在「模型管家」下载对应权重（`models/latent_upscale_models/`）。"
            else:
                miss_msg = "未检测到 H3 3D-Conv Latent Upscaler 模型，请在「模型管家」下载对应权重（`models/latent_upscale_models/`）。"
            _add_conflict(
                conflicts,
                cid="latent_upscaler_ckpt_missing",
                layer="L1",
                severity="error",
                hard=True,
                message=miss_msg,
                fix_label="关闭潜空间超分",
                fix_patch={"latent_upscaler": "off"},
            )

    base_name_low = Path(base_tok).name.lower()
    is_taomate_refvsr = bool(
        want_taomate
        or "taomate" in base_tok.lower()
        or "refvsr" in base_tok.lower()
        or base_name_low == "upsampler.safetensors"
        or str(matched.get("variant") or "").strip().lower() == "taomate_refvsr"
    )
    if is_taomate_refvsr:
        if "taomate_refvsr" in caps:
            taomate_ok = bool(caps.get("taomate_refvsr"))
        else:
            taomate_ok = bool(compute_tela_capabilities(tela_ver, probe_cli=True).get("taomate_refvsr"))
        if not taomate_ok:
            _add_conflict(
                conflicts,
                cid="taomate_requires_0524",
                layer="L0",
                severity="error",
                hard=True,
                message=f"TaoMate-RefVSR 2K 潜空间放大器需 tela v0.5.24+（当前本机为 tela {tela_ver or '未知'}）。",
                fix_label="关闭潜空间超分",
                fix_patch={"latent_upscaler": "off"},
            )
        has_adapter = False
        for lr in mounted_loras or []:
            l_low = str(lr or "").strip().lower().replace("\\", "/")
            if not l_low or l_low in ("none", "auto"):
                continue
            if (
                "taomate" in l_low
                or "refvsr" in l_low
                or Path(l_low).name == "adapter.safetensors"
                or ("adapter" in l_low and "dwd" not in l_low and "pi_h3" not in l_low and "pih3" not in l_low)
            ):
                has_adapter = True
                break
        if not has_adapter:
            _add_conflict(
                conflicts,
                cid="taomate_adapter_missing",
                layer="L3",
                severity="warn",
                hard=False,
                message="已选用 TaoMate-RefVSR 潜空间放大器，但当前未挂载配套 RefVSR Adapter LoRA（`taomate_refvsr_adapter.safetensors` / `adapter.safetensors`），2K 细节还原与一致性会明显减弱。",
            )

    if is_remake:
        _add_conflict(
            conflicts,
            cid="latent_upscaler_remake_mutex",
            layer="L3",
            severity="error",
            hard=True,
            message="`--latent-upscaler` 暂不支持 Viggle `--remake` 换人引擎。",
            fix_label="关闭潜空间超分",
            fix_patch={"latent_upscaler": "off"},
        )
    if submode == "shots" and not caps.get("shots_upscaler_fixed"):
        _add_conflict(
            conflicts,
            cid="latent_upscaler_shots_mutex",
            layer="L3",
            severity="error",
            hard=True,
            message="`--latent-upscaler` 在故事板连拍 (`--shots`) 下需 tela v0.5.20+。",
            fix_label="关闭潜空间超分",
            fix_patch={"latent_upscaler": "off"},
        )
    if _has_audio_slice_suffix(audio_arg):
        _add_conflict(
            conflicts,
            cid="latent_upscaler_audio_slice_mutex",
            layer="L3",
            severity="error",
            hard=True,
            message="`--latent-upscaler` 与分段裁切音轨 (`--audio ...:START-END`) 互斥。",
            fix_label="切为 AI 生成音频",
            fix_patch={"audio_mode": "generate"},
        )

    lu_mode = (mode or "split").strip().lower()
    if lu_mode == "denoise":
        lu_mode = "refine"
    if lu_mode not in ("split", "refine", "upscale_only"):
        lu_mode = "split"
    if lu_mode == "split" and use_window and not is_taomate_refvsr:
        _add_conflict(
            conflicts,
            cid="latent_upscaler_split_window_mutex",
            layer="L3",
            severity="error",
            hard=True,
            message="split（换模型二采）内部依赖 --stop-after-step，底层禁止与长视频分窗滑窗（--window-frames）同时使用；请改用 refine（同模型二采）或关闭分窗单次直出。",
            fix_label="切换 refine（同模型二采）",
            fix_patch={"latent_upscaler_mode": "refine"},
        )
    parts = [base_tok]
    v_s1 = 0
    v_s2 = 0
    refine_base_steps = 0
    refine_stage2_steps = 0
    lu_steps_val = int(steps or 0)
    if is_taomate_refvsr:
        raw_dn = float(denoise if denoise is not None else 0.45)
        if not (0.0 < raw_dn <= 1.0):
            _add_conflict(
                conflicts,
                cid="latent_upscaler_invalid_denoise",
                layer="L3",
                severity="error",
                hard=True,
                message="后段潜空间精修强度 `denoise` 必须在 (0, 1] 范围内（建议 0.35~0.55）。",
                fix_label="设为 0.45",
                fix_patch={"latent_upscaler_denoise": 0.45},
            )
            raw_dn = 0.45
        if lu_mode == "refine" or (lu_mode != "upscale_only" and denoise is not None and abs(raw_dn - 0.45) > 1e-4):
            parts.append(f"denoise={raw_dn:g}")
        if lu_steps_val in (1, 2):
            parts.append(f"steps={lu_steps_val}")
    elif lu_mode == "split":
        raw_s1 = int(s1 if s1 is not None else 0)
        raw_s2 = int(s2 if s2 is not None else 0)
        k_steps = (len(valid_knots.split(",")) - 1) if valid_knots else 0
        inferred_total = k_steps if k_steps >= 2 else (int(eff_steps) if eff_steps and int(eff_steps) >= 2 else int(default_total_steps or 0))
        if raw_s1 < 0 or raw_s2 < 0 or ((raw_s1 == 0) != (raw_s2 == 0) and inferred_total < 2):
            _add_conflict(
                conflicts,
                cid="latent_upscaler_invalid_steps",
                layer="L3",
                severity="error",
                hard=True,
                message="潜空间 Split 模式的一段步数 S1 与二段步数 S2 必须均为正整数，或双留空以自动对齐步数。",
                fix_label="恢复自动步数对齐",
                fix_patch={"latent_upscaler_s1": 0, "latent_upscaler_s2": 0},
            )
            v_s1, v_s2 = _auto_split_latent_steps(inferred_total)
        elif raw_s1 == 0 and raw_s2 == 0:
            v_s1, v_s2 = _auto_split_latent_steps(inferred_total)
        elif raw_s1 == 0:
            v_s2 = raw_s2
            v_s1 = max(1, inferred_total - v_s2)
        elif raw_s2 == 0:
            v_s1 = raw_s1
            v_s2 = max(1, inferred_total - v_s1)
        else:
            v_s1, v_s2 = raw_s1, raw_s2
        if submode == "inpaint" and float(denoise_val if denoise_val is not None else 1.0) < 1.0 - 1e-4:
            _add_conflict(
                conflicts,
                cid="latent_upscaler_split_denoise_mutex",
                layer="L3",
                severity="error",
                hard=True,
                message="潜空间 Split 模式要求 `--denoise` 为 1.0（局部重绘请改用先整段后精修 `refine` 模式）。",
                fix_label="切换先全生成后精修",
                fix_patch={"latent_upscaler_mode": "refine"},
            )
        total_split = v_s1 + v_s2
        if raw_s1 > 0 and raw_s2 > 0:
            if valid_knots:
                if k_steps != total_split:
                    _add_conflict(
                        conflicts,
                        cid="latent_upscaler_split_steps_mismatch",
                        layer="L3",
                        severity="error",
                        hard=True,
                        message=f"潜空间 Split ({v_s1}+{v_s2}={total_split} 步) 与当前自定义 Sigmas ({k_steps} 步) 步数不一致；Split 模式需清零 Sigmas 或将节点数对齐为 {total_split}+1。",
                        fix_label="清空 Sigmas 自动调度",
                        fix_patch={"knots": "", "steps": 0},
                    )
            elif eff_steps and int(eff_steps) > 0 and int(eff_steps) != total_split:
                _add_conflict(
                    conflicts,
                    cid="latent_upscaler_split_steps_mismatch",
                    layer="L3",
                    severity="error",
                    hard=True,
                    message=f"潜空间 Split 步数 S1+S2 ({v_s1}+{v_s2}={total_split}) 与采样步数 (`--steps {int(eff_steps)}`) 不一致。",
                    fix_label=f"步数设为 {total_split}",
                    fix_patch={"steps": total_split},
                )
        parts.append(f"{v_s1}+{v_s2}")
        if split_sigma is not None:
            ss = float(split_sigma)
            if not (0.0 < ss < 1.0):
                _add_conflict(
                    conflicts,
                    cid="latent_upscaler_invalid_split_sigma",
                    layer="L3",
                    severity="error",
                    hard=True,
                    message="Split 分界噪声 `split=<sigma>` 必须在 (0, 1) 范围内。",
                    fix_label="清空手动阈值",
                    fix_patch={"latent_upscaler_split_sigma": None},
                )
            else:
                parts.append(f"split={ss:g}")
    elif lu_mode == "refine":
        dn = float(denoise if denoise is not None else 0.45)
        if not (0.0 < dn <= 1.0):
            _add_conflict(
                conflicts,
                cid="latent_upscaler_invalid_denoise",
                layer="L3",
                severity="error",
                hard=True,
                message="后段潜空间精修强度 `denoise` 必须在 (0, 1] 范围内（建议 0.35~0.55）。",
                fix_label="设为 0.45",
                fix_patch={"latent_upscaler_denoise": 0.45},
            )
            dn = 0.45
        k_steps_ref = (len(valid_knots.split(",")) - 1) if valid_knots else 0
        refine_base_steps = (
            k_steps_ref
            if k_steps_ref >= 1
            else (int(eff_steps) if eff_steps and int(eff_steps) > 0 else max(1, int(default_total_steps or 8)))
        )
        refine_stage2_steps = max(min(refine_base_steps, 4), math.ceil(refine_base_steps * dn))
        parts.append(f"denoise={dn:g}")
    else:
        # upscale_only mode: no :<S1>+<S2> and no :denoise=; upstream rejects --dwd-adapter here
        if has_dwd:
            _add_conflict(
                conflicts,
                cid="latent_upscaler_upscale_only_dwd_mutex",
                layer="L3",
                severity="error",
                hard=True,
                message="纯潜空间直放 (`upscale_only` 模式) 与 pi-H3 DWD 适配器互斥，请改用 Split 模式或关闭 DWD。",
                fix_label="切回 Split 模式",
                fix_patch={"latent_upscaler_mode": "split"},
            )

    sz_raw = (size or "").strip().lower()
    sc_val = float(scale if scale and scale > 0 else 2.0)
    if sz_raw:
        m_sz = re.fullmatch(r"(\d+)x(\d+)", sz_raw)
        sz_w = int(m_sz.group(1)) if m_sz else 0
        sz_h = int(m_sz.group(2)) if m_sz else 0
        if not m_sz or sz_w <= 0 or sz_h <= 0 or (sz_w % 32) != 0 or (sz_h % 32) != 0:
            _add_conflict(
                conflicts,
                cid="latent_upscaler_invalid_size",
                layer="L3",
                severity="error",
                hard=True,
                message=f"潜空间超分目标分辨率 `{sz_raw}` 无效，宽高必须为正整数且均为 32 的倍数（示例 `1920x1088`）。",
                fix_label="改用 2× 倍率",
                fix_patch={"latent_upscaler_size": ""},
            )
        else:
            parts.append(f"size={sz_raw}")
    else:
        if sc_val <= 1.0 or sc_val > 4.0:
            _add_conflict(
                conflicts,
                cid="latent_upscaler_invalid_scale",
                layer="L3",
                severity="error",
                hard=True,
                message="潜空间超分倍率必须在 (1, 4] 范围内（常用 2×）。",
                fix_label="设为 2×",
                fix_patch={"latent_upscaler_scale": 2.0},
            )
            sc_val = 2.0
            if is_taomate_refvsr:
                parts.append(f"x{sc_val:g}")
        elif is_taomate_refvsr or abs(sc_val - 2.0) > 1e-3:
            parts.append(f"x{sc_val:g}")

    return ":".join(parts), {
        "scale": sc_val,
        "size": sz_raw,
        "mode": lu_mode,
        "s1": v_s1,
        "s2": v_s2,
        "refine_base_steps": refine_base_steps,
        "refine_stage2_steps": refine_stage2_steps,
        "is_taomate_refvsr": is_taomate_refvsr,
        "steps": lu_steps_val if is_taomate_refvsr and lu_steps_val in (1, 2) else 0,
    }


def _build_controlnet_cli_args(
    *,
    controlnet: str,
    control_media: str,
    strength: float,
    start: float,
    end: float,
    scan: dict[str, Any],
    doc: dict[str, Any],
    conflicts: list[dict[str, Any]],
    is_preview: bool,
    effective_ckpt: str,
    dit_quant: str,
    lora_mode: str,
    extra_loras: list[dict[str, Any]] | None,
    step_cache: str,
    ref_cache: str,
    eff_ref_tokens: str,
    use_window: bool,
    submode: str,
    is_remake: bool,
) -> tuple[str, str]:
    """Builds validated `--controlnet` + `--control` args for MiniMax-H3 Fun ControlNet (tela v0.5.20+)."""
    cn_raw = (controlnet or "off").strip()
    cn_low = cn_raw.lower()
    media_raw = (control_media or "").strip()
    if cn_low in ("", "off", "none") and not media_raw:
        return "", ""

    compute_tela_capabilities = app_attr("compute_tela_capabilities", _default_compute_tela_capabilities)
    tela_ver = str(doc.get("tela_version") or "")
    caps = doc.get("tela_caps") if isinstance(doc.get("tela_caps"), dict) else compute_tela_capabilities(tela_ver, probe_cli=True)
    if not caps.get("controlnet"):
        _add_conflict(
            conflicts,
            cid="controlnet_requires_0520",
            layer="L0",
            severity="error",
            hard=True,
            message=f"H3 结构控制 (`--controlnet` + `--control`) 需 tela v0.5.20+（当前为 tela {tela_ver or '未知'}）。",
            fix_label="关闭 ControlNet",
            fix_patch={"controlnet": "off", "control_media": ""},
        )

    cn_list = scan.get("available_controlnets") or []
    matched: dict[str, Any] = {}
    if cn_low not in ("", "off", "none", "auto", "default", "union", "union-v2"):
        for c in cn_list:
            fn = str(c.get("filename") or "")
            if fn and (cn_low == fn.lower() or cn_low == Path(fn).name.lower()):
                matched = c
                break
    elif cn_list:
        ranked = sorted(
            cn_list,
            key=lambda x: (
                0 if x.get("compatible", True) else 1,
                0 if str(x.get("variant") or "") == "union_v2" else 1,
                0 if str(x.get("precision") or "") == "int8" else 1,
            ),
        )
        matched = ranked[0]

    if matched:
        if matched.get("compatible") is False:
            _add_conflict(
                conflicts,
                cid="controlnet_incompatible_ckpt",
                layer="L0",
                severity="error",
                hard=True,
                message=f"ControlNet 权重 `{matched.get('filename')}` 缺少官方 `adaln_basis` / 裁剪结构，不支持当前 H3 管线。",
                fix_label="关闭 ControlNet",
                fix_patch={"controlnet": "off", "control_media": ""},
            )
        if matched.get("from_fallback") or ("/" in str(matched.get("filename") or "")):
            cn_tok = str(matched.get("abs_path") or matched["filename"]).replace("\\", "/")
        else:
            cn_tok = str(matched["filename"]).replace("\\", "/")
    else:
        cn_tok = "" if cn_low in ("", "off", "none", "auto", "default", "union", "union-v2") else cn_raw.replace("\\", "/")
        if caps.get("controlnet") and not (cn_tok and Path(cn_tok).is_file()):
            _add_conflict(
                conflicts,
                cid="controlnet_ckpt_missing",
                layer="L1",
                severity="error",
                hard=True,
                message="未检测到 H3 Fun ControlNet-Union v2 权重（`models/model_patches/`），请先在「模型管家」下载。",
                fix_label="关闭 ControlNet",
                fix_patch={"controlnet": "off"},
            )
        if not cn_tok:
            cn_tok = "auto"

    if not media_raw and not is_preview:
        _add_conflict(
            conflicts,
            cid="controlnet_media_missing",
            layer="L1",
            severity="error",
            hard=True,
            message="已启用 ControlNet，但未上传骨骼/深度/Canny 控制参考媒体 (`--control`)。",
        )

    ckpt_prec = infer_ckpt_precision(effective_ckpt)
    dq = (dit_quant or "auto").strip().lower()
    if ckpt_prec in ("int4", "nvfp4", "nvfp4a8") or dq in ("int4", "w4a4", "w4a8", "nvfp4", "nvfp4a8"):
        _add_conflict(
            conflicts,
            cid="controlnet_dit_precision_incompatible",
            layer="L2",
            severity="error",
            hard=True,
            message=f"H3 ControlNet 目前仅支持 INT8 / BF16 底座（当前主模型/量化为 `{dq if dq != 'auto' else ckpt_prec}`，不支持 INT4/NVFP4）。",
            fix_label="自动选 INT8 底座",
            fix_patch={"checkpoint": "auto", "dit_quant": "auto"},
        )

    if is_remake:
        _add_conflict(
            conflicts,
            cid="controlnet_remake_mutex",
            layer="L3",
            severity="error",
            hard=True,
            message="ControlNet 不支持 Viggle `--remake` 模式，请切回 Ref2VA / H3 引擎。",
            fix_label="关闭 ControlNet",
            fix_patch={"controlnet": "off", "control_media": ""},
        )
    if submode == "inpaint":
        _add_conflict(
            conflicts,
            cid="controlnet_inpaint_mutex",
            layer="L3",
            severity="error",
            hard=True,
            message="ControlNet 与局部重绘 (`--canvas`/`--mask`/`--facefix`) 引擎级互斥。",
            fix_label="关闭 ControlNet",
            fix_patch={"controlnet": "off", "control_media": ""},
        )
    if use_window:
        _add_conflict(
            conflicts,
            cid="controlnet_window_mutex",
            layer="L4",
            severity="error",
            hard=True,
            message="ControlNet 暂不支持长视频分窗 (MultiDiffusion)，请将时长/分辨率控制在单次直出范围，或关闭分窗。",
            fix_label="关闭分窗 (单次直出)",
            fix_patch={"window_mode": "off"},
        )
    if (step_cache or "off").strip().lower() != "off":
        _add_conflict(
            conflicts,
            cid="controlnet_step_cache_mutex",
            layer="L3",
            severity="error",
            hard=True,
            message="ControlNet 与步间缓存 (`--step-cache`) 互斥，请关闭步间缓存。",
            fix_label="关闭步间缓存",
            fix_patch={"step_cache": "off"},
        )
    if (ref_cache or "off").strip().lower() != "off":
        _add_conflict(
            conflicts,
            cid="controlnet_ref_cache_mutex",
            layer="L3",
            severity="error",
            hard=True,
            message="ControlNet 与参考注意力缓存 (`--ref-cache`) 互斥。",
            fix_label="关闭参考缓存",
            fix_patch={"ref_cache": "off"},
        )
    if eff_ref_tokens == "codec":
        _add_conflict(
            conflicts,
            cid="controlnet_codec_mutex",
            layer="L3",
            severity="error",
            hard=True,
            message="ControlNet 与 CodecOPSD (`--ref-tokens codec` / `:ref` LoRA) 互斥，请改回 `full`。",
            fix_label="参考 Token 切回 full",
            fix_patch={"ref_tokens": "full", "use_codecopsd": False},
        )
    elif (eff_ref_tokens or "").startswith("pcrg"):
        _add_conflict(
            conflicts,
            cid="controlnet_pcrg_mutex",
            layer="L3",
            severity="error",
            hard=True,
            message="ControlNet 与 PCRG 参考压缩 (`--ref-tokens pcrg`) 互斥，请改回 `full`。",
            fix_label="参考 Token 切回 full",
            fix_patch={"ref_tokens": "full"},
        )
    if (lora_mode or "auto").strip().lower() == "ref" or any(
        str(ex.get("mode") or "").strip().lower() == "ref" for ex in (extra_loras or [])
    ):
        _add_conflict(
            conflicts,
            cid="controlnet_ref_lora_mutex",
            layer="L3",
            severity="error",
            hard=True,
            message="ControlNet 与 `:ref` LoRA 注入模式互斥，请改用 `auto` 或 `branch`。",
            fix_label="LoRA 注入切回自动",
            fix_patch={"lora_mode": "auto"},
        )

    st = float(strength if strength is not None else 1.0)
    s0 = float(start if start is not None else 0.0)
    s1 = float(end if end is not None else 1.0)
    if not (0.0 < st <= 2.0):
        _add_conflict(
            conflicts,
            cid="controlnet_invalid_strength",
            layer="L3",
            severity="error",
            hard=True,
            message="ControlNet 控制强度应在 (0, 2] 范围内。",
            fix_label="设为 1.0",
            fix_patch={"controlnet_strength": 1.0},
        )
        st = 1.0
    if not (0.0 <= s0 <= s1 <= 1.0):
        _add_conflict(
            conflicts,
            cid="controlnet_invalid_range",
            layer="L3",
            severity="error",
            hard=True,
            message="ControlNet 生效区间 `[start, end]` 必须满足 `0.0 ≤ start ≤ end ≤ 1.0`。",
            fix_label="重置区间 0~1",
            fix_patch={"controlnet_start": 0.0, "controlnet_end": 1.0},
        )
        s0, s1 = 0.0, 1.0

    if abs(s0) > 1e-4 or abs(s1 - 1.0) > 1e-4:
        cn_spec = f"{cn_tok}:{st:g}:{s0:g}:{s1:g}"
    elif abs(st - 1.0) > 1e-4:
        cn_spec = f"{cn_tok}:{st:g}"
    else:
        cn_spec = cn_tok
    ctrl_spec = media_raw or "<control_media>"
    return cn_spec, ctrl_spec


def _parse_dial_entries(
    raw_dials: list[Any] | None,
    *,
    scan: dict[str, Any],
    doc: dict[str, Any],
    conflicts: list[dict[str, Any]],
) -> list[str]:
    """Parses & validates H3 Steering Vector `--dial <name|path>[:strength[:hold]]` entries (tela v0.5.20+)."""
    items = raw_dials or []
    if not items:
        return []
    compute_tela_capabilities = app_attr("compute_tela_capabilities", _default_compute_tela_capabilities)
    tela_ver = str(doc.get("tela_version") or "")
    caps = doc.get("tela_caps") if isinstance(doc.get("tela_caps"), dict) else compute_tela_capabilities(tela_ver, probe_cli=True)
    dial_list = scan.get("available_dials") or []
    specs: list[str] = []

    for raw_it in items:
        hold = False
        strength = 1.0
        raw_name = ""
        if isinstance(raw_it, dict):
            raw_name = str(raw_it.get("file") or raw_it.get("name") or raw_it.get("path") or "").strip()
            try:
                strength = float(raw_it.get("strength", 1.0) if raw_it.get("strength") is not None else 1.0)
            except (TypeError, ValueError):
                strength = 1.0
            hold = bool(raw_it.get("hold", False))
        else:
            s = str(raw_it or "").strip()
            if not s:
                continue
            head = s[2:] if (len(s) >= 2 and s[1] == ":" and s[0].isalpha()) else s
            parts_s = head.split(":")
            raw_name = (s[:2] + parts_s[0]) if head is not s else parts_s[0]
            for mod_tok in parts_s[1:]:
                low_m = mod_tok.strip().lower()
                if low_m == "hold":
                    hold = True
                elif low_m:
                    try:
                        strength = float(low_m)
                    except ValueError:
                        pass
        if not raw_name or raw_name.lower() in ("off", "none"):
            continue

        matched: dict[str, Any] = {}
        name_low = raw_name.lower()
        for d in dial_list:
            fn = str(d.get("filename") or "")
            if fn and (name_low == fn.lower() or name_low == Path(fn).name.lower() or name_low == Path(fn).stem.lower()):
                matched = d
                break
        if matched:
            if matched.get("from_fallback") or ("/" in str(matched.get("filename") or "")):
                cli_tok = str(matched.get("abs_path") or matched["filename"]).replace("\\", "/")
            else:
                cli_tok = str(matched["filename"]).replace("\\", "/")
        else:
            cli_tok = raw_name.replace("\\", "/")
            if caps.get("dial") and not Path(raw_name).is_file():
                _add_conflict(
                    conflicts,
                    cid="dial_ckpt_missing",
                    layer="L1",
                    severity="error",
                    hard=True,
                    message=f"未找到特征方向向量 (Dial) 文件：`{raw_name}`（请放在 models/dials/ 或 models/loras/dials/）。",
                    fix_label="清空 Dial",
                    fix_patch={"dials": []},
                )

        if not math.isfinite(strength) or strength < -5.0 or strength > 5.0:
            _add_conflict(
                conflicts,
                cid="dial_invalid_strength",
                layer="L3",
                severity="warn",
                hard=False,
                message=f"Dial `{Path(cli_tok).name}` 强度 {strength:g} 超出常见范围 [-5, 5]。",
            )
        spec = cli_tok
        if hold or abs(strength - 1.0) > 1e-4:
            spec += f":{strength:g}"
        if hold:
            spec += ":hold"
        specs.append(spec)

    if specs and not caps.get("dial"):
        _add_conflict(
            conflicts,
            cid="dial_requires_0520",
            layer="L0",
            severity="error",
            hard=True,
            message=f"概念特征向量 (`--dial`) 需 tela v0.5.20+（当前为 tela {tela_ver or '未知'}）。",
            fix_label="清空 Dial",
            fix_patch={"dials": []},
        )
    return specs


def _validate_and_format_ref_list(
    raw_items: list[str],
    *,
    conflicts: list[dict[str, Any]],
    tela_caps: dict[str, Any],
    tela_ver: str,
    allow_window: bool = True,
    is_remake: bool = False,
    default_size_fn: Any = None,
) -> list[str]:
    """Validates `:match` / `:max` / `:w<spec>` / `:prompt` modifiers and formats `--ref` specs."""
    existing_ids = {c["id"] for c in conflicts}
    out_specs: list[str] = []
    ver_at_least = app_attr("tela_version_at_least", tela_version_at_least)
    mv_win_supported = bool(tela_caps.get("multiref_window_scope", ver_at_least(tela_ver, (0, 5, 5))))

    for idx, it in enumerate(raw_items):
        parsed = _parse_ref_item_modifiers(it)
        clean_p = parsed["path"]
        if not clean_p:
            continue
        sz_sp = parsed["size_spec"]
        w_sp = parsed["win_spec"]
        prompt_only = bool(parsed["prompt_only"])

        if parsed["size_conflict"] and "ref_size_modifier_conflict" not in existing_ids:
            existing_ids.add("ref_size_modifier_conflict")
            _add_conflict(
                conflicts,
                cid="ref_size_modifier_conflict",
                layer="L3",
                severity="error",
                hard=True,
                message=f"参考项 `{Path(clean_p).name}` 不能同时设置多个分辨率/自适应后缀（如 `:match` 与 `:0.5mp` 互斥）。",
            )

        is_aud = _is_audio_path(clean_p)
        is_vid = _is_video_path(clean_p)
        if is_aud:
            bad_mod = sz_sp or w_sp or (":prompt" if prompt_only else "")
            if bad_mod:
                _add_conflict(
                    conflicts,
                    cid="audio_ref_scope_stripped",
                    layer="L3",
                    severity="warn",
                    hard=False,
                    message=f"音频参考 `{Path(clean_p).name}` 仅支持裸路径，不支持 `{bad_mod}` 后缀，已自动去除。",
                )
            out_specs.append(clean_p)
            continue

        if sz_sp in ("match", "max"):
            if is_vid and "ref_match_max_image_only" not in existing_ids:
                existing_ids.add("ref_match_max_image_only")
                _add_conflict(
                    conflicts,
                    cid="ref_match_max_image_only",
                    layer="L3",
                    severity="error",
                    hard=True,
                    message=f"自适应分辨率后缀 `:{sz_sp}` 仅适用于图片参考，视频参考请使用固定分辨率或像素上限。",
                )
            elif not tela_caps.get("ref_match_max") and "ref_match_max_requires_0520" not in existing_ids:
                existing_ids.add("ref_match_max_requires_0520")
                _add_conflict(
                    conflicts,
                    cid="ref_match_max_requires_0520",
                    layer="L0",
                    severity="error",
                    hard=True,
                    message=f"参考项自适应分辨率 `:{sz_sp}` 需 tela v0.5.20+（当前为 tela {tela_ver or '未知'}）。",
                )

        if prompt_only:
            if not tela_caps.get("ref_prompt_only") and "ref_prompt_only_requires_0520" not in existing_ids:
                existing_ids.add("ref_prompt_only_requires_0520")
                _add_conflict(
                    conflicts,
                    cid="ref_prompt_only_requires_0520",
                    layer="L0",
                    severity="error",
                    hard=True,
                    message=f"纯提示词参考模式 `:prompt`（不送入潜空间）需 tela v0.5.20+（当前为 tela {tela_ver or '未知'}）。",
                )
            elif is_remake and "ref_prompt_remake_mutex" not in existing_ids:
                existing_ids.add("ref_prompt_remake_mutex")
                _add_conflict(
                    conflicts,
                    cid="ref_prompt_remake_mutex",
                    layer="L3",
                    severity="error",
                    hard=True,
                    message="Viggle `--remake` 模式禁止在 `--ref` 中使用 `:prompt` 后缀。",
                )

        if w_sp:
            if not allow_window:
                w_sp = ""
            elif not parsed["win_valid"] and "invalid_ref_window_scope" not in existing_ids:
                existing_ids.add("invalid_ref_window_scope")
                _add_conflict(
                    conflicts,
                    cid="invalid_ref_window_scope",
                    layer="L3",
                    severity="error",
                    hard=True,
                    message=f"窗口作用域 `:w` 格式无效：`{w_sp}`（示例 `:w0`、`:w0-2`、`:w0,2`）。",
                )
            elif not mv_win_supported and "ref_window_scope_requires_055" not in existing_ids:
                existing_ids.add("ref_window_scope_requires_055")
                _add_conflict(
                    conflicts,
                    cid="ref_window_scope_requires_055",
                    layer="L0",
                    severity="error",
                    hard=True,
                    message=f"参考项作用域 `:{w_sp}` 需 tela v0.5.5+（当前为 tela {tela_ver}）。",
                )

        default_sz = ""
        if (not is_vid) and default_size_fn is not None:
            default_sz = str(default_size_fn(idx) or "")
        out_specs.append(
            _format_ref_spec_with_modifiers(
                clean_p,
                size_spec=sz_sp or default_sz,
                win_spec=w_sp,
                prompt_only=prompt_only,
            )
        )
    return out_specs


GUIDE_MP_CARTOON = "0.46"


def _resolve_guide_mp(
    guide_mp: str,
    char_type: str,
    *,
    is_remake: bool = False,
    has_pins: bool = False,
    output_mp: float = 0.98,
) -> str:
    val = (guide_mp or "auto").strip().lower()
    if val in ("1:1", "full", "native"):
        return "" if is_remake else f"{max(0.23, min(2.0, output_mp)):g}"
    if val in ("", "auto"):
        if is_remake:
            return "" if (has_pins or output_mp <= 0.45) else "0.28"
        val = GUIDE_MP_CARTOON if char_type == "cartoon_3d" else "0.23"
    val = val[:-2] if val.endswith("mp") else val
    try:
        num = float(val)
    except ValueError as exc:
        raise ValueError(f"参考视频精细度必须是数字（如 0.46）：{guide_mp!r}") from exc
    if not (0.05 <= num <= 4.0):
        raise ValueError(f"参考视频精细度超出合理范围 (0.05~4)：{guide_mp!r}")
    if is_remake:
        return f"{num:g}"
    return "" if abs(num - 0.23) < 1e-6 else f"{num:g}"


def _build_extend_cli_spec(
    extend_clip: str,
    *,
    extend_frames: int = 0,
    extend_at: int | None = None,
    extend_no_audio: bool = False,
    extend_soft: bool = False,
) -> str:
    """Formats `--extend <path>[:<frames>][:at=<idx>][:no-audio][:soft]` for tela v0.5.21+."""
    clip = (extend_clip or "").strip()
    if not clip:
        return ""
    spec = clip
    ef = int(extend_frames or 0)
    if ef > 0:
        spec += f":{ef}"
    if extend_at is not None:
        spec += f":at={int(extend_at)}"
    if extend_no_audio:
        spec += ":no-audio"
    if extend_soft:
        spec += ":soft"
    return spec


def _is_resolved_ckpt_unpruned(
    effective_ckpt: str,
    scan: dict[str, Any],
    *,
    gpu_cc: int = 0,
) -> bool:
    """Checks whether the resolved DiT checkpoint is an unpruned Comfy-Org checkpoint (rank-8 projection)."""
    ck = (effective_ckpt or "").strip()
    if not ck:
        return False
    ck_norm = ck.replace("\\", "/").casefold()
    ck_base = Path(ck).name.casefold()
    for d in scan.get("available_dit") or []:
        fn = str(d.get("filename") or "").replace("\\", "/").casefold()
        ap = str(d.get("abs_path") or "").replace("\\", "/").casefold()
        if ck_norm in (fn, ap) or (ck_base and ck_base == Path(fn).name.casefold()):
            return bool(d.get("is_unpruned", False))
    p = Path(ck)
    if p.is_file():
        return bool(
            app_attr("inspect_safetensors_header", inspect_safetensors_header)(
                p, gpu_cc=gpu_cc, allow_unpruned_adaln=True
            ).get("is_unpruned_adaln", False)
        )
    return False


WIN_FFMPEG_EMBED_SAFE_CHARS = 8000


def _estimate_windows_ffmpeg_metadata_chars(req: Any) -> int:
    """Conservatively estimates Windows CreateProcess length for ffmpeg `-metadata comment=...`."""
    prompt = str(getattr(req, "prompt", "") or "")
    prompt_neg = str(getattr(req, "prompt_neg", "") or "")
    shots_raw = getattr(req, "shots", None)
    shots_blob = json.dumps(shots_raw, ensure_ascii=False) if isinstance(shots_raw, list) and shots_raw else ""
    raw_json = json.dumps({"prompt": prompt, "prompt_neg": prompt_neg, "shots": shots_blob}, ensure_ascii=False)
    return len(raw_json) + raw_json.count('"') * 2 + raw_json.count("\\") * 2 + 2500


def _build_v0521_inference_flags(
    req: Any,
    *,
    cfg: dict[str, Any],
    doc: dict[str, Any],
    conflicts: list[dict[str, Any]],
    tela_caps: dict[str, Any],
    eff_cfg: float,
    use_window: bool = False,
    controlnet_active: bool = False,
    task_kind: str = "video",
    is_windows: bool | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Builds `--guidance`, `--slg`, `--refiner-residency`, and `--metadata` flags + L1/L2/L3 guards."""
    flags: list[str] = []
    tela_ver = str(doc.get("tela_version") or "")

    raw_guidance = (getattr(req, "guidance", "") or "").strip()
    guidance_active = bool(raw_guidance) and raw_guidance.lower() not in ("off", "none", "linear")
    raw_slg = (getattr(req, "slg", "") or "").strip()
    slg_active = bool(raw_slg) and raw_slg.lower() not in ("off", "none")

    if guidance_active:
        if not tela_caps.get("guidance", False):
            _add_conflict(
                conflicts,
                cid="guidance_requires_tela_0521",
                layer="L1",
                severity="error",
                hard=True,
                message=f"组合引导 (`--guidance`) 需 tela v0.5.21+（当前为 tela {tela_ver or '未知'}）。",
                fix_label="关闭组合引导",
                fix_patch={"guidance": "off"},
            )
        if float(eff_cfg) <= 1.0:
            _add_conflict(
                conflicts,
                cid="guidance_requires_cfg_gt1",
                layer="L3",
                severity="error",
                hard=True,
                message="--guidance 组合引导仅在 CFG > 1.0 时生效（当前 CFG ≤ 1.0，引擎会直接拒绝）。",
                fix_label="关闭组合引导",
                fix_patch={"guidance": "off"},
            )
        flags += ["--guidance", raw_guidance]

    if slg_active:
        if not tela_caps.get("slg", False):
            _add_conflict(
                conflicts,
                cid="slg_requires_tela_0521",
                layer="L1",
                severity="error",
                hard=True,
                message=f"跳层引导 (`--slg`) 需 tela v0.5.21+（当前为 tela {tela_ver or '未知'}）。",
                fix_label="关闭 SLG",
                fix_patch={"slg": ""},
            )
        if controlnet_active:
            _add_conflict(
                conflicts,
                cid="slg_controlnet_mutex",
                layer="L3",
                severity="error",
                hard=True,
                message="--slg 跳层引导与 --controlnet 互斥（跳过层无残差可注入）。",
                fix_label="关闭 SLG",
                fix_patch={"slg": ""},
            )
        flags += ["--slg", raw_slg]

    if (guidance_active or slg_active) and use_window:
        _add_conflict(
            conflicts,
            cid="guidance_window_mutex",
            layer="L3",
            severity="error",
            hard=True,
            message="--guidance / --slg 仅支持单次整段直出，不支持分窗滑窗渲染。",
            fix_label="关闭引导",
            fix_patch={"guidance": "off", "slg": ""},
        )

    res_mode = (getattr(req, "refiner_residency", "auto") or "auto").strip().lower()
    eff_residency = "auto"
    if res_mode == "host":
        if tela_caps.get("refiner_residency", False):
            ram_mode = str(cfg.get("ram_budget_mode") or "auto").strip().lower()
            try:
                ram_gb = float(cfg.get("ram_budget_custom_gb") or 0.0)
            except (TypeError, ValueError):
                ram_gb = 0.0
            if ram_mode == "custom" and 0.0 < ram_gb <= 2.0:
                _add_conflict(
                    conflicts,
                    cid="refiner_host_low_ram_budget",
                    layer="L3",
                    severity="error",
                    hard=True,
                    message=f"细化器主机驻留 (`--refiner-residency host`) 约需 1.5 GiB 系统内存，当前自定义 RAM 预算仅 {ram_gb:g} GiB（≤2 GiB）过紧。",
                    fix_label="切回自动驻留 (auto)",
                    fix_patch={"refiner_residency": "auto"},
                )
            flags += ["--refiner-residency", "host"]
            eff_residency = "host"
        else:
            _add_conflict(
                conflicts,
                cid="refiner_residency_requires_0521",
                layer="L2",
                severity="warn",
                hard=False,
                message=f"`--refiner-residency host` 需 tela v0.5.21+（当前为 tela {tela_ver or '未知'}），本次将忽略该参数。",
                fix_label="切回自动驻留",
                fix_patch={"refiner_residency": "auto"},
            )

    meta_mode = (getattr(req, "metadata_mode", "embed") or "embed").strip().lower()
    eff_metadata = "embed"
    win_host = (app_attr("os", os).name == "nt") if is_windows is None else bool(is_windows)
    if meta_mode in ("sidecar", "none"):
        if tela_caps.get("metadata", False):
            flags += ["--metadata", meta_mode]
            eff_metadata = meta_mode
        else:
            _add_conflict(
                conflicts,
                cid="metadata_mode_requires_0521",
                layer="L2",
                severity="warn",
                hard=False,
                message=f"`--metadata {meta_mode}` 需 tela v0.5.21+（当前为 tela {tela_ver or '未知'}），本次将忽略该参数。",
                fix_label="切回默认内嵌",
                fix_patch={"metadata_mode": "embed"},
            )
    elif (
        meta_mode == "embed"
        and win_host
        and task_kind in ("video", "swap")
        and bool(tela_caps.get("metadata", False))
        and _estimate_windows_ffmpeg_metadata_chars(req) >= WIN_FFMPEG_EMBED_SAFE_CHARS
    ):
        flags += ["--metadata", "sidecar"]
        eff_metadata = "sidecar"
        _add_conflict(
            conflicts,
            cid="win_ffmpeg_metadata_auto_sidecar",
            layer="L2",
            severity="info",
            hard=False,
            message="提示词或分镜脚本较长，Windows 下已自动将元数据切换为独立 .json 文件 (--metadata sidecar)，防止最终合成 MP4 时触发 FFmpeg 命令行超长报错 (WinError 206)。",
        )

    return flags, {
        "guidance": raw_guidance if guidance_active else "",
        "slg": raw_slg if slg_active else "",
        "refiner_residency": eff_residency,
        "metadata_mode": eff_metadata,
    }


_SPECTRAL_COMPAT_SAMPLERS = ("lcm", "euler", "piflow", "res_multistep", "dpmpp_2m")
_SPECTRAL_INCOMPAT_SAMPLERS = ("er_sde", "res_2s", "euler_ancestral", "dpmpp_2m_sde", "dpmpp_3m_sde")


def _normalize_spectral_spec(raw: Any, *, expert_override: bool = False) -> tuple[str, bool]:
    """Normalizes `--spectral` value (`off | on | speed`, allowing `:suffix` under expert_override)."""
    val = str(raw or "off").strip().lower()
    if val in ("", "off", "none"):
        return "off", True
    if val in ("on", "speed"):
        return val, True
    if val.startswith(("on:", "speed:")):
        if expert_override and len(val.split(":", 1)[1].strip()) > 0:
            return val, True
        return val.split(":", 1)[0], True
    return "off", False


def _validate_and_resolve_spectral(
    spectral_raw: Any,
    *,
    task_kind: str,
    sampler_eff: str = "",
    expert_override: bool = False,
    tela_version: str = "",
    tela_caps: dict[str, Any] | None = None,
    conflicts: list[dict[str, Any]],
    use_window: bool = False,
    is_remake: bool = False,
    is_dub: bool = False,
    is_extend: bool = False,
    has_guidance: bool = False,
    has_slg: bool = False,
    has_inpaint: bool = False,
    has_controlnet: bool = False,
    has_latent_upscaler: bool = False,
    has_pins_or_kf: bool = False,
) -> tuple[list[str], str]:
    """Validates Spectral Tracing guards and returns (`flags`, `effective_spectral`)."""
    norm_val, _ = _normalize_spectral_spec(spectral_raw, expert_override=expert_override)
    if norm_val == "off":
        return [], "off"

    compute_tela_capabilities = app_attr("compute_tela_capabilities", _default_compute_tela_capabilities)
    base_caps = compute_tela_capabilities(tela_version, probe_cli=True)
    caps = {**base_caps, **(tela_caps if isinstance(tela_caps, dict) else {})}
    if not caps.get("spectral", False):
        _add_conflict(
            conflicts,
            cid="spectral_requires_0523",
            layer="L0",
            severity="error",
            hard=True,
            message=f"Spectral 频谱轨迹缓存 (`--spectral`) 需 tela v0.5.23+（当前本机为 tela {tela_version or '未知'}）。",
            fix_label="关闭 Spectral",
            fix_patch={"spectral": "off"},
        )
        return [], "off"

    eff_spectral = norm_val
    if (eff_spectral == "speed" or eff_spectral.startswith("speed:")) and not caps.get("spectral_speed", False):
        _add_conflict(
            conflicts,
            cid="spectral_speed_downgraded_0523",
            layer="L0",
            severity="warn",
            hard=False,
            message=f"`--spectral speed` 极速模式需 tela v0.5.24+（当前本机为 tela {tela_version or '0.5.23'}），已自动降级为标准 `--spectral on`。",
        )
        eff_spectral = "on"

    if task_kind == "image" and (eff_spectral == "speed" or eff_spectral.startswith("speed:")):
        eff_spectral = "on"

    hard_blocked = False
    samp_low = (sampler_eff or "").strip().lower()
    if samp_low and (samp_low in _SPECTRAL_INCOMPAT_SAMPLERS or samp_low not in _SPECTRAL_COMPAT_SAMPLERS):
        _add_conflict(
            conflicts,
            cid="spectral_sampler_incompatible",
            layer="L2",
            severity="error",
            hard=True,
            message=f"Spectral 轨迹预测不兼容 `{samp_low}` 采样器（仅支持 lcm / euler / piflow / res_multistep / dpmpp_2m）。",
            fix_label="关闭 Spectral",
            fix_patch={"spectral": "off"},
        )
        hard_blocked = True

    mutex_reasons: list[str] = []
    if use_window:
        mutex_reasons.append("分窗滑窗 (--window-frames)")
    if is_remake:
        mutex_reasons.append("Viggle Remake (--remake)")
    if is_dub:
        mutex_reasons.append("无损配音 (--dub)")
    if is_extend:
        mutex_reasons.append("视频续写 (--extend)")
    if has_guidance:
        mutex_reasons.append("APG/CFG++ 引导 (--guidance)")
    if has_slg:
        mutex_reasons.append("跳层引导 (--slg)")
    if has_inpaint:
        mutex_reasons.append("局部重绘/遮罩/FaceFix (--canvas / --mask / --facefix / denoise<1)")
    if has_controlnet:
        mutex_reasons.append("ControlNet (--controlnet)")
    if has_latent_upscaler:
        mutex_reasons.append("潜空间二采 (--latent-upscaler)")
    if has_pins_or_kf:
        mutex_reasons.append("关键帧锚定 (--pins / --keyframe-until)")
    if mutex_reasons:
        _add_conflict(
            conflicts,
            cid="spectral_feature_mutex",
            layer="L3",
            severity="error",
            hard=True,
            message="`--spectral` 与当前已启用的上游功能互斥：" + "、".join(mutex_reasons) + "。",
            fix_label="关闭 Spectral",
            fix_patch={"spectral": "off"},
        )
        hard_blocked = True

    if hard_blocked:
        return [], "off"
    return ["--spectral", eff_spectral], eff_spectral


__all__ = [
    "GUIDE_MP_CARTOON",
    "WIN_FFMPEG_EMBED_SAFE_CHARS",
    "_TEXT_QUANT_COMPAT_PRECISIONS",
    "_auto_split_latent_steps",
    "_build_controlnet_cli_args",
    "_build_extend_cli_spec",
    "_build_latent_upscaler_cli_spec",
    "_build_mask_cli_spec",
    "_build_upscaler_cli_spec",
    "_build_v0521_inference_flags",
    "_compute_pipeline_stage_sizes",
    "_estimate_windows_ffmpeg_metadata_chars",
    "_format_lora_spec",
    "_has_audio_slice_suffix",
    "_infer_default_total_steps",
    "_is_resolved_ckpt_unpruned",
    "_normalize_extra_loras",
    "_normalize_shots_payload",
    "_normalize_spectral_spec",
    "_parse_dial_entries",
    "_parse_refmod_entries",
    "_parse_window_blend",
    "_resolve_auto_text_encoder_cli",
    "_resolve_default_nested_text_encoder",
    "_resolve_effective_sampler",
    "_resolve_effective_video_vae_cli",
    "_resolve_effective_video_vae_decode_cli",
    "_resolve_guide_mp",
    "_resolve_nested_catalog_vae",
    "_resolve_quant_text_encoder_cli",
    "_validate_and_format_ref_list",
    "_validate_and_resolve_spectral",
    "resolve_auto_checkpoint_and_lora",
    "resolve_dwd_adapter",
    "resolve_preview_cli_value",
    "select_quant_and_lora_flags",
]
