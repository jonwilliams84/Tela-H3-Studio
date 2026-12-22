# -*- coding: utf-8 -*-
"""Model directory scanner, ComfyUI hardlink flattener, and CLI spec resolver."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from studio.catalog.definitions import MODEL_CATALOG
from studio.catalog.headers import (
    _parse_ver_tuple,
    _read_safetensors_header,
    _tela_supports_ampere_nvfp4,
    inspect_controlnet_header,
    inspect_dial_header,
    inspect_h3_lora_header,
    inspect_latent_upscaler_header,
    inspect_safetensors_header,
    inspect_text_encoder_header,
    inspect_upscaler_header,
    inspect_upscaler_vae_header,
    is_h3_related_filename,
)

_STRUCTURED_MODEL_SUBDIRS: tuple[str, ...] = (
    "diffusion_models", "text_encoders", "vae", "loras",
    "unet", "checkpoints", "upscale_models", "latent_upscale_models", "controlnet",
)
_FLAT_ELIGIBLE_CATEGORIES: frozenset[str] = frozenset({
    "diffusion_models", "unet", "checkpoints", "text_encoders", "vae", "loras", "upscale_models",
})


def _is_flat_model_root(root: Path) -> bool:
    """Returns True when *root* is an existing flat directory without ComfyUI category subfolders."""
    if not root.is_dir():
        return False
    return not any((root / d).is_dir() for d in _STRUCTURED_MODEL_SUBDIRS)


def _cat_base(root: Path, category: str) -> Path:
    """Maps eligible model categories directly to *root* for flat directories, else ``root / category``."""
    if category in _FLAT_ELIGIBLE_CATEGORIES and _is_flat_model_root(root):
        return root
    return root / category


def flatten_subfolders_with_hardlinks(models_dir: Path) -> list[str]:
    """Safely maps ONLY MiniMax-H3 .safetensors inside nested subfolders to category root via 0-byte hardlinks.
    Never touches Flux/Wan/SDXL/Qwen-Image files and never copies multi-GB files on hardlink failure.
    """
    linked: list[str] = []
    for sub in ("vae", "loras", "diffusion_models", "text_encoders", "refmods"):
        cat_dir = models_dir / sub
        if not cat_dir.is_dir():
            continue
        for p in cat_dir.rglob("*.safetensors"):
            if p.parent == cat_dir:
                continue
            rel_low = str(p.relative_to(cat_dir)).lower()
            # Preserve pi-H3 adapter subfolder intact (tela loads it via relative path)
            if "pi_h3" in rel_low and p.name.lower() == "diffusion_pytorch_model.safetensors":
                continue
            if sub != "refmods" and not is_h3_related_filename(rel_low):
                continue
            dst = cat_dir / p.name
            if dst.exists():
                continue
            try:
                os.link(str(p), str(dst))
                linked.append(f"{sub}/{p.name} <- {p.relative_to(cat_dir)}")
            except OSError:
                pass
    return linked


def _collect_search_roots(models_dir: Path | None, extra_roots: list[Path] | None = None) -> list[tuple[Path, bool]]:
    roots: list[tuple[Path, bool]] = []
    seen: set[str] = set()
    if models_dir and models_dir.is_dir():
        norm = os.path.normcase(str(models_dir.resolve()))
        seen.add(norm)
        roots.append((models_dir, False))
    for r in extra_roots or []:
        if not r or not r.is_dir():
            continue
        try:
            norm = os.path.normcase(str(r.resolve()))
        except OSError:
            norm = os.path.normcase(str(r))
        if norm not in seen:
            seen.add(norm)
            roots.append((r, True))
    return roots


def _iter_category_safetensors(cat_dir: Path) -> list[Path]:
    """Lists `.safetensors` files under a model category directory, top-level first then subfolders cleanly."""
    if not cat_dir.is_dir():
        return []
    found: list[tuple[int, str, Path]] = []
    for p in cat_dir.rglob("*.safetensors"):
        try:
            rel_parts = p.relative_to(cat_dir).parts
        except ValueError:
            continue
        if any(part.startswith(".") or part == "_studio_dl_tmp" for part in rel_parts[:-1]):
            continue
        found.append((len(rel_parts), str(p.relative_to(cat_dir)).lower(), p))
    found.sort(key=lambda t: (t[0], t[1]))
    return [t[2] for t in found]


def resolve_model_cli_spec(name_or_rel: str, records: list[dict[str, Any]]) -> str:
    """Returns bare filename for top-level models, or absolute path for nested/extra-folder models (avoiding hardlink copies)."""
    raw = (name_or_rel or "").strip()
    if not raw or raw.lower() in ("auto", "none", "off"):
        return raw
    if Path(raw).is_absolute():
        return raw
    low = raw.replace("\\", "/").lower()
    base_low = Path(raw).name.lower()
    for rec in records or []:
        fname = str(rec.get("filename") or "").replace("\\", "/")
        abs_p = str(rec.get("abs_path") or "").strip()
        folder = str(rec.get("folder") or "").strip().lower()
        if not fname:
            continue
        if fname.lower() == low or (low != "diffusion_pytorch_model.safetensors" and Path(fname).name.lower() == base_low):
            if ("/" in fname or rec.get("from_fallback") or (folder and folder != "diffusion_models")) and abs_p:
                return abs_p
            return fname
    return raw


_REMOTE_SCAN_TTL = 6.0
_REMOTE_SCAN_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def scan_remote_models(base_url: str, api_key: str = "", *, timeout: float = 10.0) -> dict[str, Any]:
    """Model scan served from ``GET /v1/models`` on a remote ``tela serve``.

    Cached for a few seconds because Studio calls the scanner several times per request.
    """
    import time as _time
    from studio.services.remote_engine import (
        RemoteEngineClient,
        RemoteEngineError,
        build_remote_scan,
    )
    key = base_url
    hit = _REMOTE_SCAN_CACHE.get(key)
    if hit and (_time.monotonic() - hit[0]) < _REMOTE_SCAN_TTL:
        return hit[1]
    client = RemoteEngineClient(base_url, api_key, timeout=timeout)
    models_payload: dict[str, Any] | None = None
    health: dict[str, Any] | None = None
    error = ""
    try:
        models_payload = client.models()
        health = client.health()
    except RemoteEngineError as exc:
        error = str(exc)
    scan = build_remote_scan(models_payload, health, base_url=base_url, error=error)
    _REMOTE_SCAN_CACHE[key] = (_time.monotonic(), scan)
    return scan


def _remote_scan_target() -> tuple[str, str, float] | None:
    try:
        from studio.services.remote_engine import current_target
    except ImportError:
        return None
    try:
        return current_target()
    except Exception:
        return None


def scan_models_directory(
    models_dir: Path | None,
    gpu_cc: int = 0,
    extra_roots: list[Path] | None = None,
    *,
    tela_version: str = "",
) -> dict[str, Any]:
    """Scans primary + read-only fallback roots recursively for valid H3 checkpoints, LoRAs, RefMods, Text Encoders, and VAEs."""
    remote = _remote_scan_target()
    if remote is not None:
        base_url, api_key, _ = remote
        return scan_remote_models(base_url, api_key)
    ampere_nvfp4_ok = _tela_supports_ampere_nvfp4(tela_version)
    parsed_ver = _parse_ver_tuple(tela_version)
    unpruned_ok = parsed_ver is not None and parsed_ver >= (0, 5, 21)
    search_roots = _collect_search_roots(models_dir, extra_roots)
    result: dict[str, Any] = {
        "models_dir": str(models_dir) if models_dir else "",
        "exists": bool(models_dir and models_dir.is_dir()),
        "search_roots": [{"path": str(r), "fallback": fb} for r, fb in search_roots],
        "catalog": [],
        "available_dit": [],
        "incompatible_dit": [],
        "available_loras": [],
        "available_dwd_adapters": [],
        "available_text_encoders": [],
        "available_image_vaes": [],
        "available_upscalers": [],
        "available_upscaler_vaes": [],
        "available_latent_upscalers": [],
        "available_controlnets": [],
        "available_dials": [],
        "available_refmods": [],
        "core_ready": False,
        "ready_for_image": False,
        "ready_for_video": False,
        "ready_for_swap": False,
        "ready_for_relayvsr": False,
        "ready_for_relayvsr_x2": False,
        "ready_for_relayvsr_x4": False,
        "ready_for_seedvr2_3b": False,
        "ready_for_seedvr2_7b": False,
        "ready_for_upscale": False,
        "ready_for_latent_upscaler": False,
        "ready_for_controlnet": False,
        "has_h3_image_dit": False,
        "has_viggle_remake_swap": False,
        "has_viggle_remake_edit": False,
        "has_preview_taeh3": False,
        "preview_taeh3_path": "",
        "preview_taeh3_from_fallback": False,
    }
    if not search_roots:
        for item in MODEL_CATALOG:
            entry = dict(item)
            entry["installed"] = False
            entry["matched_file"] = ""
            entry["from_fallback"] = False
            result["catalog"].append(entry)
        return result

    # 1. Inspect catalog entries across primary + fallback roots (top-level first, then subfolders read-only)
    cat_files_cache: dict[str, list[Path]] = {}
    flat_root_cache: dict[str, bool] = {}

    def _is_flat_cached(root: Path) -> bool:
        rk = os.path.normcase(str(root))
        if rk not in flat_root_cache:
            flat_root_cache[rk] = _is_flat_model_root(root)
        return flat_root_cache[rk]

    def _root_cat_files(root: Path, category: str) -> list[Path]:
        base_dir = _cat_base(root, category)
        ck = os.path.normcase(str(base_dir))
        if ck not in cat_files_cache:
            cat_files_cache[ck] = _iter_category_safetensors(base_dir)
        return cat_files_cache[ck]

    flat_claimed_non_dit: set[str] = set()
    flat_claimed_non_lora: set[str] = set()

    for item in MODEL_CATALOG:
        candidates = [item["filename"]] + list(item.get("alt_filenames", []))
        cand_set = {c.lower() for c in candidates}
        matched = ""
        matched_abs = ""
        matched_fb = False
        if item.get("role") == "upscaler":
            cat_folders = ("diffusion_models", "upscale_models")
        elif item["category"] == "diffusion_models":
            cat_folders = ("diffusion_models", "unet", "checkpoints")
        elif item["category"] == "vae_approx":
            cat_folders = ("vae_approx", "vae")
        else:
            cat_folders = (item["category"],)
        for root, is_fb in search_roots:
            seen_cat_dirs: set[str] = set()
            for folder in cat_folders:
                cat_dir = _cat_base(root, folder)
                cat_norm = os.path.normcase(str(cat_dir))
                if cat_norm in seen_cat_dirs:
                    continue
                seen_cat_dirs.add(cat_norm)
                direct_cands = [cat_dir / c for c in candidates if (cat_dir / c).is_file()]
                nested_cands = [p for p in _root_cat_files(root, folder) if p.name.lower() in cand_set and p not in direct_cands]
                for p in direct_cands + nested_cands:
                    if item.get("role") == "upscaler":
                        uh = inspect_upscaler_header(p)
                        if not uh["valid"]:
                            continue
                        if item.get("upscaler_family") == "relayvsr" and item.get("scale_factor"):
                            if int(uh.get("scale_factor") or 2) != int(item["scale_factor"]):
                                continue
                    elif item.get("role") == "latent_upscaler":
                        lh = inspect_latent_upscaler_header(p)
                        if not lh["valid"]:
                            continue
                    elif item.get("role") == "controlnet":
                        ch = inspect_controlnet_header(p)
                        if not ch["valid"]:
                            continue
                    elif item["category"] == "diffusion_models":
                        h = inspect_safetensors_header(p, gpu_cc=gpu_cc, allow_unpruned_adaln=unpruned_ok)
                        if not h["is_tela_compatible"]:
                            continue
                    elif item["category"] == "text_encoders":
                        th = inspect_text_encoder_header(p, gpu_cc=gpu_cc, allow_ampere_nvfp4=ampere_nvfp4_ok)
                        if not th["valid"]:
                            continue
                    elif item.get("upscaler_family"):
                        uv = inspect_upscaler_vae_header(p)
                        if not uv["valid"] or uv["family"] != item.get("upscaler_family"):
                            continue
                        if item.get("upscaler_family") == "relayvsr" and item.get("scale_factor"):
                            if int(uv.get("upscale_factor") or 2) != int(item["scale_factor"]):
                                continue
                    else:
                        hdr, _ = _read_safetensors_header(p)
                        if hdr is None:
                            continue
                    matched = p.name
                    matched_abs = str(p)
                    matched_fb = is_fb
                    if _is_flat_cached(root):
                        try:
                            matched_res = str(p.resolve()).lower()
                        except OSError:
                            matched_res = str(p).lower()
                        if item["category"] != "diffusion_models":
                            flat_claimed_non_dit.add(matched_res)
                        if item["category"] != "loras":
                            flat_claimed_non_lora.add(matched_res)
                    break
                if matched:
                    break
            if matched:
                break
        entry = dict(item)
        entry["installed"] = bool(matched)
        entry["matched_file"] = matched
        entry["abs_path"] = matched_abs
        entry["from_fallback"] = matched_fb
        result["catalog"].append(entry)

    # 2. Scan diffusion_models (+ ComfyUI unet/ and checkpoints/) across roots recursively without hardlinks
    seen_dit: set[str] = set()
    seen_dit_keys: set[str] = set()
    seen_dit_paths: set[str] = set()
    for root, is_fb in search_roots:
        is_flat = _is_flat_cached(root)
        dit_folders = ("diffusion_models",) if is_flat else ("diffusion_models", "unet", "checkpoints")
        for folder_sub in dit_folders:
            dit_dir = _cat_base(root, folder_sub)
            for p in _root_cat_files(root, folder_sub):
                try:
                    resolved_key = str(p.resolve()).lower()
                except OSError:
                    resolved_key = str(p).lower()
                st_size = p.stat().st_size
                if resolved_key in seen_dit_paths or st_size < 10 * 1024 * 1024:
                    continue
                key_name = p.name.lower()
                if is_flat:
                    if resolved_key in flat_claimed_non_dit:
                        continue
                    if "qwen3" in key_name or "vae" in key_name or "bigvgan" in key_name or "lora" in key_name or "lokr" in key_name:
                        continue
                    if inspect_upscaler_header(p).get("is_upscaler") or inspect_upscaler_vae_header(p).get("family"):
                        continue
                rel_sub = p.name if p.parent == dit_dir else str(p.relative_to(dit_dir)).replace("\\", "/")
                if folder_sub == "diffusion_models":
                    if key_name in seen_dit:
                        continue
                    rel_name = rel_sub
                else:
                    folder_rel = f"{folder_sub}/{rel_sub}"
                    if folder_rel.lower() in seen_dit_keys:
                        continue
                    rel_name = folder_rel if key_name in seen_dit else rel_sub
                h = inspect_safetensors_header(p, gpu_cc=gpu_cc, allow_unpruned_adaln=unpruned_ok)
                if not h.get("is_h3_family", False):
                    continue
                if is_flat and not h.get("is_tela_compatible", False) and st_size <= 8 * 1024**3:
                    if inspect_h3_lora_header(p).get("valid_tela_lora"):
                        continue
                if "viggle" in key_name or "remake" in key_name:
                    role = "remake_edit" if "edit" in key_name else "remake_swap"
                elif "ref2va" in key_name or "singularity" in key_name or "omniref" in key_name or "fasth3" in key_name:
                    role = "ref2va"
                elif "fl2va" in key_name:
                    role = "fl2va"
                elif h.get("is_pdd_image") or "image" in key_name:
                    role = "image"
                else:
                    role = "general"
                if "runtime_mixed" in key_name and h.get("is_tela_compatible", False):
                    h = dict(h)
                    h["is_tela_compatible"] = False
                    h["reason"] = "混合 runtime 量化底模：comfy_quant 布局与 Tela 不兼容，加载会直接退出"
                rec = {
                    "filename": rel_name,
                    "abs_path": str(p),
                    "size_gb": round(p.stat().st_size / (1024**3), 2),
                    "role": role,
                    "precision": h["precision"],
                    "compatible": h["is_tela_compatible"],
                    "is_unpruned": bool(h.get("is_unpruned_adaln", False)),
                    "reason": h["reason"],
                    "from_fallback": is_fb,
                    "folder": folder_sub,
                    "source_root": str(root),
                }
                seen_dit_paths.add(resolved_key)
                if rec["compatible"]:
                    seen_dit.add(key_name)
                    seen_dit_keys.add(f"{folder_sub}/{rel_sub}".lower())
                    result["available_dit"].append(rec)
                else:
                    result["incompatible_dit"].append(rec)

    prec_order = {"nvfp4": 0, "int4": 1, "int8": 2, "bf16": 3} if gpu_cc >= 120 else {"int4": 0, "int8": 1, "bf16": 2, "nvfp4": 9}
    role_order = {"ref2va": 0, "fl2va": 1, "remake_swap": 2, "remake_edit": 3, "general": 4, "image": 5}
    result["available_dit"].sort(
        key=lambda d: (
            role_order.get(d["role"], 9),
            prec_order.get(d["precision"], 9),
            1 if d.get("is_unpruned") else 0,
            d["filename"].lower(),
        )
    )

    # 3. Scan loras/ recursively across nested subfolders without writing hardlinks into ComfyUI loras/ root
    seen_loras: set[str] = set()
    for root, is_fb in search_roots:
        is_flat = _is_flat_cached(root)
        lora_dir = _cat_base(root, "loras")
        for p in _root_cat_files(root, "loras"):
            rel_name = p.name if p.parent == lora_dir else str(p.relative_to(lora_dir)).replace("\\", "/")
            dedupe_key = (
                rel_name.lower()
                if p.name.lower() in ("diffusion_pytorch_model.safetensors", "adapter.safetensors")
                else p.name.lower()
            )
            st_size = p.stat().st_size
            if dedupe_key in seen_loras or st_size <= 1024 * 1024:
                continue
            if is_flat:
                if st_size > 8 * 1024**3:
                    continue
                try:
                    resolved_key = str(p.resolve()).lower()
                except OSError:
                    resolved_key = str(p).lower()
                key_low = p.name.lower()
                if (
                    resolved_key in seen_dit_paths
                    or resolved_key in flat_claimed_non_lora
                    or "qwen3" in key_low
                    or "vae" in key_low
                    or "bigvgan" in key_low
                ):
                    continue
            lh = inspect_h3_lora_header(p)
            if lh["valid_tela_lora"]:
                seen_loras.add(dedupe_key)
                rec = {
                    "filename": rel_name,
                    "abs_path": str(p),
                    "size_gb": round(p.stat().st_size / (1024**3), 2),
                    "role": lh["role"],
                    "is_dwd_adapter": lh["is_dwd_adapter"],
                    "from_fallback": is_fb,
                }
                result["available_loras"].append(rec)
                if lh["is_dwd_adapter"]:
                    result["available_dwd_adapters"].append(rec)
            elif lh["is_h3_family"] and lh["reason"]:
                result["incompatible_dit"].append({
                    "filename": f"loras/{rel_name}",
                    "size_gb": round(p.stat().st_size / (1024**3), 2),
                    "role": "lora",
                    "precision": "other",
                    "compatible": False,
                    "reason": lh["reason"],
                })
    result["available_loras"].sort(
        key=lambda x: (
            0 if "pika_h3_flex" in x["filename"].lower() else (
                1 if "fl2v_turbo_8step" in x["filename"].lower() else (
                    2 if "anyflow2" in x["filename"].lower() else 3
                )
            ),
            x["filename"].lower(),
        )
    )

    # 4. Scan text_encoders/ recursively (v0.5.11+ unlocks NVFP4_AWQ on Ampere/Ada sm_86+)
    seen_te: set[str] = set()
    te_labels = {
        "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors": "官方 Qwen3-VL 32B NVFP4 AWQ (50系极速 · 30/40可用)",
        "qwen3vl_32b_minimax_h3_nvfp4.safetensors": "Qwen3-VL 32B NVFP4 (本地量化)",
        "qwen3vl_32b_minimax_h3_int4.safetensors": "官方 Qwen3-VL 32B INT4 W4A8 (轻量首推)",
        "qwen3vl_32b_minimax_h3_int8_convrot.safetensors": "官方 Qwen3-VL 32B INT8",
    }
    te_prec_order = (
        {"nvfp4_awq": 0, "nvfp4": 1, "w4a8": 2, "int8": 3}
        if gpu_cc >= 120
        else (
            {"w4a8": 0, "nvfp4_awq": 1, "nvfp4": 2, "int8": 3}
            if ampere_nvfp4_ok
            else {"w4a8": 0, "int8": 1, "nvfp4_awq": 9, "nvfp4": 9}
        )
    )
    for root, is_fb in search_roots:
        te_dir = _cat_base(root, "text_encoders")
        for p in _root_cat_files(root, "text_encoders"):
            te_key = p.name.lower()
            if te_key in seen_te or p.stat().st_size < 100 * 1024 * 1024:
                continue
            th = inspect_text_encoder_header(p, gpu_cc=gpu_cc, allow_ampere_nvfp4=ampere_nvfp4_ok)
            if th["valid"]:
                seen_te.add(te_key)
                rel_te = p.name if p.parent == te_dir else str(p.relative_to(te_dir)).replace("\\", "/")
                is_official = te_key in te_labels and te_key != "qwen3vl_32b_minimax_h3_nvfp4.safetensors"
                result["available_text_encoders"].append({
                    "filename": rel_te,
                    "abs_path": str(p),
                    "size_gb": round(p.stat().st_size / (1024**3), 2),
                    "precision": th["precision"],
                    "is_official": is_official,
                    "label": te_labels.get(te_key, rel_te),
                    "from_fallback": is_fb,
                })
            elif th["is_h3"] and th["reason"]:
                result["incompatible_dit"].append({
                    "filename": f"text_encoders/{p.name}",
                    "size_gb": round(p.stat().st_size / (1024**3), 2),
                    "role": "text_encoder",
                    "precision": th.get("precision", "other"),
                    "compatible": False,
                    "reason": th["reason"],
                })
    result["available_text_encoders"].sort(
        key=lambda x: (te_prec_order.get(x["precision"], 8), 0 if x["is_official"] else 1, x["filename"].lower())
    )

    # 5. Scan 2D Image VAEs & optional Audio/Video VAE abs paths
    seen_vaes: set[str] = set()
    for root, is_fb in search_roots:
        vae_dir = _cat_base(root, "vae")
        for fname, label in (
            ("ostris_h3_image_vae_fp16.safetensors", "Ostris 2D Image VAE (推荐去网格)"),
            ("minimax_h3_image_vae_fp16.safetensors", "官方 MiniMax H3 Image 2D VAE"),
        ):
            if fname in seen_vaes:
                continue
            direct_p = vae_dir / fname
            cands = [direct_p] if direct_p.is_file() else [x for x in _root_cat_files(root, "vae") if x.name.lower() == fname.lower()]
            for p in cands:
                if _read_safetensors_header(p)[0] is not None:
                    seen_vaes.add(fname)
                    rel_vae = p.name if p.parent == vae_dir else str(p.relative_to(vae_dir)).replace("\\", "/")
                    result["available_image_vaes"].append({
                        "filename": rel_vae,
                        "abs_path": str(p),
                        "label": label,
                        "size_gb": round(p.stat().st_size / (1024**3), 2),
                        "from_fallback": is_fb,
                    })
                    break

    # 5b. Scan RelayVSR & SeedVR2 upscaler checkpoints (diffusion_models/ and upscale_models/) and upscaler VAEs (vae/)
    seen_upscalers: set[str] = set()
    for root, is_fb in search_roots:
        up_folders = ("upscale_models",) if _is_flat_cached(root) else ("diffusion_models", "upscale_models")
        for folder in up_folders:
            cat_dir = _cat_base(root, folder)
            for p in _root_cat_files(root, folder):
                ukey = p.name.lower()
                if ukey in seen_upscalers or p.stat().st_size < 10 * 1024 * 1024:
                    continue
                uh = inspect_upscaler_header(p)
                if not uh.get("is_upscaler"):
                    continue
                rel_up = p.name if p.parent == cat_dir else str(p.relative_to(cat_dir)).replace("\\", "/")
                rec = {
                    "filename": rel_up,
                    "abs_path": str(p),
                    "size_gb": round(p.stat().st_size / (1024**3), 2),
                    "family": uh["family"],
                    "variant": uh["variant"],
                    "scale_factor": uh["scale_factor"],
                    "precision": uh["precision"],
                    "supports_bf16_optout": uh["supports_bf16_optout"],
                    "compatible": uh["valid"],
                    "reason": uh["reason"],
                    "from_fallback": is_fb,
                    "source_root": str(root),
                    "folder": folder,
                }
                if rec["compatible"]:
                    seen_upscalers.add(ukey)
                    result["available_upscalers"].append(rec)
                else:
                    result["incompatible_dit"].append({
                        "filename": f"{folder}/{rel_up}",
                        "size_gb": rec["size_gb"],
                        "role": "upscaler",
                        "precision": uh["precision"],
                        "compatible": False,
                        "reason": uh["reason"],
                    })

    seen_up_vaes: set[str] = set()
    for root, is_fb in search_roots:
        vae_dir = _cat_base(root, "vae")
        for p in _root_cat_files(root, "vae"):
            vkey = p.name.lower()
            if vkey in seen_up_vaes:
                continue
            uv = inspect_upscaler_vae_header(p)
            if not uv.get("family"):
                continue
            if uv["valid"]:
                seen_up_vaes.add(vkey)
                rel_uv = p.name if p.parent == vae_dir else str(p.relative_to(vae_dir)).replace("\\", "/")
                result["available_upscaler_vaes"].append({
                    "filename": rel_uv,
                    "abs_path": str(p),
                    "family": uv["family"],
                    "upscale_factor": uv["upscale_factor"],
                    "size_gb": round(p.stat().st_size / (1024**3), 2),
                    "from_fallback": is_fb,
                })

    # 5c. Scan latent_upscale_models/ (tela v0.5.20+ 3D-Conv & v0.5.24+ TaoMate-RefVSR latent upscalers)
    seen_lu: set[str] = set()
    for root, is_fb in search_roots:
        lu_dir = _cat_base(root, "latent_upscale_models")
        for p in _root_cat_files(root, "latent_upscale_models"):
            rel_lu = p.name if p.parent == lu_dir else str(p.relative_to(lu_dir)).replace("\\", "/")
            lkey = rel_lu.lower() if p.name.lower() == "upsampler.safetensors" else p.name.lower()
            if lkey in seen_lu or p.stat().st_size < 1024 * 1024:
                continue
            lh = inspect_latent_upscaler_header(p)
            if not lh.get("is_latent_upscaler"):
                continue
            if lh["valid"]:
                seen_lu.add(lkey)
                lu_low = rel_lu.lower()
                is_refvsr = (
                    "taomate" in lu_low
                    or "refvsr" in lu_low
                    or p.name.lower() == "upsampler.safetensors"
                )
                is_lms = (not is_refvsr) and ("lms" in lu_low)
                variant = "taomate_refvsr" if is_refvsr else ("lms_v01" if is_lms else "3d_conv_v1")
                label = (
                    "TaoMate-RefVSR 2K (RefVSR)"
                    if is_refvsr
                    else ("H3 LMS v0.1 (锐度增强)" if is_lms else "H3 3D-Conv v1 (自然通用)")
                )
                result["available_latent_upscalers"].append({
                    "filename": rel_lu,
                    "abs_path": str(p),
                    "size_gb": round(p.stat().st_size / (1024**3), 2),
                    "channels": lh["channels"],
                    "precision": lh["precision"],
                    "variant": variant,
                    "label": label,
                    "from_fallback": is_fb,
                    "source_root": str(root),
                })
            elif lh["reason"]:
                result["incompatible_dit"].append({
                    "filename": f"latent_upscale_models/{rel_lu}",
                    "size_gb": round(p.stat().st_size / (1024**3), 2),
                    "role": "latent_upscaler",
                    "precision": lh["precision"],
                    "compatible": False,
                    "reason": lh["reason"],
                })

    # 5d. Scan model_patches/ (tela v0.5.20+ Fun ControlNet-Union v1/v2)
    seen_cn: set[str] = set()
    for root, is_fb in search_roots:
        mp_dir = _cat_base(root, "model_patches")
        for p in _root_cat_files(root, "model_patches"):
            ckey = p.name.lower()
            if ckey in seen_cn or p.stat().st_size < 10 * 1024 * 1024:
                continue
            ch = inspect_controlnet_header(p)
            if not ch.get("is_controlnet"):
                continue
            rel_cn = p.name if p.parent == mp_dir else str(p.relative_to(mp_dir)).replace("\\", "/")
            if ch["valid"]:
                seen_cn.add(ckey)
                result["available_controlnets"].append({
                    "filename": rel_cn,
                    "abs_path": str(p),
                    "size_gb": round(p.stat().st_size / (1024**3), 2),
                    "version": ch["version"],
                    "blocks": ch["blocks"],
                    "in_channels": ch["in_channels"],
                    "precision": ch["precision"],
                    "from_fallback": is_fb,
                    "source_root": str(root),
                })
            elif ch["reason"]:
                result["incompatible_dit"].append({
                    "filename": f"model_patches/{rel_cn}",
                    "size_gb": round(p.stat().st_size / (1024**3), 2),
                    "role": "controlnet",
                    "precision": ch["precision"],
                    "compatible": False,
                    "reason": ch["reason"],
                })

    # 5e. Scan dials/ and loras/dials/ (tela v0.5.20+ steering vectors)
    seen_dials: set[str] = set()
    for root, is_fb in search_roots:
        for folder in ("dials", "loras/dials"):
            d_dir = _cat_base(root, folder)
            for p in _root_cat_files(root, folder):
                rel_d = p.name if p.parent == d_dir else str(p.relative_to(d_dir)).replace("\\", "/")
                dkey = rel_d.lower()
                if dkey in seen_dials or p.stat().st_size < 16:
                    continue
                dh = inspect_dial_header(p)
                if not dh.get("is_dial"):
                    continue
                if dh["valid"]:
                    seen_dials.add(dkey)
                    stem = rel_d[:-len(".safetensors")] if rel_d.lower().endswith(".safetensors") else rel_d
                    result["available_dials"].append({
                        "name": stem,
                        "filename": rel_d,
                        "abs_path": str(p),
                        "size_kb": round(p.stat().st_size / 1024.0, 1),
                        "has_shift": dh["has_shift"],
                        "has_bias": dh["has_bias"],
                        "from_fallback": is_fb,
                        "source_root": str(root),
                        "folder": folder,
                    })
                elif dh["reason"]:
                    result["incompatible_dit"].append({
                        "filename": f"{folder}/{rel_d}",
                        "size_gb": round(p.stat().st_size / (1024**3), 4),
                        "role": "dial",
                        "precision": "bf16",
                        "compatible": False,
                        "reason": dh["reason"],
                    })

    # 6. Scan refmods/ (tela v0.5.1+ reusable latent RefMod modules)
    seen_refmods: set[str] = set()
    for root, is_fb in search_roots:
        rm_dir = _cat_base(root, "refmods")
        for p in _root_cat_files(root, "refmods"):
            rel_rm = p.name if p.parent == rm_dir else str(p.relative_to(rm_dir)).replace("\\", "/")
            rel_stem = rel_rm[:-len(".safetensors")] if rel_rm.lower().endswith(".safetensors") else p.stem
            rm_key = rel_stem.lower()
            if rm_key in seen_refmods:
                continue
            hdr, _ = _read_safetensors_header(p)
            if hdr is None:
                continue
            seen_refmods.add(rm_key)
            meta = hdr.get("__metadata__") if isinstance(hdr.get("__metadata__"), dict) else {}
            # tela writes structured refmod info as a JSON string under refmod_meta /
            # audio_refmod_meta (h3/refmod.cpp) — parse it with legacy top-key fallback.
            rm_meta: dict[str, Any] = {}
            for meta_key in ("refmod_meta", "audio_refmod_meta"):
                raw_rm = meta.get(meta_key)
                if isinstance(raw_rm, str) and raw_rm.strip():
                    try:
                        parsed_rm = json.loads(raw_rm)
                    except (ValueError, TypeError):
                        parsed_rm = None
                    if isinstance(parsed_rm, dict):
                        rm_meta.update(parsed_rm)
                        break
                elif isinstance(raw_rm, dict):
                    rm_meta.update(raw_rm)
                    break

            def _rm_field(*names: str) -> str:
                for src in (rm_meta, meta):
                    for n in names:
                        val = src.get(n)
                        if val is not None and str(val).strip():
                            return str(val).strip()
                return ""

            keys = [k.lower() for k in hdr.keys() if k != "__metadata__"]
            has_audio = any("audio" in k for k in keys) or str(meta.get("has_audio", "")).lower() in ("1", "true")
            has_visual = any(("image" in k or "video" in k or "visual" in k or "latent" in k) for k in keys) or not has_audio
            result["available_refmods"].append({
                "name": rel_stem,
                "filename": rel_rm,
                "abs_path": str(p),
                "size_mb": round(p.stat().st_size / (1024**2), 2),
                "concept": _rm_field("concept"),
                "retention": _rm_field("retention"),
                "label": _rm_field("name", "label") or p.stem,
                "description": _rm_field("description", "desc"),
                "has_audio": has_audio,
                "has_visual": has_visual,
                "from_fallback": is_fb,
                "source_root": str(root),
            })

    cat_map = {c["id"]: c["installed"] for c in result["catalog"]}
    qwen_ok = len(result["available_text_encoders"]) > 0
    # tela v0.4.6+/v0.5.1 bundles full FP16/F32 encoder inside video_vae_int8_convrot (saves 4.8 GB)
    vid_vae_ok = cat_map.get("video_vae_int8", False)
    audio_vae_ok = cat_map.get("audio_vae_fp32", False)
    core_ready = qwen_ok and vid_vae_ok and audio_vae_ok

    has_any_dit = len(result["available_dit"]) > 0
    has_ref2va_dit = any(d["role"] in ("ref2va", "general", "remake_swap", "remake_edit") for d in result["available_dit"])
    has_h3_image = any(d["role"] == "image" for d in result["available_dit"])
    has_viggle_swap = any(d["role"] == "remake_swap" for d in result["available_dit"])
    has_viggle_edit = any(d["role"] == "remake_edit" for d in result["available_dit"])

    has_relayvsr_x2_ckpt = any(u["family"] == "relayvsr" and int(u.get("scale_factor") or 2) == 2 for u in result["available_upscalers"])
    has_relayvsr_x2_vae = any(v["family"] == "relayvsr" and int(v.get("upscale_factor") or 2) == 2 for v in result["available_upscaler_vaes"])
    has_relayvsr_x4_ckpt = any(u["family"] == "relayvsr" and int(u.get("scale_factor") or 2) == 4 for u in result["available_upscalers"])
    has_relayvsr_x4_vae = any(v["family"] == "relayvsr" and int(v.get("upscale_factor") or 2) == 4 for v in result["available_upscaler_vaes"])
    has_seedvr2_3b_ckpt = any(u["family"] == "seedvr2" and u["variant"] == "3b" for u in result["available_upscalers"])
    has_seedvr2_7b_ckpt = any(u["family"] == "seedvr2" and u["variant"] == "7b" for u in result["available_upscalers"])
    has_seedvr2_vae = any(v["family"] == "seedvr2" for v in result["available_upscaler_vaes"])
    ready_relayvsr_x2 = has_relayvsr_x2_ckpt and has_relayvsr_x2_vae
    ready_relayvsr_x4 = has_relayvsr_x4_ckpt and has_relayvsr_x4_vae
    ready_relayvsr = ready_relayvsr_x2 or ready_relayvsr_x4
    ready_seedvr2_3b = has_seedvr2_3b_ckpt and has_seedvr2_vae
    ready_seedvr2_7b = has_seedvr2_7b_ckpt and has_seedvr2_vae

    result["core_ready"] = core_ready
    result["has_h3_image_dit"] = has_h3_image
    result["has_viggle_remake_swap"] = has_viggle_swap
    result["has_viggle_remake_edit"] = has_viggle_edit
    result["ready_for_relayvsr_x2"] = ready_relayvsr_x2
    result["ready_for_relayvsr_x4"] = ready_relayvsr_x4
    result["ready_for_relayvsr"] = ready_relayvsr
    result["ready_for_seedvr2_3b"] = ready_seedvr2_3b
    result["ready_for_seedvr2_7b"] = ready_seedvr2_7b
    result["ready_for_upscale"] = ready_relayvsr or ready_seedvr2_3b or ready_seedvr2_7b
    tae_entry = next((c for c in result["catalog"] if c.get("id") == "taeh3_preview_int8" and c.get("installed")), None)
    if tae_entry:
        tae_abs = str(tae_entry.get("abs_path") or "")
        tae_is_fb = bool(tae_entry.get("from_fallback"))
        if not tae_is_fb and tae_abs and models_dir is not None:
            try:
                tae_parent = Path(tae_abs).parent.resolve()
                allowed_direct = {
                    _cat_base(models_dir, "vae_approx").resolve(),
                    _cat_base(models_dir, "vae").resolve(),
                }
                if tae_parent not in allowed_direct:
                    tae_is_fb = True
            except OSError:
                pass
        result["has_preview_taeh3"] = True
        result["preview_taeh3_path"] = tae_abs
        result["preview_taeh3_from_fallback"] = tae_is_fb

    result["ready_for_latent_upscaler"] = len(result["available_latent_upscalers"]) > 0
    result["ready_for_controlnet"] = len(result["available_controlnets"]) > 0
    # tela Codecs constructor always validates video_vae + audio_vae even for stills!
    result["ready_for_image"] = core_ready and has_any_dit
    result["ready_for_video"] = core_ready and has_any_dit
    result["ready_for_swap"] = core_ready and has_ref2va_dit
    return result
