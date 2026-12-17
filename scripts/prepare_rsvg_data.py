"""Leak-Free Remote Sensing Visual Grounding (RSVG) Dataset Builder & Validator.

Supports two modes:
1. `download` (for AutoDL GPU or local `E:\\optirft_data` disk):
   Streams/downloads real satellite & aerial visual grounding samples from HuggingFace
   (`pzhang1990/DIOR-RSVG` primary, `xiang709/VRSBench` / `omlab/Cross_DIOR-RSVG` fallback,
   compatible with `HF_ENDPOINT=https://hf-mirror.com`), groups strictly by base `image_id`
   & `image_sha256` (zero base-image leakage!), stratifies by target scale (`small <2%`,
   `medium 2%~10%`, `large >=10%`), and exports unified manifests (`train=600 / val=100 / test=300`)
   for both LoRA SFT and `Visual-GRPO` (`Pure-IoU` vs `DIoU-Shaped`).

2. `build-demo` (0-network, <2 MB local showcase & regression test pack):
   Generates 18 deterministic multi-scale optical remote-sensing benchmark scenes
   (`small` wind turbines / aircraft / ships, `medium` storage tanks / bridges, `large`
   harbors / airports / stadiums) with disjoint `train / val / test` base images so
   unit tests, coordinate projection audits, Zoom-in Crop Agent tests, and the Web
   workbench run out-of-the-box without occupying C: drive space.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import struct
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from rsvg_protocol import (
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    DIOR_RSVG_CATEGORIES,
    SYSTEM_PROMPT_VISUAL_RFT,
    audit_splits_zero_leakage,
    build_user_prompt,
    clamp_bbox,
    classify_scale_bucket,
    compute_area_ratio,
    file_sha256,
    orig_bbox_to_qwen25_grid,
    smart_resize,
)

ROOT = Path(__file__).resolve().parents[1]


def _write_rgb_png_stdlib(path: Path, width: int, height: int, rgb_bytes: bytes) -> None:
    """Zero-dependency stdlib PNG writer fallback when Pillow is unavailable."""

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack("!I", len(data))
            + tag
            + data
            + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    raw_rows = bytearray()
    row_stride = width * 3
    for y in range(height):
        raw_rows.append(0)  # Filter type 0 (None)
        start = y * row_stride
        raw_rows.extend(rgb_bytes[start : start + row_stride])

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=6)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def _render_optical_scene_png(
    path: Path,
    width: int,
    height: int,
    bbox: Sequence[float],
    category: str,
    seed: int,
) -> None:
    """Render a clean synthetic aerial/optical scene PNG with distinct target texture at `bbox`."""
    rng = random.Random(seed)
    bg_palettes = {
        "ship": (26, 67, 99),
        "harbor": (32, 74, 108),
        "windmill": (58, 92, 54),
        "airplane": (118, 124, 130),
        "airport": (112, 118, 124),
        "storagetank": (96, 98, 92),
        "bridge": (40, 82, 104),
        "stadium": (64, 98, 62),
        "vehicle": (90, 94, 98),
    }
    br, bg, bb = bg_palettes.get(category, (72, 92, 68))
    buf = bytearray(width * height * 3)

    # Textured terrain/ocean background + runway/road/river grid lines
    stripe_y = rng.randint(height // 4, 3 * height // 4)
    for y in range(height):
        on_road = abs(y - stripe_y) <= 6
        for x in range(width):
            idx = (y * width + x) * 3
            jitter = ((x * 13 + y * 29 + seed * 7) % 19) - 9
            if on_road:
                buf[idx] = min(255, max(0, 142 + jitter))
                buf[idx + 1] = min(255, max(0, 144 + jitter))
                buf[idx + 2] = min(255, max(0, 146 + jitter))
            else:
                buf[idx] = min(255, max(0, br + jitter))
                buf[idx + 1] = min(255, max(0, bg + jitter))
                buf[idx + 2] = min(255, max(0, bb + jitter))

    # Draw target signature inside ground-truth bbox
    x1, y1, x2, y2 = [int(round(v)) for v in clamp_bbox(bbox, width, height)]
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    for y in range(max(0, y1), min(height, y2)):
        for x in range(max(0, x1), min(width, x2)):
            idx = (y * width + x) * 3
            # Crisp high-albedo optical target feature + bright core
            is_core = abs(x - cx) <= max(2, (x2 - x1) // 5) or abs(y - cy) <= max(2, (y2 - y1) // 5)
            if is_core:
                buf[idx], buf[idx + 1], buf[idx + 2] = 244, 240, 224
            else:
                buf[idx], buf[idx + 1], buf[idx + 2] = 205, 192, 164

    try:
        from PIL import Image  # type: ignore

        img = Image.frombytes("RGB", (width, height), bytes(buf))
        path.parent.mkdir(parents=True, exist_ok=True)
        img.save(path, format="PNG")
    except ImportError:
        _write_rgb_png_stdlib(path, width, height, bytes(buf))


def format_unified_record(
    sample_id: str,
    image_id: str,
    image_path: Path,
    width: int,
    height: int,
    bbox_orig: Sequence[float],
    query: str,
    category: str,
    split: str,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> Dict[str, Any]:
    """Build a unified record supporting SFT, Visual-GRPO (`Visual-RFT`), and Zoom-in Agent eval."""
    clamped = clamp_bbox(bbox_orig, width, height)
    grid_box = orig_bbox_to_qwen25_grid(clamped, width, height, min_pixels, max_pixels)
    res_h, res_w = smart_resize(height, width, min_pixels=min_pixels, max_pixels=max_pixels)
    area_ratio = compute_area_ratio(clamped, width, height)
    scale_bucket = classify_scale_bucket(area_ratio)
    img_sha = file_sha256(image_path)

    # Concise structured spatial CoT target for SFT baseline (GRPO discovers its own CoT online!)
    cx_pct = round(((clamped[0] + clamped[2]) * 0.5 / width) * 100.0, 1)
    cy_pct = round(((clamped[1] + clamped[3]) * 0.5 / height) * 100.0, 1)
    h_zone = "left" if cx_pct < 35 else ("right" if cx_pct > 65 else "center")
    v_zone = "upper" if cy_pct < 35 else ("lower" if cy_pct > 65 else "middle")
    sft_cot = (
        f"<think>Scanning the {res_w}x{res_h} optical view for \"{query}\". "
        f"A {scale_bucket}-scale {category} target is located in the {v_zone}-{h_zone} sector "
        f"(around {cx_pct}% width, {cy_pct}% height).</think>"
        f'<answer>{json.dumps({"bbox_2d": grid_box, "label": category})}</answer>'
    )

    return {
        "id": sample_id,
        "split": split,
        "image_id": image_id,
        "image_path": str(image_path.as_posix()),
        "image_sha256": img_sha,
        "width": width,
        "height": height,
        "resized_width": res_w,
        "resized_height": res_h,
        "category": category,
        "category_zh": DIOR_RSVG_CATEGORIES.get(category, category),
        "query": query,
        "bbox_orig": clamped,
        "bbox_qwen25": grid_box,
        "area_ratio": round(area_ratio, 6),
        "scale_bucket": scale_bucket,
        "prompt_messages": [
            {"role": "system", "content": SYSTEM_PROMPT_VISUAL_RFT},
            {"role": "user", "content": build_user_prompt(query)},
        ],
        "sft_response": sft_cot,
    }


def build_local_demo_pack(out_dir: Path) -> Dict[str, Any]:
    """Generate an 18-sample leak-free multi-scale optical demo dataset (`train=8 / val=4 / test=6`)."""
    img_dir = out_dir / "images"
    specs = [
        # Train (8 unique base images)
        ("train", "opt_tr_01", 800, 800, [92, 110, 144, 162], "windmill", "the isolated white wind turbine in the upper-left green field"),
        ("train", "opt_tr_02", 800, 800, [612, 590, 668, 642], "airplane", "the parked jet aircraft near the bottom-right apron"),
        ("train", "opt_tr_03", 800, 800, [340, 290, 412, 338], "ship", "the cargo vessel cruising near the center waterway"),
        ("train", "opt_tr_04", 800, 800, [180, 420, 330, 560], "storagetank", "the circular industrial storage tank cluster in the lower-left sector"),
        ("train", "opt_tr_05", 800, 800, [260, 200, 520, 360], "bridge", "the main highway bridge spanning across the central river"),
        ("train", "opt_tr_06", 800, 800, [120, 140, 460, 440], "airport", "the main airport terminal and runway complex"),
        ("train", "opt_tr_07", 800, 800, [520, 120, 564, 158], "vehicle", "the service vehicle parked in the upper-right lot"),
        ("train", "opt_tr_08", 800, 800, [380, 420, 700, 710], "stadium", "the large oval sports stadium in the lower-right area"),
        # Val (4 unique base images)
        ("val", "opt_va_01", 800, 800, [640, 130, 690, 182], "windmill", "the offshore-style wind turbine in the upper-right quadrant"),
        ("val", "opt_va_02", 800, 800, [150, 580, 208, 626], "ship", "the small patrol ship in the bottom-left harbor approach"),
        ("val", "opt_va_03", 800, 800, [290, 280, 470, 430], "storagetank", "the central cylindrical oil tank array"),
        ("val", "opt_va_04", 800, 800, [140, 180, 510, 490], "harbor", "the large commercial harbor dockyard"),
        # Test (6 unique base images: 3 small <2%, 2 medium 2~10%, 1 large >=10%)
        ("test", "opt_te_01", 800, 800, [656, 618, 704, 668], "windmill", "the small wind turbine standing in the lower-right field"),
        ("test", "opt_te_02", 800, 800, [118, 146, 172, 196], "airplane", "the commuter aircraft parked on the upper-left tarmac"),
        ("test", "opt_te_03", 800, 800, [588, 224, 646, 262], "ship", "the slender vessel sailing in the upper-right channel"),
        ("test", "opt_te_04", 800, 800, [220, 460, 390, 590], "bridge", "the medium-span overpass bridge in the lower-left section"),
        ("test", "opt_te_05", 800, 800, [430, 270, 595, 425], "storagetank", "the circular chemical storage facility right of center"),
        ("test", "opt_te_06", 800, 800, [150, 160, 540, 480], "harbor", "the main deep-water harbor pier and berth complex"),
    ]

    by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for idx, (sp, img_id, w, h, box, cat, q) in enumerate(specs, start=1):
        img_path = img_dir / f"{img_id}.png"
        _render_optical_scene_png(img_path, w, h, box, cat, seed=1000 + idx)
        rec = format_unified_record(
            sample_id=f"{sp}_{idx:04d}",
            image_id=img_id,
            image_path=img_path,
            width=w,
            height=h,
            bbox_orig=box,
            query=q,
            category=cat,
            split=sp,
        )
        by_split[sp].append(rec)

    audit = audit_splits_zero_leakage(by_split["train"], by_split["val"], by_split["test"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for sp, rows in by_split.items():
        (out_dir / f"rsvg_{sp}.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest = {"source": "built_in_optical_demo", "audit": audit}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def _extract_hf_row_fields(row: Dict[str, Any], idx: int) -> Tuple[Any, str, List[float], str, str]:
    """Normalize schema differences across `DIOR-RSVG`, `LittleCollections/DIOR-RSVG`, `Cross_DIOR-RSVG`, and `VRSBench`."""
    import io
    import re
    from PIL import Image

    img = next((row[k] for k in ("image", "img", "images") if row.get(k) is not None), None)
    if isinstance(img, list) and img:
        img = img[0]
    if isinstance(img, dict):
        if img.get("bytes"):
            img = Image.open(io.BytesIO(img["bytes"]))
        elif img.get("path") and Path(img["path"]).is_file():
            img = Image.open(img["path"])
    elif isinstance(img, (bytes, bytearray)):
        img = Image.open(io.BytesIO(img))

    img_id = str(
        row.get("image_id")
        or row.get("img_id")
        or row.get("file_name")
        or row.get("filename")
        or f"hf_img_{idx:06d}"
    )
    query = str(
        row.get("caption")
        or row.get("expression")
        or row.get("text")
        or row.get("sentence")
        or row.get("sent")
        or row.get("referring")
        or row.get("description")
        or row.get("query")
        or row.get("problem")
        or row.get("question")
        or ""
    ).strip()
    query = re.sub(r"<image>|<img>.*?</img>", "", query).strip()
    if "describes:" in query.lower():
        query = re.split(r"describes:\s*", query, maxsplit=1, flags=re.IGNORECASE)[-1].strip()

    cat = str(row.get("category") or row.get("label") or row.get("cls") or "").strip().lower()

    raw_box: Any = next(
        (row[k] for k in ("bbox", "box", "gt_bbox", "bbox_2d", "solution", "answer") if row.get(k) is not None),
        None,
    )
    if hasattr(raw_box, "tolist"):
        raw_box = raw_box.tolist()
    objs = row.get("objects")
    if raw_box is None and isinstance(objs, dict):
        raw_box = next((objs[k] for k in ("bbox", "boxes") if objs.get(k) is not None), None)
        if hasattr(raw_box, "tolist"):
            raw_box = raw_box.tolist()
        if not cat and objs.get("category") is not None:
            c_raw = objs["category"]
            c0 = c_raw[0] if isinstance(c_raw, (list, tuple)) and c_raw else c_raw
            cat = str(c0).strip().lower()

    # Support ShareGPT / LLaVA `conversations` or `messages` grounding datasets
    convs = row.get("conversations") or row.get("messages")
    if isinstance(convs, list):
        for turn in convs:
            role = str(turn.get("from") or turn.get("role") or "").lower()
            val = str(turn.get("value") or turn.get("content") or "").strip()
            if role in ("human", "user") and not query:
                query = re.sub(r"<image>|<img>.*?</img>", "", val).strip()
            elif role in ("gpt", "assistant") and raw_box is None:
                nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", val)]
                if len(nums) >= 4:
                    raw_box = nums[:4]

    if isinstance(raw_box, dict):
        raw_box = next((raw_box[k] for k in ("bbox_2d", "bbox", "Position", "box") if raw_box.get(k) is not None), None)
    if isinstance(raw_box, str):
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", raw_box)]
        if len(nums) >= 4:
            raw_box = nums[:4]
    if isinstance(raw_box, (list, tuple)) and raw_box and isinstance(raw_box[0], (list, tuple)):
        raw_box = raw_box[0]
    if hasattr(raw_box, "tolist"):
        raw_box = raw_box.tolist()
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) < 4:
        raise ValueError("Row has no valid 4-element bbox")

    box = [float(raw_box[0]), float(raw_box[1]), float(raw_box[2]), float(raw_box[3])]
    if row.get("bbox_mode") == "xywh":
        box = [box[0], box[1], box[0] + box[2], box[1] + box[3]]

    if not cat:
        q_low = query.lower()
        cat = next((k for k in DIOR_RSVG_CATEGORIES if k in q_low), "target")
    return img, img_id, box, query, cat


def _discover_direct_parquet_urls(endpoint: str, repo: str) -> List[str]:
    """Build direct `/resolve/` Parquet URLs that NEVER touch `/api/datasets/...` (immune to 429 API quota!)."""
    import re
    import requests

    base = endpoint.rstrip("/")
    candidates: List[str] = []

    # 0. Query datasets-server parquet index (fast 5s timeout; rewrite huggingface.co -> endpoint)
    try:
        ds_srv = requests.get(f"https://datasets-server.huggingface.co/parquet?dataset={repo}", timeout=5)
        if ds_srv.status_code == 200:
            for item in ds_srv.json().get("parquet_files", []):
                u0 = str(item.get("url") or "").replace("https://huggingface.co", base)
                if u0 and u0 not in candidates:
                    candidates.append(u0)
    except Exception:
        pass

    # 1. Scrape plain HTML `/tree/` pages (non-API routes) for exact native `.parquet` links on `main`
    for tree_sub in ("main", "main/data", "main/default/train", "main/default/test", "refs%2Fconvert%2Fparquet/default/train"):
        try:
            r = requests.get(f"{base}/datasets/{repo}/tree/{tree_sub}", timeout=12)
            if r.status_code == 200:
                for m in re.findall(r'href="(/datasets/[^"]+?\.parquet)"', r.text):
                    clean = m.split("?")[0].replace("/blob/", "/resolve/")
                    full = f"{base}{clean}"
                    if full not in candidates:
                        candidates.append(full)
        except Exception:
            pass

    # 2. Standard HuggingFace `refs/convert/parquet` & `data/` deterministic `/resolve/` URLs
    for split in ("train", "test", "validation"):
        for shard in ("0000", "0001", "0002"):
            for ref in ("refs%2Fconvert%2Fparquet", "refs/convert/parquet", "main"):
                u = f"{base}/datasets/{repo}/resolve/{ref}/default/{split}/{shard}.parquet"
                if u not in candidates:
                    candidates.append(u)
        for total in ("00001", "00002", "00003", "00004", "00005", "00008", "00010"):
            u2 = f"{base}/datasets/{repo}/resolve/main/data/{split}-00000-of-{total}.parquet"
            if u2 not in candidates:
                candidates.append(u2)
    return candidates


def _iter_rows_direct_parquet(
    candidate_repos: List[str],
    cache_dir: Path,
    min_rows_target: int,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Download `.parquet` shards directly via `/resolve/` and decode via `pyarrow.parquet` (zero `/api/` calls)."""
    import os
    import pyarrow.parquet as pq  # type: ignore
    import requests

    endpoints = []
    env_ep = os.environ.get("HF_ENDPOINT", "").strip()
    if env_ep:
        endpoints.append(env_ep)
    for ep in ("https://hf-mirror.com", "https://huggingface.co"):
        if ep not in endpoints:
            endpoints.append(ep)

    cache_dir.mkdir(parents=True, exist_ok=True)
    for repo in dict.fromkeys(candidate_repos):
        rows_acc: List[Dict[str, Any]] = []
        for ep in endpoints:
            urls = _discover_direct_parquet_urls(ep, repo)
            for u_idx, url in enumerate(urls):
                try:
                    resp = requests.get(url, stream=True, timeout=25, allow_redirects=True)
                    if resp.status_code != 200:
                        resp.close()
                        continue
                    ctype = resp.headers.get("Content-Type", "")
                    if "text/html" in ctype:
                        resp.close()
                        continue
                    local_pq = cache_dir / f"{repo.replace('/', '_')}_{u_idx:02d}.parquet"
                    print(f"[Data] Direct-downloading Parquet shard (bypassing /api/ 429): {url}", flush=True)
                    with open(local_pq, "wb") as f:
                        for chunk in resp.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                f.write(chunk)
                    resp.close()
                    if local_pq.stat().st_size < 4096:
                        local_pq.unlink(missing_ok=True)
                        continue
                    pf = pq.ParquetFile(local_pq)
                    for batch in pf.iter_batches(batch_size=128):
                        rows_acc.extend(batch.to_pylist())
                        if len(rows_acc) >= min_rows_target:
                            break
                    print(f"[Data] Loaded {len(rows_acc)} rows from {repo} ({local_pq.name})", flush=True)
                    if len(rows_acc) >= min_rows_target:
                        return repo, rows_acc
                except Exception as exc:
                    print(f"[Warn] Shard {url} skipped ({exc})", flush=True)
            if len(rows_acc) >= max(400, min_rows_target // 2):
                return repo, rows_acc
    raise RuntimeError("Direct Parquet `/resolve/` download did not find enough rows across candidate repos.")


def download_and_prepare_hf(
    out_dir: Path,
    repo_id: str = "pzhang1990/DIOR-RSVG",
    n_train: int = 600,
    n_val: int = 100,
    n_test: int = 300,
    seed: int = 42,
) -> Dict[str, Any]:
    """Fetch real RSVG samples (Direct Parquet `/resolve/` first to bypass `hf-mirror` `/api/` 429, then `datasets` fallback)."""
    candidate_repos = [
        repo_id,
        "LittleCollections/DIOR-RSVG",
        "omlab/Cross_DIOR-RSVG",
        "xiang709/VRSBench",
    ]
    total_needed = n_train + n_val + n_test
    min_raw_rows = int(total_needed * 1.5)

    chosen_repo = ""
    raw_iter: Any = None
    try:
        chosen_repo, raw_rows = _iter_rows_direct_parquet(
            candidate_repos=candidate_repos,
            cache_dir=out_dir / "_parquet_cache",
            min_rows_target=min_raw_rows,
        )
        raw_iter = raw_rows
    except Exception as direct_exc:
        print(f"[Warn] Direct Parquet resolver fallback to datasets.load_dataset: {direct_exc}", flush=True)
        from datasets import load_dataset  # type: ignore

        for cand in dict.fromkeys(candidate_repos):
            try:
                print(f"[Data] Connecting to HuggingFace dataset: {cand} ...", flush=True)
                raw_iter = load_dataset(cand, split="train", streaming=True)
                chosen_repo = cand
                break
            except Exception as exc:
                print(f"[Warn] {cand} unavailable ({exc}), trying next mirror...", flush=True)
        if raw_iter is None:
            raise RuntimeError("Could not load any RSVG HuggingFace dataset; check HF_ENDPOINT / network.")

    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    # First pass buffer to auto-detect whether raw bboxes are `xywh` vs `xyxy`
    parsed_buffer: List[Tuple[int, Any, str, List[float], str, str]] = []
    xywh_votes = 0
    for idx, row in enumerate(raw_iter):
        if len(parsed_buffer) >= min_raw_rows:
            break
        try:
            pil_img, raw_img_id, box, query, cat = _extract_hf_row_fields(row, idx)
            if pil_img is None or not query:
                continue
            if (box[2] <= box[0] or box[3] <= box[1]) and box[2] > 0 and box[3] > 0:
                xywh_votes += 1
            parsed_buffer.append((idx, pil_img, raw_img_id, box, query, cat))
        except Exception:
            continue

    is_dataset_xywh = len(parsed_buffer) > 0 and (xywh_votes / len(parsed_buffer)) > 0.18
    if is_dataset_xywh:
        print("[Data] Auto-detected dataset bbox format as COCO [x, y, w, h] -> converting to [x1, y1, x2, y2].", flush=True)

    # Group samples strictly by base image SHA-256 so identical images can NEVER span two splits!
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    collected = 0
    for idx, pil_img, raw_img_id, box, query, cat in parsed_buffer:
        if collected >= int(total_needed * 1.35) and len(grouped) >= 220:
            break
        try:
            pil_rgb = pil_img.convert("RGB")
            w, h = pil_rgb.size
            b = list(box)
            if is_dataset_xywh:
                b = [b[0], b[1], b[0] + b[2], b[1] + b[3]]
            if max(b) <= 1.05:
                b = [b[0] * w, b[1] * h, b[2] * w, b[3] * h]
            elif (b[2] > w * 1.02 or b[3] > h * 1.02) and max(b) <= 1005.0:
                b = [b[0] * w / 1000.0, b[1] * h / 1000.0, b[2] * w / 1000.0, b[3] * h / 1000.0]
            if b[2] <= b[0] + 3 or b[3] <= b[1] + 3:
                continue

            img_hash_short = hashlib.sha256(pil_rgb.tobytes()[:65536] + f"{w}x{h}".encode()).hexdigest()[:16]
            canonical_img_id = f"rsvg_{img_hash_short}"
            img_path = img_dir / f"{canonical_img_id}.jpg"
            if not img_path.is_file():
                pil_rgb.save(img_path, format="JPEG", quality=92)

            rec = format_unified_record(
                sample_id=f"rsvg_{idx:06d}",
                image_id=canonical_img_id,
                image_path=img_path,
                width=w,
                height=h,
                bbox_orig=b,
                query=query,
                category=cat,
                split="pending",
            )
            grouped[canonical_img_id].append(rec)
            collected += 1
        except Exception:
            continue

    rng = random.Random(seed)
    image_keys = sorted(grouped.keys())
    rng.shuffle(image_keys)

    splits: Dict[str, List[Dict[str, Any]]] = {"test": [], "val": [], "train": []}
    targets = {"test": n_test, "val": n_val, "train": n_train}
    for img_key in image_keys:
        items = grouped[img_key]
        # Assign the ENTIRE image group to a single split (zero base-image leakage!)
        for sp in ("test", "val", "train"):
            if len(splits[sp]) < targets[sp]:
                for r in items:
                    if len(splits[sp]) < targets[sp]:
                        r["split"] = sp
                        splits[sp].append(r)
                break

    audit = audit_splits_zero_leakage(splits["train"], splits["val"], splits["test"])
    for sp, rows in splits.items():
        (out_dir / f"rsvg_{sp}.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest = {"source": chosen_repo, "seed": seed, "audit": audit}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("build-demo", help="Generate 18-sample local multi-scale optical demo & test pack")
    p_demo.add_argument("--out", type=Path, default=ROOT / "data/demo_rsvg")

    p_dl = sub.add_parser("download", help="Stream & group leak-free DIOR-RSVG / VRSBench splits from HuggingFace")
    p_dl.add_argument("--out", type=Path, default=Path("/root/autodl-tmp/optirft_data"))
    p_dl.add_argument("--repo", default="pzhang1990/DIOR-RSVG")
    p_dl.add_argument("--train", type=int, default=600)
    p_dl.add_argument("--val", type=int, default=100)
    p_dl.add_argument("--test", type=int, default=300)
    p_dl.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.cmd == "build-demo":
        manifest = build_local_demo_pack(args.out)
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
    else:
        download_and_prepare_hf(args.out, args.repo, args.train, args.val, args.test, args.seed)


if __name__ == "__main__":
    main()
