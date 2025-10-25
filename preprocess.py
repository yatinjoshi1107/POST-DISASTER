import argparse
import csv
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image


try:
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.errors import RasterioIOError
except Exception:  # rasterio is optional; fall back to PIL when unavailable
    rasterio = None  # type: ignore
    Resampling = None  # type: ignore
    RasterioIOError = Exception  # type: ignore

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T


PREPROCESSED_ROOT = "preprocessed"
SAT_OUT_DIR = Path(PREPROCESSED_ROOT) / "satellite"
CRD_OUT_DIR = Path(PREPROCESSED_ROOT) / "crowd"
FUSION_OUT_DIR = Path(PREPROCESSED_ROOT) / "fusion"


IMAGE_SIZE = 256


@dataclass
class XbdRow:
    disaster_type: str
    pre_image_path: str
    post_image_path: str
    label_path: str


def ensure_dirs() -> None:
    SAT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    CRD_OUT_DIR.mkdir(parents=True, exist_ok=True)
    FUSION_OUT_DIR.mkdir(parents=True, exist_ok=True)


def read_xbd_csv(csv_path: Path) -> List[XbdRow]:
    rows: List[XbdRow] = []
    if not csv_path.exists():
        return rows
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for r in reader:
            disaster = (r.get("disaster_type") or "").strip().lower()
            pre = (r.get("pre_image_path") or "").strip()
            post = (r.get("post_image_path") or "").strip()
            label = (r.get("label_path") or "").strip()
            if not pre or not post:
                continue
            rows.append(XbdRow(disaster, pre, post, label))
    return rows


def _resize_to_array(img: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    if img.ndim == 2:
        pil = Image.fromarray(img)
    else:
        pil = Image.fromarray(img.astype(np.uint8))
    pil = pil.resize((size, size), Image.BILINEAR)
    arr = np.array(pil)
    return arr


def _normalize_uint8(arr: np.ndarray) -> np.ndarray:
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def load_align_difference(pre_path: Path, post_path: Path, out_size: int = IMAGE_SIZE) -> np.ndarray:
    # Preferred path: use rasterio if available and files are GeoTIFF
    use_rasterio = (
        rasterio is not None and (pre_path.suffix.lower() in {".tif", ".tiff"} or post_path.suffix.lower() in {".tif", ".tiff"})
    )
    if use_rasterio:
        try:
            with rasterio.open(pre_path) as src_pre, rasterio.open(post_path) as src_post:
                # Reproject post to pre's grid if needed
                if src_pre.crs and src_post.crs and (src_pre.transform != src_post.transform or src_pre.crs != src_post.crs):
                    # Read post resampled to pre
                    post_resampled = src_post.read(
                        out_shape=(src_post.count, src_pre.height, src_pre.width),
                        resampling=Resampling.bilinear,
                    )
                else:
                    post_resampled = src_post.read()

                pre = src_pre.read()
                # Align channel counts
                c = min(pre.shape[0], post_resampled.shape[0])
                pre = pre[:c]
                post_resampled = post_resampled[:c]
                # Convert to HWC
                pre_hwc = np.moveaxis(pre, 0, -1)
                post_hwc = np.moveaxis(post_resampled, 0, -1)
                # Normalize to uint8 if necessary
                pre_hwc = _normalize_uint8(pre_hwc)
                post_hwc = _normalize_uint8(post_hwc)
        except Exception:
            pre_img = Image.open(pre_path).convert("RGB")
            post_img = Image.open(post_path).convert("RGB")
            pre_hwc = np.array(pre_img)
            post_hwc = np.array(post_img)
    else:
        pre_img = Image.open(pre_path).convert("RGB")
        post_img = Image.open(post_path).convert("RGB")
        pre_hwc = np.array(pre_img)
        post_hwc = np.array(post_img)

    # Resize to common output size
    pre_resized = _resize_to_array(pre_hwc, out_size)
    post_resized = _resize_to_array(post_hwc, out_size)

    # Ensure 3 channels
    if pre_resized.ndim == 2:
        pre_resized = np.stack([pre_resized] * 3, axis=-1)
    if post_resized.ndim == 2:
        post_resized = np.stack([post_resized] * 3, axis=-1)
    if pre_resized.shape[2] != post_resized.shape[2]:
        c = min(pre_resized.shape[2], post_resized.shape[2])
        pre_resized = pre_resized[:, :, :c]
        post_resized = post_resized[:, :, :c]

    # Difference image (simple subtraction on RGB)
    diff = post_resized.astype(np.int16) - pre_resized.astype(np.int16)
    diff = np.clip(diff + 128, 0, 255).astype(np.uint8)  # shift to visualize
    return diff


def _infer_disaster_from_path(p: Path) -> str:
    lower = p.as_posix().lower()
    for d in ("earthquake", "flood", "hurricane"):
        if d in lower:
            return d
    return "unknown"


def process_satellite(xbd_csv: Path, size: int) -> None:
    rows = read_xbd_csv(xbd_csv)
    if not rows:
        # Fallback: try to pair from data/satellite by naming
        base = Path("data") / "satellite"
        candidates: List[Tuple[Path, Path]] = []
        if base.exists():
            images = [p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}]
            by_key: Dict[str, Dict[str, Path]] = {}
            for p in images:
                lower = p.as_posix().lower()
                phase = "pre" if re.search(r"(^|[_\-/])pre(_|\.|/|$)", lower) or "pre_disaster" in lower else (
                    "post" if re.search(r"(^|[_\-/])post(_|\.|/|$)", lower) or "post_disaster" in lower else ""
                )
                if not phase:
                    continue
                key = re.sub(r"(_?pre(_disaster)?|_?post(_disaster)?)", "", p.stem, flags=re.IGNORECASE)
                d = by_key.setdefault(key, {})
                d[phase] = p
            for key, d in by_key.items():
                if "pre" in d and "post" in d:
                    candidates.append((d["pre"], d["post"]))
        for pre, post in candidates:
            try:
                diff = load_align_difference(pre, post, size)
                dis = _infer_disaster_from_path(pre)
                out_dir = SAT_OUT_DIR / dis
                out_dir.mkdir(parents=True, exist_ok=True)
                out_name = f"{pre.stem}_to_{post.stem}_diff.png"
                Image.fromarray(diff).save(out_dir / out_name)
            except Exception:
                continue
        return

    # Process rows from CSV
    for r in rows:
        pre = Path(r.pre_image_path)
        post = Path(r.post_image_path)
        if not pre.exists() or not post.exists():
            continue
        try:
            diff = load_align_difference(pre, post, size)
            dis = r.disaster_type or _infer_disaster_from_path(pre)
            out_dir = SAT_OUT_DIR / dis
            out_dir.mkdir(parents=True, exist_ok=True)
            out_name = f"{pre.stem}_to_{post.stem}_diff.png"
            Image.fromarray(diff).save(out_dir / out_name)
        except Exception:
            continue


# Text preprocessing and embeddings
def try_import_nltk():
    try:
        import nltk  # type: ignore
        try:
            from nltk.corpus import stopwords  # type: ignore
            _ = stopwords.words("english")
        except Exception:
            nltk.download("stopwords")  # type: ignore
        return True
    except Exception:
        return False


def clean_text(text: str) -> str:
    text = text or ""
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"#\w+", " ", text)
    text = re.sub(r"@[A-Za-z0-9_]+", " ", text)
    text = re.sub(r"[\u263a-\U0001f645]", " ", text)
    text = re.sub(r"[^A-Za-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def load_crisis_texts(crisis_csv: Path) -> Dict[str, List[str]]:
    texts_by_disaster: Dict[str, List[str]] = {"earthquake": [], "flood": [], "hurricane": []}
    if not crisis_csv.exists():
        return texts_by_disaster
    with open(crisis_csv, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return texts_by_disaster
        # Candidate text columns
        candidates = [
            "tweet_text",
            "text",
            "cleaned_text",
            "content",
            "full_text",
            "message",
        ]
        lower_map = {c.lower(): c for c in reader.fieldnames}
        cols = [lower_map[c] for c in lower_map.keys() if c in candidates]
        # Find event_type
        event_col = lower_map.get("event_type")
        for row in reader:
            val = ""
            for c in cols:
                v = row.get(c) or ""
                if v:
                    val = v
                    break
            if not val:
                continue
            dis = (row.get(event_col) or "").strip().lower() if event_col else ""
            if dis not in texts_by_disaster:
                continue
            texts_by_disaster[dis].append(clean_text(val))
    return texts_by_disaster


def compute_text_embeddings(texts: List[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, 768), dtype=np.float32)
    try:
        from transformers import AutoModel, AutoTokenizer  # lazy import
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        model = AutoModel.from_pretrained("bert-base-uncased").to(device)
        model.eval()

        embeddings: List[np.ndarray] = []
        batch_size = 16
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                toks = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
                outputs = model(**toks)
                cls = outputs.last_hidden_state[:, 0, :]
                embeddings.append(cls.detach().cpu().numpy().astype(np.float32))
        return np.concatenate(embeddings, axis=0) if embeddings else np.zeros((0, 768), dtype=np.float32)
    except Exception:
        # Offline or download failure: return zeros to allow pipeline to continue
        return np.zeros((len(texts), 768), dtype=np.float32)


def list_crowd_images_by_disaster(base_dir: Path = Path("data") / "crowd") -> Dict[str, List[Path]]:
    results: Dict[str, List[Path]] = {"earthquake": [], "flood": [], "hurricane": []}
    if not base_dir.exists():
        return results
    for d in results.keys():
        ddir = base_dir / d
        if not ddir.exists():
            continue
        images: List[Path] = []
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            images.extend(ddir.rglob(ext))
        results[d] = images
    return results


def compute_image_embeddings(image_paths: List[Path]) -> np.ndarray:
    if not image_paths:
        return np.zeros((0, 512), dtype=np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Identity()
    model = model.to(device)
    model.eval()

    transform = T.Compose(
        [
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    batch_size = 32
    feats: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(image_paths), batch_size):
            batch = image_paths[i : i + batch_size]
            imgs = []
            valid_count = 0
            for p in batch:
                try:
                    img = Image.open(p).convert("RGB")
                    imgs.append(transform(img))
                    valid_count += 1
                except Exception:
                    continue
            if valid_count == 0:
                continue
            inp = torch.stack(imgs, dim=0).to(device)
            out = model(inp).detach().cpu().numpy().astype(np.float32)
            feats.append(out)
    return np.concatenate(feats, axis=0) if feats else np.zeros((0, 512), dtype=np.float32)


def _find_event_and_text_columns(fieldnames: List[str]) -> Tuple[Optional[str], List[str]]:
    lower_map = {c.lower(): c for c in fieldnames}
    event_col = lower_map.get("event_type")
    text_candidates = [
        "tweet_text",
        "text",
        "cleaned_text",
        "content",
        "full_text",
        "message",
    ]
    text_cols = [lower_map[c] for c in lower_map.keys() if c in text_candidates]
    return event_col, text_cols


def _row_image_candidates(row: Dict[str, str]) -> List[str]:
    cands: List[str] = []
    for k, v in row.items():
        if not isinstance(v, str):
            continue
        lk = k.lower()
        lv = v.lower()
        if any(ext in lv for ext in (".jpg", ".jpeg", ".png", ".tif", ".tiff")) or any(tok in lk for tok in ("image", "img", "media", "photo")):
            cands.append(v)
    return cands


def _resolve_image_value(base: Path, value: str) -> Optional[Path]:
    p = Path(value)
    if p.exists():
        return p
    p2 = base / value
    if p2.exists():
        return p2
    name = Path(value).name
    hits = list(base.rglob(name)) if name else []
    return hits[0] if hits else None


def build_crowd_rowwise_embeddings(crisis_csv: Path) -> None:
    CRD_OUT_DIR.mkdir(parents=True, exist_ok=True)
    index_rows: List[Dict[str, str]] = []
    texts: List[str] = []
    img_paths: List[Optional[Path]] = []

    if not crisis_csv.exists():
        # Still write empty aligned files
        np.save(CRD_OUT_DIR / "crowd_text_embeddings.npy", np.zeros((0, 768), dtype=np.float32))
        np.save(CRD_OUT_DIR / "crowd_image_embeddings.npy", np.zeros((0, 512), dtype=np.float32))
        with open(CRD_OUT_DIR / "crowd_index.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["idx", "disaster_type", "source_csv", "row_index", "text", "image_path", "credibility_raw"])
        return

    with open(crisis_csv, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return
        event_col, text_cols = _find_event_and_text_columns(reader.fieldnames)
        lower_map = {c.lower(): c for c in reader.fieldnames}
        cred_col = lower_map.get("credibility") or lower_map.get("information_credibility") or lower_map.get("rumor") or lower_map.get("veracity")

        # Optional external credibility CSV with numeric scores
        # Expected at preprocessed/crowd/credibility.csv with columns:
        # image_path,disaster_type,credibility (0..1)
        cred_csv_path = CRD_OUT_DIR / "credibility.csv"
        cred_map: Dict[Tuple[str, str], float] = {}
        if cred_csv_path.exists():
            try:
                with open(cred_csv_path, "r", encoding="utf-8", errors="ignore") as cf:
                    creader = csv.DictReader(cf)
                    for crow in creader:
                        ip = (crow.get("image_path") or "").strip()
                        dis = (crow.get("disaster_type") or "").strip().lower()
                        try:
                            score = float(crow.get("credibility") or "")
                        except Exception:
                            continue
                        if ip and dis in ("earthquake", "flood", "hurricane") and 0.0 <= score <= 1.0:
                            cred_map[(ip, dis)] = score
            except Exception:
                cred_map = {}

        # Attempt to resolve images under copied crowd directory
        crowd_base = Path("data") / "crowd"

        for ridx, row in enumerate(reader):
            dis = (row.get(event_col) or "").strip().lower() if event_col else ""
            if dis not in ("earthquake", "flood", "hurricane"):
                continue
            text_val = ""
            for c in text_cols:
                v = row.get(c) or ""
                if v:
                    text_val = v
                    break
            if not text_val:
                continue
            text_clean = clean_text(text_val)

            # Resolve one image per row if possible
            resolved: Optional[Path] = None
            cands = _row_image_candidates(row)
            if cands:
                for cand in cands:
                    resolved = _resolve_image_value(crowd_base / dis, cand) or _resolve_image_value(crowd_base, cand)
                    if resolved is not None and resolved.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                        break

            texts.append(text_clean)
            img_paths.append(resolved)
            # Credibility resolution priority:
            # 1) external numeric score from preprocessed/crowd/credibility.csv keyed by (image_path, disaster_type)
            # 2) raw label present in original CSV (credibility_raw)
            numeric_cred: str = ""
            if resolved is not None:
                key = (str(resolved), dis)
                if key in cred_map:
                    numeric_cred = f"{cred_map[key]:.6f}"

            index_rows.append(
                {
                    "idx": str(len(index_rows)),
                    "disaster_type": dis,
                    "source_csv": str(crisis_csv.resolve()),
                    "row_index": str(ridx),
                    "text": text_clean,
                    "image_path": str(resolved) if resolved else "",
                    "credibility_raw": (row.get(cred_col) or "") if cred_col else "",
                    "credibility": numeric_cred,
                }
            )

    # Compute aligned embeddings
    text_emb = compute_text_embeddings(texts)
    # For image embeddings, compute only for available paths and then place into aligned array
    all_img_emb = np.zeros((len(img_paths), 512), dtype=np.float32)
    paths_with_idx: List[Tuple[int, Path]] = [(i, p) for i, p in enumerate(img_paths) if isinstance(p, Path)]
    if paths_with_idx:
        order_idx = [i for i, _ in paths_with_idx]
        order_paths = [p for _, p in paths_with_idx]
        feats = compute_image_embeddings(order_paths)
        # Assign back (compute_image_embeddings preserves order of input)
        for j, oi in enumerate(order_idx):
            if j < feats.shape[0]:
                all_img_emb[oi] = feats[j]

    # Save artifacts
    np.save(CRD_OUT_DIR / "crowd_text_embeddings.npy", text_emb.astype(np.float32))
    np.save(CRD_OUT_DIR / "crowd_image_embeddings.npy", all_img_emb.astype(np.float32))
    with open(CRD_OUT_DIR / "crowd_index.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["idx", "disaster_type", "source_csv", "row_index", "text", "image_path", "credibility_raw", "credibility"])
        writer.writeheader()
        for r in index_rows:
            writer.writerow(r)


def process_crowd(crisis_csv: Path) -> None:
    try_import_nltk()
    texts_by_dis = load_crisis_texts(crisis_csv)
    # Save per-disaster and combined text embeddings
    all_text_embeds: List[np.ndarray] = []
    for d, texts in texts_by_dis.items():
        emb = compute_text_embeddings(texts)
        np.save(CRD_OUT_DIR / f"{d}_text_embeddings.npy", emb)
        all_text_embeds.append(emb)
    if all_text_embeds:
        np.save(CRD_OUT_DIR / "text_embeddings.npy", np.concatenate(all_text_embeds, axis=0))
    else:
        np.save(CRD_OUT_DIR / "text_embeddings.npy", np.zeros((0, 768), dtype=np.float32))

    imgs_by_dis = list_crowd_images_by_disaster()
    all_img_embeds: List[np.ndarray] = []
    for d, paths in imgs_by_dis.items():
        emb = compute_image_embeddings(paths)
        np.save(CRD_OUT_DIR / f"{d}_image_embeddings.npy", emb)
        all_img_embeds.append(emb)
    if all_img_embeds:
        np.save(CRD_OUT_DIR / "image_embeddings.npy", np.concatenate(all_img_embeds, axis=0))
    else:
        np.save(CRD_OUT_DIR / "image_embeddings.npy", np.zeros((0, 512), dtype=np.float32))

    # Additionally, export per-row, aligned embeddings and index for Objective 3
    build_crowd_rowwise_embeddings(crisis_csv)


def write_credibility_csv_from_crisis(crisis_csv: Path) -> None:
    """Write preprocessed/crowd/credibility.csv from cleaned_crisismmd.csv.
    The output has columns: image_path, disaster_type, credibility (0..1).
    We map raw label columns like credibility/information_credibility/rumor/veracity to numeric.
    If no explicit numeric is present, default mapping: credible->0.8, non-credible/rumor->0.2, else 0.6.
    """
    CRD_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = CRD_OUT_DIR / "credibility.csv"
    if not crisis_csv.exists():
        return
    try:
        with open(crisis_csv, "r", encoding="utf-8", errors="ignore") as f, \
             open(out_csv, "w", newline="", encoding="utf-8") as o:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                return
            lower_map = {c.lower(): c for c in reader.fieldnames}
            event_col = lower_map.get("event_type")
            cred_col = lower_map.get("credibility") or lower_map.get("information_credibility") or lower_map.get("rumor") or lower_map.get("veracity")
            writer = csv.DictWriter(o, fieldnames=["image_path", "disaster_type", "credibility"])
            writer.writeheader()
            for row in reader:
                dis = (row.get(event_col) or "").strip().lower() if event_col else ""
                if dis not in ("earthquake", "flood", "hurricane"):
                    continue
                # try to grab any image-like value; if none, leave empty
                img = ""
                for k, v in row.items():
                    if isinstance(v, str) and any(ext in v.lower() for ext in (".jpg", ".jpeg", ".png", ".tif", ".tiff")):
                        img = v.strip()
                        break
                raw = (row.get(cred_col) or "").strip().lower() if cred_col else ""
                try:
                    # if numeric already
                    val = float(raw)
                    cred = val if 0.0 <= val <= 1.0 else 0.6
                except Exception:
                    if raw in {"credible", "true", "yes", "1"}:
                        cred = 0.8
                    elif raw in {"non-credible", "not_credible", "false", "no", "0", "rumor"}:
                        cred = 0.2
                    else:
                        cred = 0.6
                writer.writerow({"image_path": img, "disaster_type": dis, "credibility": f"{cred:.2f}"})
    except Exception:
        # Non-fatal; downstream will still proceed
        return


def build_fusion_outputs() -> None:
    # For each disaster, gather satellite files and corresponding crowd embeddings
    disasters = ["earthquake", "flood", "hurricane"]
    for d in disasters:
        sat_dir = SAT_OUT_DIR / d
        sat_files: List[str] = []
        if sat_dir.exists():
            sat_files = [p.as_posix() for p in sorted(sat_dir.glob("*.png"))]

        text_path = CRD_OUT_DIR / f"{d}_text_embeddings.npy"
        img_path = CRD_OUT_DIR / f"{d}_image_embeddings.npy"
        text_emb = np.load(text_path) if text_path.exists() else np.zeros((0, 768), dtype=np.float32)
        img_emb = np.load(img_path) if img_path.exists() else np.zeros((0, 512), dtype=np.float32)

        out_npz = FUSION_OUT_DIR / f"{d}.npz"
        np.savez_compressed(
            out_npz,
            satellite_files=np.array(sat_files),
            text_embeddings=text_emb,
            image_embeddings=img_emb,
        )


def convert_tif_to_jpeg(tif_path: Path, out_dir: Path) -> Optional[Path]:
    """Convert a GeoTIFF to JPEG format for visualization."""
    if rasterio is None:
        print("Warning: rasterio not available, skipping TIF conversion")
        return None
    
    try:
        # Read GeoTIFF as displayable RGB array
        with rasterio.open(tif_path) as src:
            count = src.count
            # Read a reasonable resolution for faster conversion
            scale = 1
            if max(src.width, src.height) > 2048:
                scale = max(src.width, src.height) / 2048.0
            out_height = int(src.height / scale)
            out_width = int(src.width / scale)

            if count >= 3:
                # Read first 3 bands as RGB
                data = src.read(
                    indexes=(1, 2, 3),
                    out_shape=(3, out_height, out_width),
                    resampling=Resampling.bilinear,
                )
            elif count == 2:
                data = src.read(
                    indexes=(1, 2),
                    out_shape=(2, out_height, out_width),
                    resampling=Resampling.bilinear,
                )
            else:  # count == 1
                data = src.read(
                    indexes=1,
                    out_shape=(out_height, out_width),
                    resampling=Resampling.bilinear,
                )

        # Convert to float for scaling
        arr = data.astype(np.float32)
        if arr.ndim == 2:  # grayscale
            arr = arr[None, ...]  # make it 1xHxW

        # Percentile-based contrast stretching per band
        stretched = []
        for b in arr:
            # Guard against NaNs
            finite = np.isfinite(b)
            if not np.any(finite):
                stretched.append(np.zeros_like(b, dtype=np.uint8))
                continue
            vmin = np.percentile(b[finite], 2)
            vmax = np.percentile(b[finite], 98)
            if vmax <= vmin:
                vmax = vmin + 1.0
            bn = np.clip((b - vmin) / (vmax - vmin), 0, 1)
            stretched.append((bn * 255.0).astype(np.uint8))
        stretched = np.stack(stretched, axis=0)

        # If only 1 or 2 bands, expand to 3-channel RGB
        if stretched.shape[0] == 1:
            stretched = np.repeat(stretched, 3, axis=0)
        elif stretched.shape[0] == 2:
            stretched = np.concatenate([stretched, stretched[:1, ...]], axis=0)

        # CHW -> HWC
        rgb = np.transpose(stretched[:3, ...], (1, 2, 0))
        
        # Save as JPEG
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / (tif_path.stem + ".jpg")
        Image.fromarray(rgb).save(out_path, quality=90)
        return out_path
        
    except (RasterioIOError, ValueError) as e:
        print(f"Error converting {tif_path}: {e}")
        return None

def convert_satellite_tifs_to_jpeg() -> None:
    """Convert all satellite TIF files to JPEG format for visualization."""
    base = Path("data") / "satellite"
    if not base.exists():
        print("data/satellite not found")
        return
    
    total = 0
    ok = 0
    errors = 0
    
    for disaster in ("earthquake", "flood", "hurricane"):
        in_dir = base / disaster
        out_dir = base / (disaster + "_jpeg")
        if not in_dir.exists():
            continue
        
        tifs = list(in_dir.glob("*.tif"))
        print(f"Converting {len(tifs)} GeoTIFFs in {in_dir} -> {out_dir}")
        
        for tif in tifs:
            total += 1
            result = convert_tif_to_jpeg(tif, out_dir)
            if result:
                ok += 1
            else:
                errors += 1
    
    print(f"TIF to JPEG conversion complete. Converted {ok}/{total}. Errors: {errors}")

def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess satellite (xBD) and crowd (CrisisMMD) data for fusion")
    parser.add_argument("--xbd_csv", type=str, default="cleaned_xbd.csv", help="Path to cleaned_xbd.csv")
    parser.add_argument("--crisis_csv", type=str, default="cleaned_crisismmd.csv", help="Path to cleaned_crisismmd.csv")
    parser.add_argument("--size", type=int, default=IMAGE_SIZE, help="Output image size for satellite differencing")
    parser.add_argument("--convert_tifs", action="store_true", help="Convert TIF files to JPEG")
    args = parser.parse_args()

    # Ensure output directories
    ensure_dirs()

    # Convert TIFs to JPEG if requested
    if args.convert_tifs:
        print("Converting TIF files to JPEG...")
        convert_satellite_tifs_to_jpeg()

    desired_size = int(args.size)

    process_satellite(Path(args.xbd_csv), desired_size)
    # Generate credibility CSV before building rowwise embeddings so training can use numeric scores
    write_credibility_csv_from_crisis(Path(args.crisis_csv))
    process_crowd(Path(args.crisis_csv))
    build_fusion_outputs()

    print(f"Saved satellite outputs to: {SAT_OUT_DIR}")
    print(f"Saved crowd embeddings to: {CRD_OUT_DIR}")
    print(f"Saved fusion files to: {FUSION_OUT_DIR}")


if __name__ == "__main__":
    main()


