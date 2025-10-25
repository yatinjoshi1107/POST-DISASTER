import argparse
import csv
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import torchvision.models as models
import torchvision.transforms as T


PREPROCESSED_ROOT = Path("preprocessed")
SAT_OUT_DIR = PREPROCESSED_ROOT / "satellite"
CRD_OUT_DIR = PREPROCESSED_ROOT / "crowd"
FUSION_OUT_DIR = PREPROCESSED_ROOT / "fusion"
MODELS_DIR = Path("models")


DISASTERS = ("earthquake", "flood", "hurricane")
CLASS_NAMES = ("no_damage", "minor_damage", "major_damage", "destroyed")
 
# Fixed credibility cutoff
CREDIBILITY_THRESHOLD = 0.65


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def map_damage_to_label(damage: str) -> Optional[int]:
    d = (damage or "").strip().lower()
    if d in {"no-damage", "no_damage", "none", "no damage"}:
        return 0
    if d in {"minor-damage", "minor_damage", "minor", "low"}:
        return 1
    if d in {"major-damage", "major_damage", "major", "severe"}:
        return 2
    if d in {"destroyed", "complete", "collapsed"}:
        return 3
    return None


def read_image_label_from_json(label_path: Path) -> Optional[int]:
    try:
        with open(label_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None

    # xBD-style: features can be a list OR dict with coordinate keys (e.g., {"lng_lat": [...], "xy": [...]})
    # Extract damage label from properties.damage/subtype/damage_type across any contained features
    counts = {0: 0, 1: 0, 2: 0, 3: 0}
    feats = data.get("features") if isinstance(data, dict) else None
    feature_iter = []
    if isinstance(feats, list):
        feature_iter = feats
    elif isinstance(feats, dict):
        # Common xBD JSON stores features under coordinate systems
        for key in ("lng_lat", "xy"):
            arr = feats.get(key)
            if isinstance(arr, list):
                feature_iter.extend(arr)
    # Tally labels from any discovered feature objects
    for feat in feature_iter:
        props = feat.get("properties") if isinstance(feat, dict) else None
        if not isinstance(props, dict):
            continue
        dmg = props.get("damage") or props.get("subtype") or props.get("damage_type")
        label = map_damage_to_label(dmg)
        if label is not None:
            counts[label] += 1
    # Fallback: sometimes metadata has a dominant class
    meta = data.get("metadata") if isinstance(data, dict) else None
    if sum(counts.values()) == 0 and isinstance(meta, dict):
        dmg = meta.get("dominant_damage") or meta.get("damage")
        label = map_damage_to_label(dmg)
        if label is not None:
            counts[label] += 1

    if sum(counts.values()) == 0:
        return None
    # Majority label
    return max(counts.items(), key=lambda kv: kv[1])[0]


def build_satellite_samples(cleaned_xbd_csv: Path) -> List[Tuple[str, Path, int]]:
    samples: List[Tuple[str, Path, int]] = []
    if not cleaned_xbd_csv.exists():
        return samples
    with open(cleaned_xbd_csv, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for r in reader:
            dis = (r.get("disaster_type") or "").strip().lower()
            pre = Path(r.get("pre_image_path") or "")
            post = Path(r.get("post_image_path") or "")
            lbl = Path(r.get("label_path") or "")
            if not pre.exists() or not post.exists() or not lbl.exists():
                continue
            y = read_image_label_from_json(lbl)
            if y is None:
                continue
            # Locate preprocessed diff output file
            out_name = f"{pre.stem}_to_{post.stem}_diff.png"
            diff_path = SAT_OUT_DIR / (dis or "unknown") / out_name
            if not diff_path.exists():
                # fallback to any disaster folder
                cand = list(SAT_OUT_DIR.rglob(out_name))
                diff_path = cand[0] if cand else diff_path
            if not diff_path.exists():
                continue
            samples.append((dis, diff_path, y))
    return samples


def build_satellite_samples_from_preprocessed(geotiff_root: Path = Path("datasets") / "geotiffs") -> List[Tuple[str, Path, int]]:
    samples: List[Tuple[str, Path, int]] = []
    # Iterate over preprocessed diffs and find corresponding JSON by post basename
    for dis in DISASTERS:
        sat_dir = SAT_OUT_DIR / dis
        if not sat_dir.exists():
            continue
        for diff_path in sat_dir.glob("*_diff.png"):
            name = diff_path.name
            # Expect pattern: <pre>_pre_disaster_to_<post>_post_disaster_diff.png
            if "_to_" not in name or "_post_disaster" not in name:
                continue
            try:
                post_part = name.split("_to_")[-1]
                post_stem = post_part.replace("_diff.png", "")
                # post_stem includes _post_disaster
                json_name = f"{post_stem}.json"
                # Search JSON under geotiffs
                candidates = list(geotiff_root.rglob(json_name))
                if not candidates:
                    # sometimes labels live under labels/
                    candidates = list(geotiff_root.rglob("labels/" + json_name))
                if not candidates:
                    continue
                lbl = candidates[0]
                y = read_image_label_from_json(lbl)
                if y is None:
                    continue
                samples.append((dis, diff_path, y))
            except Exception:
                continue
    return samples


def extract_sat_features(image_paths: List[Path], device: torch.device) -> np.ndarray:
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Identity()
    model = model.to(device)
    model.eval()
    transform = T.Compose(
        [T.Resize((224, 224)), T.ToTensor(), T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]
    )
    feats: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(image_paths), 32):
            batch_paths = image_paths[i : i + 32]
            imgs = []
            for p in batch_paths:
                try:
                    im = Image.open(p).convert("RGB")
                    imgs.append(transform(im))
                except Exception:
                    imgs.append(torch.zeros(3, 224, 224))
            inp = torch.stack(imgs, dim=0).to(device)
            out = model(inp).detach().cpu().numpy().astype(np.float32)
            feats.append(out)
    return np.concatenate(feats, axis=0) if feats else np.zeros((0, 512), dtype=np.float32)


def load_crisis_texts_with_labels(crisis_csv: Path) -> Dict[str, Tuple[List[str], Optional[List[int]]]]:
    result: Dict[str, Tuple[List[str], Optional[List[int]]]] = {d: ([], None) for d in DISASTERS}
    if not crisis_csv.exists():
        return result
    with open(crisis_csv, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return result
        lower_map = {c.lower(): c for c in reader.fieldnames}
        text_cols = [c for k, c in lower_map.items() if k in {"tweet_text", "text", "cleaned_text", "content", "full_text", "message"}]
        event_col = lower_map.get("event_type")
        cred_col = lower_map.get("credibility") or lower_map.get("information_credibility") or lower_map.get("rumor") or lower_map.get("veracity")

        # Precreate label arrays lazily
        texts_map: Dict[str, List[str]] = {d: [] for d in DISASTERS}
        labels_map: Dict[str, List[int]] = {d: [] for d in DISASTERS}
        have_labels = False
        for row in reader:
            dis = (row.get(event_col) or "").strip().lower() if event_col else ""
            if dis not in texts_map:
                continue
            val = ""
            for c in text_cols:
                v = row.get(c) or ""
                if v:
                    val = v
                    break
            if not val:
                continue
            texts_map[dis].append(val)
            if cred_col:
                raw = (row.get(cred_col) or "").strip().lower()
                label = None
                if raw in {"credible", "true", "yes", "1"}:
                    label = 1
                elif raw in {"non-credible", "not_credible", "false", "no", "0", "rumor"}:
                    label = 0
                if label is not None:
                    labels_map[dis].append(label)
                    have_labels = True
        for d in DISASTERS:
            labs = labels_map[d] if have_labels and len(labels_map[d]) == len(texts_map[d]) and len(labels_map[d]) > 0 else None
            result[d] = (texts_map[d], labs)
    return result


def clean_text(text: str) -> str:
    import re
    text = text or ""
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"#\w+", " ", text)
    text = re.sub(r"@[A-Za-z0-9_]+", " ", text)
    text = re.sub(r"[\u263a-\U0001f645]", " ", text)
    text = re.sub(r"[^A-Za-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def bert_encode(texts: List[str], device: torch.device) -> np.ndarray:
    if not texts:
        return np.zeros((0, 768), dtype=np.float32)
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    model = AutoModel.from_pretrained("bert-base-uncased").to(device)
    model.eval()
    embs: List[np.ndarray] = []
    bs = 16
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            batch = [clean_text(t) for t in texts[i : i + bs]]
            toks = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            out = model(**toks).last_hidden_state[:, 0, :]
            embs.append(out.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(embs, axis=0)


def train_credibility_head(emb: np.ndarray, labels: np.ndarray, device: torch.device) -> nn.Module:
    model = nn.Sequential(nn.Linear(emb.shape[1], 1))
    model = model.to(device)
    x = torch.from_numpy(emb).to(device)
    y = torch.from_numpy(labels.astype(np.float32)).unsqueeze(1).to(device)
    criterion = nn.BCEWithLogitsLoss()
    opt = optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    for _ in range(10):
        opt.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        opt.step()
    model.eval()
    return model


def build_crowd_centroids(crisis_csv: Path, device: torch.device) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, float]]:
    data = load_crisis_texts_with_labels(crisis_csv)
    text_centroids: Dict[str, np.ndarray] = {}
    img_centroids: Dict[str, np.ndarray] = {}
    mean_cred: Dict[str, float] = {}

    for d in DISASTERS:
        texts, labels = data[d]
        emb = bert_encode(texts, device)
        if labels is not None and len(labels) == emb.shape[0] and emb.shape[0] > 0:
            head = train_credibility_head(emb, np.array(labels), device)
            with torch.no_grad():
                probs = torch.sigmoid(head(torch.from_numpy(emb).to(device))).squeeze(1).cpu().numpy()
        else:
            probs = np.ones((emb.shape[0],), dtype=np.float32) * 0.5
        # Weighted average for text embeddings
        if emb.shape[0] > 0:
            w = probs.reshape(-1, 1)
            text_centroids[d] = (emb * w).sum(axis=0) / (w.sum() + 1e-6)
            mean_cred[d] = float(probs.mean())
        else:
            text_centroids[d] = np.zeros((768,), dtype=np.float32)
            mean_cred[d] = 0.5

        # Crowd image embeddings from preprocessing (equal weights)
        img_path = CRD_OUT_DIR / f"{d}_image_embeddings.npy"
        if img_path.exists():
            img_emb = np.load(img_path)
            if img_emb.size > 0:
                img_centroids[d] = img_emb.mean(axis=0)
            else:
                img_centroids[d] = np.zeros((512,), dtype=np.float32)
        else:
            img_centroids[d] = np.zeros((512,), dtype=np.float32)

    return text_centroids, img_centroids, mean_cred


def _load_crowd_rowwise() -> Tuple[np.ndarray, np.ndarray, List[str], Optional[np.ndarray]]:
    idx_csv = CRD_OUT_DIR / "crowd_index.csv"
    txt_npy = CRD_OUT_DIR / "crowd_text_embeddings.npy"
    img_npy = CRD_OUT_DIR / "crowd_image_embeddings.npy"
    if not (idx_csv.exists() and txt_npy.exists() and img_npy.exists()):
        return (
            np.zeros((0, 768), dtype=np.float32),
            np.zeros((0, 512), dtype=np.float32),
            [],
            None,
        )
    disasters: List[str] = []
    cred_list: List[float] = []
    # Optional external numeric credibility map
    cred_map: Dict[Tuple[str, str], float] = {}
    ext_csv = CRD_OUT_DIR / "credibility.csv"
    if ext_csv.exists():
        try:
            with open(ext_csv, "r", encoding="utf-8", errors="ignore") as cf:
                creader = csv.DictReader(cf)
                for crow in creader:
                    ip = (crow.get("image_path") or "").strip()
                    dis = (crow.get("disaster_type") or "").strip().lower()
                    try:
                        score = float(crow.get("credibility") or "")
                    except Exception:
                        continue
                    if ip and dis in DISASTERS and 0.0 <= score <= 1.0:
                        cred_map[(ip, dis)] = score
        except Exception:
            cred_map = {}
    with open(idx_csv, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            disasters.append((row.get("disaster_type") or "").strip().lower())
            ip = (row.get("image_path") or "").strip()
            used = False
            if ip:
                key = (ip, disasters[-1])
                if key in cred_map:
                    cred_list.append(cred_map[key])
                    used = True
            if not used:
                num_str = (row.get("credibility") or "").strip()
                if num_str:
                    try:
                        val = float(num_str)
                        cred_list.append(val if 0.0 <= val <= 1.0 else -1.0)
                        used = True
                    except Exception:
                        used = False
            if not used:
                raw = (row.get("credibility_raw") or "").strip().lower()
                if raw in {"credible", "true", "yes", "1"}:
                    cred_list.append(1.0)
                elif raw in {"non-credible", "not_credible", "false", "no", "0", "rumor"}:
                    cred_list.append(0.0)
                else:
                    cred_list.append(-1.0)
    text_emb = np.load(txt_npy)
    img_emb = np.load(img_npy)
    cred_arr = np.array(cred_list, dtype=np.float32) if len(cred_list) == len(disasters) else None
    return text_emb, img_emb, disasters, cred_arr


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # a: (D,), b: (N, D) -> (N,)
    a_norm = a / (np.linalg.norm(a) + 1e-8)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
    return b_norm @ a_norm


def build_per_sample_crowd_features(
    sat_feats: np.ndarray,
    disasters: List[str],
    device: torch.device,
    top_k: int = 16,
    alpha: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Load rowwise crowd data
    txt_emb, img_emb, row_disasters, cred_arr = _load_crowd_rowwise()
    if img_emb.shape[0] == 0 or txt_emb.shape[0] == 0 or not row_disasters:
        # Fallback to zeros
        n = sat_feats.shape[0]
        return (
            np.zeros((n, 768), dtype=np.float32),
            np.zeros((n, 512), dtype=np.float32),
            np.full((n, 1), 0.5, dtype=np.float32),
        )

    # Use provided numeric credibility if available; otherwise default to 0.5
    if cred_arr is not None and (cred_arr >= 0).any():
        cred_scores = np.where(cred_arr >= 0, cred_arr, 0.5).astype(np.float32)
    else:
        cred_scores = np.full((txt_emb.shape[0],), 0.5, dtype=np.float32)

    # Precompute per-disaster indices
    dis_to_idx: Dict[str, np.ndarray] = {}
    for d in DISASTERS:
        dis_to_idx[d] = np.array([i for i, rd in enumerate(row_disasters) if rd == d], dtype=np.int64)

    pooled_text = np.zeros((sat_feats.shape[0], 768), dtype=np.float32)
    pooled_image = np.zeros((sat_feats.shape[0], 512), dtype=np.float32)
    pooled_cred = np.zeros((sat_feats.shape[0], 1), dtype=np.float32)

    # Build per-sample pools
    for i, dis in enumerate(disasters):
        idxs = dis_to_idx.get(dis, np.array([], dtype=np.int64))
        if idxs.size == 0:
            pooled_text[i] = 0.0
            pooled_image[i] = 0.0
            pooled_cred[i, 0] = 0.5
            continue
        # Apply credibility threshold filter first
        if cred_arr is not None:
            mask_keep = cred_scores[idxs] >= CREDIBILITY_THRESHOLD
            idxs = idxs[mask_keep]
            if idxs.size == 0:
                pooled_text[i] = 0.0
                pooled_image[i] = 0.0
                pooled_cred[i, 0] = 0.5
                continue
        # Similarities against image embeddings
        sims = _cosine_similarity(sat_feats[i], img_emb[idxs])  # (M,)
        if sims.size == 0:
            pooled_text[i] = 0.0
            pooled_image[i] = 0.0
            pooled_cred[i, 0] = 0.5
            continue
        top = np.argsort(-sims)[: min(top_k, sims.shape[0])]
        chosen = idxs[top]
        s = sims[top]
        # Softmax over similarities
        w_sim = np.exp(alpha * (s - s.max()))
        w_sim = w_sim / (w_sim.sum() + 1e-6)
        w_cred = cred_scores[chosen]
        # Combine weights
        w = w_sim * w_cred
        w = w / (w.sum() + 1e-6)

        pooled_text[i] = (txt_emb[chosen] * w[:, None]).sum(axis=0)
        pooled_image[i] = (img_emb[chosen] * w[:, None]).sum(axis=0)
        pooled_cred[i, 0] = float(w_cred.mean())

    return pooled_text, pooled_image, pooled_cred


def ensure_credibility_csv() -> None:
    """Ensure preprocessed/crowd/credibility.csv exists; derive from crowd_index.csv if missing."""
    idx_csv = CRD_OUT_DIR / "crowd_index.csv"
    out_csv = CRD_OUT_DIR / "credibility.csv"
    if not idx_csv.exists() or out_csv.exists():
        return
    try:
        with open(idx_csv, "r", encoding="utf-8", errors="ignore") as f, \
             open(out_csv, "w", newline="", encoding="utf-8") as o:
            reader = csv.DictReader(f)
            writer = csv.DictWriter(o, fieldnames=["image_path", "disaster_type", "credibility"])
            writer.writeheader()
            for row in reader:
                dis = (row.get("disaster_type") or "").strip().lower()
                if dis not in DISASTERS:
                    continue
                ip = (row.get("image_path") or "").strip()
                if not ip:
                    continue
                raw = (row.get("credibility_raw") or "").strip().lower()
                if raw in {"credible", "true", "yes", "1"}:
                    cred = 0.8
                elif raw in {"non-credible", "not_credible", "false", "no", "0", "rumor"}:
                    cred = 0.2
                else:
                    cred = 0.6
                writer.writerow({"image_path": ip, "disaster_type": dis, "credibility": f"{cred:.2f}"})
    except Exception:
        return


class FusionMLP(nn.Module):
    def __init__(self, in_dim: int, num_classes: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(1024, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_and_save(
    x: np.ndarray, y: np.ndarray, out_path: Path, epochs: int = 10, lr: float = 1e-3, seed: int = 42
) -> None:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 4
    model = FusionMLP(in_dim=x.shape[1], num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=lr)

    # Train/val split
    idx = np.arange(len(x))
    np.random.shuffle(idx)
    split = int(0.8 * len(idx))
    train_idx, val_idx = idx[:split], idx[split:]
    x_train, y_train = x[train_idx], y[train_idx]
    x_val, y_val = x[val_idx], y[val_idx]

    train_loader = DataLoader(TensorDataset(torch.from_numpy(x_train).float(), torch.from_numpy(y_train).long()), batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(x_val).float(), torch.from_numpy(y_val).long()), batch_size=128)

    best_val = -1.0
    best_state = None
    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            opt.step()
        # Val
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                logits = model(xb)
                preds = logits.argmax(dim=1)
                correct += int((preds == yb).sum().item())
                total += int(yb.numel())
        acc = correct / max(1, total)
        if acc > best_val:
            best_val = acc
            best_state = {"model": model.state_dict(), "val_acc": best_val}

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best_state or {"model": model.state_dict(), "val_acc": best_val}, out_path)


def validate_data_files(xbd_csv: Path, crisis_csv: Path) -> None:
    """Validate that required data files exist and contain real data."""
    if not xbd_csv.exists():
        raise FileNotFoundError(f"XBD CSV file not found: {xbd_csv}")
    if not crisis_csv.exists():
        raise FileNotFoundError(f"CrisisMMD CSV file not found: {crisis_csv}")
    
    # Check if CSV files have data
    with open(xbd_csv, 'r', encoding='utf-8', errors='ignore') as f:
        xbd_rows = sum(1 for _ in f) - 1  # Subtract header
    with open(crisis_csv, 'r', encoding='utf-8', errors='ignore') as f:
        crisis_rows = sum(1 for _ in f) - 1  # Subtract header
    
    if xbd_rows == 0:
        raise ValueError(f"XBD CSV file is empty: {xbd_csv}")
    if crisis_rows == 0:
        raise ValueError(f"CrisisMMD CSV file is empty: {crisis_csv}")
    
    print(f"✅ Data validation passed: {xbd_rows} XBD samples, {crisis_rows} CrisisMMD samples")

def main() -> None:
    parser = argparse.ArgumentParser(description="Reliability-aware fusion training")
    parser.add_argument("--xbd_csv", type=str, default="cleaned_xbd.csv")
    parser.add_argument("--crisis_csv", type=str, default="cleaned_crisismmd.csv")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Validate data files before training
    validate_data_files(Path(args.xbd_csv), Path(args.crisis_csv))

    # Build samples and satellite features
    samples = build_satellite_samples(Path(args.xbd_csv))
    if not samples:
        samples = build_satellite_samples_from_preprocessed(Path("datasets") / "geotiffs")
    if not samples:
        print("No satellite samples found to train on.")
        return
    disasters = [s[0] for s in samples]
    img_paths = [s[1] for s in samples]
    labels = np.array([s[2] for s in samples], dtype=np.int64)
    sat_feats = extract_sat_features(img_paths, device)  # (N, 512)

    # Ensure credibility CSV present for thresholding
    ensure_credibility_csv()
    # Per-sample, credibility-weighted pooling from crowd (rowwise embeddings)
    text_pool, img_pool, cred_pool = build_per_sample_crowd_features(sat_feats, disasters, device, top_k=16, alpha=10.0)

    # Assemble fused feature vectors
    X = np.concatenate([sat_feats, text_pool, img_pool, cred_pool], axis=1)

    out_path = MODELS_DIR / "reliability_fusion_model.pth"
    train_and_save(X.astype(np.float32), labels, out_path, epochs=args.epochs, lr=1e-3, seed=args.seed)
    print(f"Saved fusion model to: {out_path}")


if __name__ == "__main__":
    main()


