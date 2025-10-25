import argparse
import csv
import json
import os
import re
import shutil
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


ALLOWED_DISASTERS = {"earthquake", "flood", "hurricane"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


@dataclass
class XbdRecord:
    disaster_type: str
    pre_image_path: str
    post_image_path: str
    label_path: str


def ensure_folder_structure(base_dir: Path) -> None:
    satellite = base_dir / "data" / "satellite"
    crowd = base_dir / "data" / "crowd"
    for root in (satellite, crowd):
        root.mkdir(parents=True, exist_ok=True)
        for d in ALLOWED_DISASTERS:
            (root / d).mkdir(parents=True, exist_ok=True)


def copy_file_unique(src: Path, dst_dir: Path, preferred_name: Optional[str] = None) -> Optional[Path]:
    try:
        dst_dir.mkdir(parents=True, exist_ok=True)
        if preferred_name:
            base = Path(preferred_name).stem
            ext = Path(preferred_name).suffix or src.suffix
        else:
            base = src.stem
            ext = src.suffix
        candidate = dst_dir / f"{base}{ext}"
        counter = 1
        while candidate.exists():
            candidate = dst_dir / f"{base}_{counter}{ext}"
            counter += 1
        shutil.copy2(src, candidate)
        return candidate
    except Exception:
        return None


def extract_xbd_images(records: List[XbdRecord], base_dir: Path) -> Tuple[int, int]:
    copied_pre = 0
    copied_post = 0
    for r in records:
        sat_dir = base_dir / "data" / "satellite" / r.disaster_type
        pre_src = Path(r.pre_image_path)
        post_src = Path(r.post_image_path)
        if pre_src.exists():
            name = f"{pre_src.stem}_pre{pre_src.suffix}"
            if copy_file_unique(pre_src, sat_dir, preferred_name=name):
                copied_pre += 1
        if post_src.exists():
            name = f"{post_src.stem}_post{post_src.suffix}"
            if copy_file_unique(post_src, sat_dir, preferred_name=name):
                copied_post += 1
    return copied_pre, copied_post


def find_row_disaster(row: Dict[str, str]) -> Optional[str]:
    for k, v in row.items():
        if k.lower() == "event_type":
            value = (v or "").strip().lower()
            if value in ALLOWED_DISASTERS:
                return value
    return None


def find_row_image_candidates(row: Dict[str, str]) -> List[str]:
    candidates: List[str] = []
    for k, v in row.items():
        if not isinstance(v, str):
            continue
        lower_k = k.lower()
        lower_v = v.lower()
        if any(ext in lower_v for ext in IMAGE_EXTENSIONS) or any(word in lower_k for word in ("image", "img", "photo", "media")):
            candidates.append(v)
    return candidates


def resolve_image_path(crisis_root: Path, value: str) -> Optional[Path]:
    # Try as absolute or relative path
    p = Path(value)
    if p.exists():
        return p
    p2 = crisis_root / value
    if p2.exists():
        return p2
    # Fallback: search by basename
    basename = Path(value).name
    if basename:
        found = list(crisis_root.rglob(basename))
        if found:
            return found[0]
    return None


def extract_crisismmd_images(crisis_root: Path, headers: List[str], rows: List[Dict[str, str]], base_dir: Path) -> int:
    copied = 0
    for row in rows:
        disaster = find_row_disaster(row)
        if disaster is None:
            continue
        crowd_dir = base_dir / "data" / "crowd" / disaster
        for cand in find_row_image_candidates(row):
            src = resolve_image_path(crisis_root, cand)
            if src and src.suffix.lower() in IMAGE_EXTENSIONS and src.exists():
                new_name = f"{src.stem}{src.suffix}"
                if copy_file_unique(src, crowd_dir, preferred_name=new_name):
                    copied += 1
    return copied


def is_archive(path: Path) -> bool:
    return path.suffix in {".gz", ".tgz", ".tar"}


def safe_extract_tar(archive_path: Path, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:*") as tf:
        def is_within_directory(directory: str, target: str) -> bool:
            abs_directory = os.path.abspath(directory)
            abs_target = os.path.abspath(target)
            return os.path.commonprefix([abs_directory, abs_target]) == abs_directory

        for member in tf.getmembers():
            member_path = os.path.join(dest_dir.as_posix(), member.name)
            if not is_within_directory(dest_dir.as_posix(), member_path):
                raise Exception("Attempted Path Traversal in Tar File")
        tf.extractall(dest_dir)
    return dest_dir


def maybe_extract_dataset(input_path: Path, work_dir: Path) -> Path:
    if input_path.is_dir():
        return input_path
    if input_path.is_file() and is_archive(input_path):
        target = work_dir / (input_path.stem.replace(".tar", "") + "_extracted")
        if target.exists():
            return target
        return safe_extract_tar(input_path, target)
    raise FileNotFoundError(f"Input path not found or unsupported: {input_path}")


def discover_files(root: Path, patterns: Iterable[str]) -> List[Path]:
    results: List[Path] = []
    for pattern in patterns:
        results.extend(root.rglob(pattern))
    return results


def infer_disaster_from_path(path: Path) -> Optional[str]:
    tokens = re.split(r"[/\\_\-]", path.as_posix().lower())
    # Map common aliases seen in dataset names
    alias_map = {
        "flooding": "flood",
        "floods": "flood",
        "quake": "earthquake",
        "eq": "earthquake",
        "hurricanes": "hurricane",
    }
    for t in tokens:
        if t in ALLOWED_DISASTERS:
            return t
        if t in alias_map and alias_map[t] in ALLOWED_DISASTERS:
            return alias_map[t]
    return None


def read_disaster_from_label(label_path: Path) -> Optional[str]:
    try:
        with open(label_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # Common xBD structure has either top-level or nested metadata
        meta = data.get("metadata") or data
        for key in ("disaster_type", "disaster"):  # try likely keys
            if key in meta and isinstance(meta[key], str):
                value = meta[key].strip().lower()
                if value in ALLOWED_DISASTERS:
                    return value
        # Sometimes stored in features/metadata
        if "features" in data and isinstance(data["features"], list):
            for feat in data["features"]:
                props = feat.get("properties") or {}
                value = (props.get("disaster_type") or props.get("disaster") or "").strip().lower()
                if value in ALLOWED_DISASTERS:
                    return value
    except Exception:
        return None
    return None


def pair_xbd_images_and_labels(xbd_root: Path) -> List[XbdRecord]:
    # Search for pre images (xBD pattern)
    pre_images = [p for p in xbd_root.rglob("*_pre_disaster.*") if p.suffix.lower() in IMAGE_EXTENSIONS]
    # Fallback for xView2-like naming: *_pre.* paired with *_post.*
    if not pre_images:
        pre_images = [p for p in xbd_root.rglob("*_pre.*") if p.suffix.lower() in IMAGE_EXTENSIONS]
    records: List[XbdRecord] = []
    for pre in pre_images:
        if "_pre_disaster" in pre.stem:
            post = Path(str(pre).replace("_pre_disaster", "_post_disaster"))
        else:
            post = Path(str(pre).replace("_pre", "_post"))
        if not post.exists():
            continue
        # Labels often share basename with post image and live under labels/
        # Try several heuristics to locate matching JSON
        candidate_basenames = [
            post.stem,
            pre.stem,
            post.stem.replace("_post_disaster", ""),
            pre.stem.replace("_pre_disaster", ""),
        ]
        label_path: Optional[Path] = None
        # Search near image directories
        for parent in {post.parent, pre.parent, xbd_root}:
            for name in candidate_basenames:
                cand = parent / f"{name}.json"
                if cand.exists():
                    label_path = cand
                    break
            if label_path:
                break
        # If not found, search typical labels directories
        if label_path is None:
            for labels_dir_name in ("labels", "label", "annotations", "json"):
                for name in candidate_basenames:
                    cand = xbd_root / labels_dir_name / f"{name}.json"
                    if cand.exists():
                        label_path = cand
                        break
                if label_path:
                    break
        # Final fallback: search anywhere under root
        if label_path is None:
            for name in candidate_basenames:
                found = list(xbd_root.rglob(f"{name}.json"))
                if found:
                    label_path = found[0]
                    break
        if label_path is None or not label_path.exists():
            continue

        disaster = read_disaster_from_label(label_path) or infer_disaster_from_path(pre) or infer_disaster_from_path(label_path)
        if disaster is None or disaster not in ALLOWED_DISASTERS:
            continue

        records.append(
            XbdRecord(
                disaster_type=disaster,
                pre_image_path=str(pre.resolve()),
                post_image_path=str(post.resolve()),
                label_path=str(label_path.resolve()),
            )
        )
    return records


def copy_satellite_by_path_tokens(xbd_root: Path, base_dir: Path) -> Tuple[int, int]:
    copied_pre = 0
    copied_post = 0
    images = [p for p in xbd_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    for img in images:
        disaster = infer_disaster_from_path(img)
        if disaster is None:
            continue
        sat_dir = base_dir / "data" / "satellite" / disaster
        name = img.name
        # Try to tag pre/post if visible in name or parent path
        lower = img.as_posix().lower()
        if any(tag in lower for tag in ["pre_disaster", "_pre.", "/pre/", "-pre", " pre "]):
            if copy_file_unique(img, sat_dir, preferred_name=name):
                copied_pre += 1
        elif any(tag in lower for tag in ["post_disaster", "_post.", "/post/", "-post", " post "]):
            if copy_file_unique(img, sat_dir, preferred_name=name):
                copied_post += 1
        else:
            # Unknown phase; copy anyway as post bucket to not miss data
            if copy_file_unique(img, sat_dir, preferred_name=name):
                copied_post += 1
    return copied_pre, copied_post


def write_xbd_csv(records: List[XbdRecord], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["disaster_type", "pre_image_path", "post_image_path", "label_path"])
        for r in records:
            writer.writerow([r.disaster_type, r.pre_image_path, r.post_image_path, r.label_path])


def filter_crisismmd_rows(crisis_root: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    # Scan CSV/TSV files, filter by event_type, and return combined header and rows
    csv_paths = list(crisis_root.rglob("*.csv")) + list(crisis_root.rglob("*.tsv"))
    all_rows: List[Dict[str, str]] = []
    header_keys: List[str] = []
    header_set = set()
    for csv_path in csv_paths:
        try:
            with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
                sample = f.read(2048)
                f.seek(0)
                delimiter = None
                try:
                    sniff = csv.Sniffer().sniff(sample)
                    delimiter = sniff.delimiter
                except Exception:
                    delimiter = "\t" if csv_path.suffix.lower() == ".tsv" else ","
                reader = csv.DictReader(f, delimiter=delimiter)
                if not reader.fieldnames:
                    continue
                # locate event_type column case-insensitively
                lower_to_orig = {c.lower(): c for c in reader.fieldnames}
                event_col = lower_to_orig.get("event_type")
                if not event_col:
                    continue
                for row in reader:
                    value = (row.get(event_col) or "").strip().lower()
                    # Normalize common aliases
                    if value in {"flooding", "floods"}:
                        value = "flood"
                    if value in {"quake", "eq"}:
                        value = "earthquake"
                    if value in {"hurricanes"}:
                        value = "hurricane"
                    if value in ALLOWED_DISASTERS:
                        row_copy = dict(row)
                        row_copy["_source_csv"] = str(csv_path.resolve())
                        all_rows.append(row_copy)
                        for k in row_copy.keys():
                            if k not in header_set:
                                header_set.add(k)
                                header_keys.append(k)
        except Exception:
            continue
    return header_keys, all_rows


def discover_crisismmd_images_by_path(crisis_root: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    images = [p for p in crisis_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    for img in images:
        dis = infer_disaster_from_path(img)
        if dis is None or dis not in ALLOWED_DISASTERS:
            continue
        rows.append({
            "event_type": dis,
            "image_path": str(img.resolve()),
            "_source_csv": "_path_discovery"
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean xBD and CrisisMMD datasets for earthquake/flood/hurricane.")
    parser.add_argument("--xbd", type=str, required=True, help="Path to xBD root directory or archive (tar/tgz)")
    parser.add_argument("--crisismmd", type=str, required=True, help="Path to CrisisMMD root directory or archive (tar/tgz)")
    parser.add_argument("--out", type=str, default=".", help="Output base directory (will create data/ under this)")
    parser.add_argument("--work", type=str, default="datasets/_work", help="Working directory to extract archives")
    args = parser.parse_args()

    base_dir = Path(args.out).resolve()
    work_dir = Path(args.work).resolve()
    ensure_folder_structure(base_dir)

    # Prepare inputs (support archives or directories)
    xbd_input = maybe_extract_dataset(Path(args.xbd).resolve(), work_dir / "xbd")
    crisis_input = maybe_extract_dataset(Path(args.crisismmd).resolve(), work_dir / "crisismmd")

    # xBD pairing and CSV
    xbd_records = pair_xbd_images_and_labels(xbd_input)
    write_xbd_csv(xbd_records, base_dir / "cleaned_xbd.csv")
    # Copy satellite images into data/satellite/<disaster>
    copied_pre, copied_post = extract_xbd_images(xbd_records, base_dir)
    # Fallback if nothing paired
    if copied_pre == 0 and copied_post == 0:
        f_pre, f_post = copy_satellite_by_path_tokens(xbd_input, base_dir)
        copied_pre += f_pre
        copied_post += f_post

    # CrisisMMD filtering and CSV (csv module, no pandas)
    crisis_out = base_dir / "cleaned_crisismmd.csv"
    headers, rows = filter_crisismmd_rows(crisis_input)
    crisis_out.parent.mkdir(parents=True, exist_ok=True)
    with open(crisis_out, "w", newline="", encoding="utf-8") as f:
        if not headers:
            writer = csv.writer(f)
            writer.writerow(["event_type"])  # minimal header when none found
        else:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
    # Copy crowd images into data/crowd/<disaster>
    copied_crowd = extract_crisismmd_images(crisis_input, headers, rows, base_dir)

    print("Created:")
    print(f" - {base_dir / 'data'} (folder structure)")
    print(f" - {base_dir / 'cleaned_xbd.csv'} ({len(xbd_records)} rows)")
    print(f" - {crisis_out} ({len(rows)}) rows")
    print("Copied:")
    print(f" - Satellite pre images: {copied_pre}")
    print(f" - Satellite post images: {copied_post}")
    print(f" - Crowd images: {copied_crowd}")


if __name__ == "main":
    # Support running via double-click on some systems
    try:
        main()
    except SystemExit:
        pass

# Standard entry point
if __name__ == "__main__":
    main()


