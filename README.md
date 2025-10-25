## Post-Disaster Damage Assessment — Real Dataset Implementation

This repository contains a complete post-disaster management system trained exclusively on real data from:
- **xBD Dataset**: Satellite imagery for pre/post disaster damage assessment
- **CrisisMMD Dataset**: Crowd-sourced social media data (tweets, images) from disaster events

**Data Integrity**: All models, visualizations, and recommendations are based on authentic disaster data. No sample or synthetic data is used in the core training pipeline.

### Folder inputs (expected)
- Place or reference your datasets as archives or extracted folders.
  - `xBD`: may be a root folder or a tar/tgz archive.
  - `CrisisMMD`: may be a root folder or a tar/tgz archive.

### Outputs created
- `data/` folder structure with `satellite/` and `crowd/` subfolders for each disaster type.
- `cleaned_xbd.csv` with columns: `disaster_type, pre_image_path, post_image_path, label_path`.
- `cleaned_crisismmd.csv` containing rows where `event_type` ∈ {earthquake, flood, hurricane}.

### Install
```bash
pip install -r requirements.txt
```

### Usage
```bash
python clean_data.py --xbd "datasets/xview2_geotiff.tgz" \
                     --crisismmd "datasets/CrisisMMD_v2.0.tar.gz" \
                     --out . \
                     --work datasets/_work
```

You can also pass extracted directories instead of archives to `--xbd` or `--crisismmd`.

### Notes
- The script pairs xBD `*_pre_disaster.*` images with corresponding `*_post_disaster.*` images and attempts to find matching JSON labels via several heuristics.
- Disaster type is read from labels when available; otherwise inferred from file paths.
- `CrisisMMD` filtering scans all CSV files under the provided root and filters rows by `event_type`.


