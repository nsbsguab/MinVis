#!/usr/bin/env bash
# Download LVIS v1 annotations + COCO 2017 images (LVIS uses COCO images)
# Usage: bash scripts/download_lvis.sh [data_root]
# Default data_root: data/lvis

set -e
DATA_ROOT="${1:-data/lvis}"
mkdir -p "$DATA_ROOT"

echo "=== Downloading LVIS v1 annotations ==="
cd "$DATA_ROOT"

# LVIS v1 annotations (official links, ~880MB total)
wget -c "https://s3-us-west-2.amazonaws.com/dl.fbaipublicfiles.com/LVIS/lvis_v1_train.json.zip"
wget -c "https://s3-us-west-2.amazonaws.com/dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip"
unzip -n lvis_v1_train.json.zip
unzip -n lvis_v1_val.json.zip
rm -f lvis_v1_train.json.zip lvis_v1_val.json.zip

echo "=== Downloading COCO 2017 train images (18GB) ==="
# LVIS uses COCO 2017 images — no need to download separately if COCO already exists
wget -c "http://images.cocodataset.org/zips/train2017.zip"
unzip -n train2017.zip
rm -f train2017.zip

echo "=== Done. Structure ==="
echo "  $DATA_ROOT/"
echo "  ├── lvis_v1_train.json"
echo "  ├── lvis_v1_val.json"
echo "  └── train2017/ (118k images)"
