#!/bin/sh
# Fetch PTB-XL 1.0.3 (1.7 GB) from PhysioNet and check the files used here.
set -e
cd "$(dirname "$0")"
mkdir -p data
cd data
[ -f ptbxl.zip ] || { curl -fL -C - -o ptbxl.zip.part "https://physionet.org/content/ptb-xl/get-zip/1.0.3/" && mv ptbxl.zip.part ptbxl.zip; }
unzip -q -o ptbxl.zip "*/records100/*" "*/*.csv" "*/LICENSE.txt" "*/SHA256SUMS.txt"
cd ptb-xl*/
grep -E "records100|csv" SHA256SUMS.txt | sha256sum -c --quiet
echo "data checked"
