#!/bin/sh
# Fetch the official GTSRB files (365 MB) and check them.
set -e
cd "$(dirname "$0")"
mkdir -p data
cd data
for f in Training_Images Test_Images Test_GT; do
  f="GTSRB_Final_$f.zip"
  [ -f "$f" ] || { curl -fL -C - -o "$f.part" "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/$f" && mv "$f.part" "$f"; }
done
sha256sum -c ../data.sha256
