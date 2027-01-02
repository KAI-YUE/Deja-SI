#!/bin/sh
# Fetch RESCO (110 MB), at the version used here, and install it.
set -e
cd "$(dirname "$0")"
mkdir -p data
[ -d data/RESCO ] || git clone https://github.com/Pi-Star-Lab/RESCO data/RESCO
git -C data/RESCO checkout -q f1ed9a17
pip install -r requirements.txt -e data/RESCO
