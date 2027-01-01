#!/bin/sh
# Fetch the public system with its 40 networks, at a fixed version.
set -e
cd "$(dirname "$0")"
[ -d data/HorizontalCAS ] || git clone -q https://github.com/sisl/HorizontalCAS data/HorizontalCAS
git -C data/HorizontalCAS checkout -q bc56a28cfe70b0486b6875deacfda947500bddcb
