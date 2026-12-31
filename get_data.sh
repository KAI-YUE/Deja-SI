#!/bin/sh
# SST-2 from the official GLUE release, 7 MB.
set -e
cd "$(dirname "$0")"
mkdir -p data
curl -L -o data/SST-2.zip https://dl.fbaipublicfiles.com/glue/data/SST-2.zip
echo "d67e16fb55739c1b32cdce9877596db1c127dc322d93c082281f64057c16deaa  data/SST-2.zip" | sha256sum -c
unzip -qo data/SST-2.zip -d data
