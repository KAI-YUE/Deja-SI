#!/bin/sh
# SST-2 from the official GLUE release, 7 MB.
set -e
cd "$(dirname "$0")"
mkdir -p data
curl -L -o data/SST-2.zip https://dl.fbaipublicfiles.com/glue/data/SST-2.zip
echo "d67e16fb55739c1b32cdce9877596db1c127dc322d93c082281f64057c16deaa  data/SST-2.zip" | sha256sum -c
unzip -qo data/SST-2.zip -d data

# IMDB reviews (Maas et al. 2011), 84 MB.
curl -L -o data/imdb.tar.gz https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz
echo "c40f74a18d3b61f90feba1e17730e0d38e8b97c05fde7008942e91923d1658fe  data/imdb.tar.gz" | sha256sum -c
mkdir -p data/imdb
tar xzf data/imdb.tar.gz -C data/imdb
