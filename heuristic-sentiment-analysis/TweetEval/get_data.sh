#!/bin/sh
# Tweet sentiment from the official TweetEval repository, 6.5 MB, at a fixed commit.
set -e
cd "$(dirname "$0")"
mkdir -p data
for f in train_text train_labels val_text val_labels test_text test_labels; do
  curl -fL -o data/$f.txt "https://raw.githubusercontent.com/cardiffnlp/tweeteval/4fbd22cd78421f05b1ecdb4fc5725bc7a7bd8f66/datasets/sentiment/$f.txt"
done
sha256sum -c data.sha256
