#!/bin/bash
# Train RESCO's IDQN as in the paper: 100 episodes, 5 runs for each map. Takes about 20 hours of processor time.
cd "$(dirname "$0")/data/RESCO/resco_benchmark" || exit 1
NETS="$PWD/../../networks"
for run in 0 1 2 3 4; do
  for map in ingolstadt21 cologne8 ingolstadt7 cologne3 cologne1 ingolstadt1; do
    mkdir -p "$NETS/IDQN-$map-$run"
    python main.py "@$map" @IDQN episodes:100 save_model:True flow:0 delete_episode_logs:False "log_dir:$NETS/IDQN-$map-$run"
  done
done
