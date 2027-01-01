#!/bin/sh
# The simulator and the official code of the neural networks, both under the MIT licence.
set -e
cd "$(dirname "$0")/data" 2>/dev/null || { mkdir "$(dirname "$0")/data"; cd "$(dirname "$0")/data"; }
git clone https://github.com/med-air/SurRoL && git -C SurRoL checkout -q a903fa6de40b41e1cad12ddd2d4a6758ec78e817
git clone https://github.com/med-air/DEX && git -C DEX checkout -q 0307c64ff037d4de85eadf325ac542dfa938b265
