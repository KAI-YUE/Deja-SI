# German traffic signs (GTSRB)

Which of 43 traffic signs is in the photo? A small program with no neural network.

## Results

| System | Neural | 12,630 test photos | Wrong |
|---|---|---:|---:|
| Linear classifier on edge features ([2012 paper](https://doi.org/10.1016/j.neunet.2012.02.016)) | no | 95.68 | 546 |
| Random forests | no | 96.14 | 488 |
| Multi-scale CNN | yes | 98.31 | 213 |
| People, average | | 98.84 | 147 |
| Best person | | 99.22 | 99 |
| **This program** | **no** | **99.27** | **92** |
| Contest winner, a committee of CNNs | yes | 99.46 | 68 |
| Our opponent, five small CNNs ([`rival.py`](rival.py)) | yes | 99.64 | 45 |

The photos show each physical sign about 30 times, and its photos tend to be wrong together. Gaps of less than about half a point between systems that were not compared photo by photo may be chance. So this program is clearly ahead of the two older non-neural systems and level with the best person. Our opponent is ahead of it: 78 photos are wrong only here, 31 only there.

### Harder photos

Near 99% there is little left to tell systems apart, so the same test photos were also made harder in five ways ([`hard.py`](hard.py)).

| | Program, one look | Program | CNNs | CNNs, looking again |
|---|---:|---:|---:|---:|
| Normal | 99.20 | 99.27 | 99.64 | 99.46 |
| Dark | 85.9 | 86.3 | 89.7 | 92.2 |
| Fog | 89.3 | 89.7 | 94.1 | 95.8 |
| Blur | 90.8 | 90.8 | 90.1 | 89.4 |
| Partly covered | 74.3 | 73.9 | 77.3 | 75.4 |
| Tilted and shifted | 78.6 | 95.2 | 94.0 | 98.7 |

The CNNs stand up better to dark and fog. Looking again from other angles repairs most tilted signs, for both.

## How it works

1. [`features.py`](features.py): edges by direction, colours, and a closer look at the picture or number in the middle.
2. [`model.py`](model.py): compares a sign with signs already seen, by kernel ridge regression. Training signs are also turned, shifted and, where that makes a valid sign, mirrored: a left turn becomes a right turn.
3. When the first look is not sure, it tries 14 other poses and takes one that is much surer.

In cross-validation, edges alone give 96.6, more scales and colours 97.4, similarity with altered and mirrored signs 98.7, and the closer look at the middle 99.4.

## Run

```bash
pip install -r requirements.txt
./get_data.sh
python crossval.py
python crossval_rival.py
python evaluate.py
```

PyTorch trains the opponent. The program itself uses it only for matrix algebra. Use a graphics card with 16 GB.

## Protocol

- The training set has 39,209 photos of 1,307 physical signs. All photos of a sign stay in one cross-validation fold.
- The program and its opponent were committed before any test score. The test photos were scored once.
- Both are five models that each saw four fifths of the signs, and add up their scores.
- The strengths of the harder photos were fixed before any result. The second look was added after tilted training photos showed the need for it, so the tilted row flatters it.
- The opponent was trained with one setting and not tuned.
- Strong results with hand-made features are not new: [98.65% was reported in 2013](https://ieeexplore.ieee.org/document/6778312). Here an LLM wrote the features.
- The photos are not stored here. `get_data.sh` fetches them from the official archive.

## Credits

Data: J. Stallkamp, M. Schlipsing, J. Salmen and C. Igel, *Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition*, Neural Networks 2012. Claude Opus 5.6 wrote the code and this text, directed by KAI-YUE.
