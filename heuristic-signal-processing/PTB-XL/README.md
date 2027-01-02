# Heart traces (PTB-XL)

What does a ten-second, 12-lead ECG show? A small program with no neural network.

## Results

Mean AUC over labels on the official test fold. 1 is perfect and 0.5 is guessing.

| System | Neural | All, 71 | Diagnosis, 44 | Subclass, 23 | Superclass, 5 | Form, 19 | Rhythm, 12 |
|---|---|---:|---:|---:|---:|---:|---:|
| Wavelets and a small network ([2020 benchmark](https://arxiv.org/abs/2004.13701)) | yes | 0.849 | 0.855 | 0.859 | 0.874 | 0.757 | 0.890 |
| Random forest on readings from commercial ECG software, Uni-G ([2023](https://doi.org/10.1038/s41597-023-02153-8)) | no | 0.875 | 0.907 | 0.886 | 0.921 | 0.803 | 0.945 |
| Best of six networks in the benchmark, chosen for each column | yes | 0.925 | 0.937 | 0.930 | 0.930 | 0.899 | 0.957 |
| ECGFounder, trained on 10 million other traces first ([2026](https://arxiv.org/abs/2605.17276)) | yes | | 0.931 | 0.926 | 0.933 | 0.869 | 0.967 |
| S4 ([2022](https://arxiv.org/abs/2211.07579)) | yes | 0.942 | | | | | |
| ResNet, trained here ([`rival.py`](rival.py)) | yes | 0.918 | 0.934 | 0.940 | 0.928 | 0.884 | 0.943 |
| xResNet101, trained here | yes | 0.922 | 0.935 | 0.923 | 0.924 | 0.883 | 0.958 |
| **This program** | **no** | **0.946** | **0.949** | **0.940** | **0.935** | **0.903** | **0.976** |

Against the two networks trained here, scored on the same traces, the program is ahead in 11 of 12 comparisons, by more than chance (95% range of 1,000 redraws of the test traces). Against the ResNet on subclasses it is a tie.

The other rows are numbers from papers, so small gaps may be chance. S4 reports 0.9417 and the program 0.9459: call that level. The program's own 90% range on that task is 0.938 to 0.952.

### What this does not show

- It is a test on one dataset from one source, not a medical device. Nothing here should guide care.
- The labels are not perfect. A machine wrote the first draft of 31% of the reports, and 26% are not marked as checked by a person.
- AUC says how well traces are ranked. It does not say where to draw the line between well and ill.
- Some labels have only a few test traces, so the averages over many labels move a lot by chance.
- We looked for stronger published results but not exhaustively.

## How it works

1. [`features.py`](features.py) finds the beats, averages them, and marks where QRS, T and P start and end. It then takes 361 readings that cardiologists use: rate and its irregularity, PR, QRS and QT times, the heart's axis, wave sizes and ST height in each lead, signs of thick heart muscle such as Sokolow-Lyon, flutter and fibrillation between the beats.
2. It adds the average beat itself, as 30 samples in each lead.
3. [`model.py`](model.py) learns small decision trees, one yes-or-no question per label.

On the development fold, for the five superclasses: average beat alone 0.929, readings alone 0.935, both 0.937.

## What did not work

- Kernel ridge regression and logistic regression on the same readings were weaker, and mixing them in gained at most 0.001.
- Treating rare labels differently (stronger limits, balanced weights, extra trees) did not beat plain small trees.

## Run

```bash
pip install -r requirements.txt
./get_data.sh
for t in all diagnostic subclass superclass form rhythm; do
  python rival.py $t wang; python rival.py $t xresnet101
done
python evaluate.py 9
python evaluate.py 10
```

The program needs no graphics card. Reading all 21,799 traces takes about a minute and learning a few minutes. Only `rival.py` uses PyTorch and a graphics card.

## Protocol

- Folds are the benchmark's: 1 to 8 to learn, 9 to develop, 10 to test. Traces have 100 samples per second. A patient is never in two folds.
- The program and its opponents were committed before the test. The test fold was scored once.
- The networks follow the benchmark's recipe (50 rounds, 2.5-second crops, one learning rate), each trained once. They were not tuned further, and come out close to their published scores.
- The data is version 1.0.3, which has 38 fewer traces than the version in the 2020 benchmark.
- Scores by label are in [`results`](results).

## Credits

Data: P. Wagner, N. Strodthoff, R. Bousseljot, W. Samek and T. Schaeffter, [PTB-XL](https://doi.org/10.13026/kfzx-aw45), PhysioNet, CC BY 4.0. Benchmark: N. Strodthoff, P. Wagner, T. Schaeffter and W. Samek, *Deep Learning for ECG Analysis*, 2020. Claude Opus 5.6 wrote the program and this text, directed by KAI-YUE.
