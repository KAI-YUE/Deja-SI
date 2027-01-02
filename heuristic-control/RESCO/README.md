# Traffic lights (RESCO)

When should each light turn green? A small program with no neural network drives the lights of six real German street maps, simulated, each with one hour of measured traffic.

## Results

Seconds of delay per car, lower is better. Mean of 20 new random hours on each map, with cars that never arrived counted too. The last number in each name is how many junctions the map has.

| Player | Neural | Ingolstadt 1 | Ingolstadt 7 | Ingolstadt 21 | Cologne 1 | Cologne 3 | Cologne 8 |
|---|---|---:|---:|---:|---:|---:|---:|
| Max pressure, repaired | no | 15.9 | 42.5 | 470.3 | 1427.3 | 296.5 | 406.8 |
| Max wave, repaired | no | 22.5 | 68.2 | 279.8 | 1408.0 | 27.3 | 22.7 |
| IDQN, trained here, mean of its runs | yes | 13.9 | 43.3 | 296.3 | 68.7 | 54.2 | 55.8 |
| IDQN, its best run on each map | yes | **13.5** | **27.4** | 272.3 | 27.2 | **26.5** | 21.8 |
| **This program** | **no** | 13.8 | 29.1 | **131.9** | **18.0** | 50.2 | **21.0** |

The means hide that streets sometimes lock up: turning cars block each other inside a junction and nobody moves again. The typical hour tells another part of the story.

| Median hour | Ingolstadt 1 | Ingolstadt 7 | Ingolstadt 21 | Cologne 1 | Cologne 3 | Cologne 8 |
|---|---:|---:|---:|---:|---:|---:|
| IDQN, all runs | 14.0 | 28.7 | 253.0 | 31.0 | 25.2 | 22.2 |
| **This program** | 13.8 | 28.9 | **73.0** | **18.0** | **21.9** | **20.9** |
| Hours above 100 s: IDQN | 0 of 100 | 2 of 100 | 55 of 60 | 3 of 100 | 5 of 100 | 16 of 100 |
| Hours above 100 s: this program | 0 of 20 | 0 of 20 | 9 of 20 | 0 of 20 | 1 of 20 | 0 of 20 |

So the program is clearly ahead on Cologne 1 and Ingolstadt 21, somewhat ahead on Cologne 3 and 8 in a typical hour, and level on Ingolstadt 1 and 7, where some of the networks are a little better. On Cologne 3 one locked hour out of 20 puts its mean behind max wave.

### Frozen or still learning

The networks above no longer learn, like the program. That hurts them: a frozen network that locks up stays locked, and one that keeps learning often frees itself. The RESCO paper scores networks during training and reports their best hour.

| | Ingolstadt 1 | Ingolstadt 7 | Ingolstadt 21 | Cologne 1 | Cologne 3 | Cologne 8 |
|---|---:|---:|---:|---:|---:|---:|
| IDQN trained here, last 10 hours of training | 13.9 | 30.0 | 179.6 | 61.9 | 31.6 | 27.7 |
| IDQN trained here, best of 100 hours | 12.9 | 27.8 | 73.8 | 27.0 | 22.5 | 20.7 |
| IDQN in the paper, best of 100 hours, older simulator | 21.5 | 31.2 | 59.6 | 26.1 | 24.0 | 22.1 |
| This program, mean | 13.8 | 29.1 | 131.9 | 18.0 | 50.2 | 21.0 |

Picking the best of 100 hours favours the networks. Even so, on Ingolstadt 21 the paper's 59.6 is better than anything we reached there.

### What this does not show

- The traffic is the same hour in practice and in the test. Only the small random choices of drivers change. The networks trained on that hour, and the 15 numbers of the program were tuned on it.
- IDQN is one network method, trained by its published recipe and not tuned. Ingolstadt 21 has three runs instead of five, because they take hours. This was fixed before the test. Newer methods were not tried.
- The program remembers how fast each lane emptied a moment ago. It also sees the queues of neighbouring lights, which IDQN does not.
- This is a simulation. Real lights also have pedestrians, minimum times and safety rules.

## How it works

Every five seconds, at every junction, [`program.py`](program.py) asks of each phase: if it stays green for 5 to 40 seconds, how many cars get through, what is each worth, and how much time is lost in switching? It picks the largest gain per second. This idea is known from S. Lämmer and D. Helbing's self-controlled traffic lights (2008). The parts that mattered:

- **Measure, do not assume.** A left turn that must give way can be almost stuck for minutes. The program measures how fast each lane really empties and uses that.
- **Short lanes first.** A full lane of a few metres blocks the road behind it.
- **Do not send cars into a full road.** They would stop inside the junction. On one set of 12 practice hours this cut the locked ones on Ingolstadt 21 from 8 to 2. On other hours the gain was smaller.
- **Nobody is forgotten.** After 90 seconds a waiting car counts for more and more.

The same 15 numbers are used on all maps. They come from an automatic search on practice hours.

## What did not work

- An early version ignored lanes that did not move despite green. Once ignored, they never got green again, and the map locked up.
- Keeping buses from turning left through oncoming traffic, and forbidding phases that fill a short road: both fix locks we watched, and neither lowered their number.
- RESCO's present default lets cars enter the map in any free lane. On Ingolstadt 7 they then often stand in the wrong lane and lock the street, so we use the paper's original traffic (`flow:0`).

## Repairs to RESCO's rules

At the commit used here, max wave and max pressure stop with an error on four of the six maps, because the number of a pair of directions is used as the number of a phase. One entry for Ingolstadt 21 also lacks a space (`5:1`). [`rivals.py`](rivals.py) corrects both.

## Run

```bash
./get_resco.sh
./train_networks.sh
python evaluate.py dev
python evaluate.py test
```

`python evaluate.py test program` runs the program alone and needs no training.

## Protocol

- The program, its opponents and the test were committed before the test. The test ran once, on seeds 1001 to 1020, never used before.
- The networks were checked against RESCO's own code for loading them: same scores.
- The simulator is not perfectly repeatable. The same seed sometimes ends slightly differently.
- All hours are in [`results`](results).

## Credits

Benchmark: J. Ault and G. Sharon, *Reinforcement Learning Benchmarks for Traffic Signal Control*, NeurIPS 2021, [RESCO](https://github.com/Pi-Star-Lab/RESCO), on [SUMO](https://eclipse.dev/sumo/). RESCO is GPL-3.0 and is fetched, not included. `world.py` and `rivals.py` build on it and are offered under GPL-3.0 as well. The rest is under the licence of this repository. Claude Opus 5.6 wrote the program and this text, directed by KAI-YUE.
