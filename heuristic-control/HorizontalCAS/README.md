# Aircraft collision avoidance (HorizontalCAS)

Another aircraft is coming. Say nothing, or advise a weak or strong turn, left or right?

[HorizontalCAS](https://github.com/sisl/HorizontalCAS) is a public research system inspired by ACAS Xu. It answers from a large table, squeezed into 40 small neural networks (442 KB). This is a 4 KB program for the same job, with a safety proof in Lean. It is research code, not for real aircraft.

## Results

Hits are passes within 500 ft at the same height, in 10,000 encounters per row. All systems flew the same encounters.

| Encounter | Other aircraft | Table | Networks | Networks + our guard | **Program** |
|---|---|---:|---:|---:|---:|
| Seen late, 10 to 20 s before a hit | flies straight | 1,957 | 1,952 | 597 | **597** |
| | random turns | 2,059 | 2,041 | 1,917 | **1,260** |
| | keeps turning | 2,890 | 2,684 | 2,347 | **2,009** |
| Seen 20 to 60 s before a hit | flies straight | 0 | 1 | 0 | 0 |
| | random turns | 0 | 0 | 0 | 0 |
| | keeps turning | 39 | 18 | 16 | **8** |
| Would pass 2,000 to 8,000 ft away | all three | 0 | 0 | 0 | 0 |

In the first row, 597 encounters had no way out that the guard could find. The networks hit in 1,355 that did have one. With the guard, none did.

| Random turns | | Table | Networks | **Program** |
|---|---|---:|---:|---:|
| Seconds of alert per encounter | seen late | 25.4 | 24.8 | **16.9** |
| | seen earlier | 39.4 | 38.5 | **21.0** |
| | would pass | 23.9 | 23.0 | **5.3** |
| The public system's own penalty, lower is better | seen late | **2.96** | 2.98 | 3.16 |
| | seen earlier | 0.085 | 0.086 | **0.079** |
| | would pass | 0.0078 | 0.0079 | **0.0066** |

### Where it is worse

- The table and the networks were built to lower that penalty, which also counts every second spent nearby. In late encounters they do so better than this program, though they hit more often.
- When the other aircraft keeps turning, its penalty is higher than the networks' in all three kinds of encounter.
- It lets traffic pass closer: 6,180 ft against 7,905 ft in the middle case of those that would pass, with random turns.
- It is a different policy, not a copy. It agrees with the table on 59.5% of grid points, the networks on 97.6%.

## The proof

[`Guard.lean`](lean/Guard.lean) lets an advice through only if a way out is left afterwards: some strong turn of up to 60 seconds, then straight flight.

- **`never_close`**: if there is a way out at the start, the two are never within the chosen distance at the same height, however long they fly and whatever advice is wished for. So the guard can also wrap a neural network.
- **`safe_from_afar`**: at 25,000 ft or more there always is a way out, in any direction. So from there they never come within 500 ft.

What it assumes: both fly 200 ft/s, the other aircraft flies straight, turns are followed exactly after one second, and a path is straight within each second. Random turns are tested above, not proved. The proof is about real numbers, while the program runs on floating-point numbers.

The guard compiled from Lean and the one in `program.py` gave the same answer on all 50,000 random states tried.

The [2019 paper](https://arxiv.org/abs/1912.07084) verified the networks by a computer search of 227 CPU-hours over true curved paths, with the other aircraft also flying straight, and retrained networks for turns up to 0.2° a second off. It could not do so for equal speeds. The two models differ, so neither result contains the other.

## How it works

1. `plan` in [`program.py`](program.py) tries "turn for k seconds, then fly straight" for 65 cases and takes the cheapest. The cost covers how close it gets, time spent nearby, and the alert itself.
2. The guard runs with 700 ft, then with the proved 500 ft.

## Run

```bash
pip install -r requirements.txt
./get_networks.sh
python evaluate.py 2027
cd lean && lake exe cache get && lake build && cd ..
python compare_lean.py
```

## Protocol

- The table was computed again from the public definition. The networks agree with it on 97.6% of its grid points, against 97.9% in the paper.
- The program and the proof were committed before the final encounters, which were flown once. Development used other random seeds.
- The encounters are ours. The "seen late" kind was added during development, before the program was first scored, because the others hardly tell the systems apart.
- No earlier small program with such a proof was found, but [decision trees](https://github.com/bullock8/ACAS_Xu_Tree) have been fitted to ACAS Xu networks.

## Credits

System, table definition and networks: K. D. Julian and M. J. Kochenderfer, *Guaranteeing safety for neural network-based aircraft collision avoidance systems*, DASC 2019 (MIT licence). Claude Opus 5.6 wrote the program, the proof and this text, directed by KAI-YUE.
