# Needle handover (SurRoL NeedleRegrasp)

One robot hand holds a suture needle. Pass it to the other hand and carry it to a given point, within 50 steps.

[SurRoL](https://github.com/med-air/SurRoL) is a public simulator for surgical robots, and this is one of its ten tasks. The program is 3 KB and has no neural network. This is simulation only, not for clinical use.

## Results

Success in 200 fresh attempts per column. Every policy got the same ones.

| | Original task | Slip 20° | Slip 40° | Sight off 2 mm | One step late | Slip 20°, sight off 1 mm and late |
|---|---:|---:|---:|---:|---:|---:|
| SurRoL's own script | 96.0% | 0% | 0% | 96.0% | 33.5% | 0% |
| DEX, trained on the original task | 78.5% | 61.8% | 38.5% | 68.3% | 2.7% | 6.5% |
| DEX, trained on all six columns | 22.2% | 16.2% | 10.2% | 19.2% | 10.3% | 5.8% |
| DEX with memory, trained on all six | 15.8% | 10.7% | 3.0% | 11.5% | 13.8% | 4.8% |
| **Program** | **100%** | **93.0%** | **89.0%** | **99.5%** | **100%** | **87.0%** |

[DEX](https://github.com/med-air/DEX) (ICRA 2023) learns from 100 demonstrations and 100,000 steps of practice. Each DEX row is the mean of three training runs. The best single run got 84.5% on the original task, and [every run is listed](results/seed2028.json). Its paper reports a score of 0.63 ± 0.19 here, rescaled and over ten runs.

Only the first column is SurRoL's benchmark. **The other five are ours**, and nobody else has scores on them.

### What this does not show

- On the original task, SurRoL's script was already at 96%, and DEX learned from it. Beating the networks there is not news.
- It does not show that networks can't learn the disturbed task. They got the paper's amount of training, which is small for six tasks at once. More practice, more demonstrations or another method could do far better.
- The program had more practice than they did. Claude tuned it over roughly 7,000 simulated attempts, about 350,000 steps, and knew how the disturbances work.
- The needle can't slip by itself in SurRoL, because a grip is a fixed link. We turn it in the jaws once, early on.
- The observation gives exact positions, apart from the error we add. A real robot has to find the needle in camera images.

## How it works

The script plans its path once and never looks at the needle again. The [program](program.py) looks at every step:

1. Level the needle and bring it to the middle.
2. Move the second hand behind it, then around it. If the needle moves, back straight out and start again.
3. Close, and let the first hand go. That hand pulls straight back before moving aside, or it drags the needle along.
4. Carry the needle to the goal.

It also counts how many steps pass before the hand first moves, and then allows for commands still on their way.

Most of the failures examined in development were drops: the needle slipped just as the second hand closed around it, or fell when the first hand let go.

## Run

```bash
./get_data.sh
pip install -r requirements.txt
python runs.py 1000000 24 8          # script and program on practice attempts
python demos.py original && python demos.py mixed
python rival.py original 0           # also seeds 1, 2, and: mixed 0, mixed 0 memory
python evaluate.py 2028
```

## Protocol

- The program and the test were committed before the test, which was run once. Practice, demonstrations and training used other attempts.
- As in the DEX code, an attempt counts if the needle is at the goal on the last step.
- DEX runs with its authors' code and settings. One slow loop was replaced by an equal sum, checked to 2e-7. Two of the nine runs trained on a CPU.
- Demonstrations come from SurRoL's script for the original task. For the mixed one they come from our program, since the script fails there.
- The program can notice late commands because it remembers what it sent. DEX has no memory, so one version is also given the last view and its last two actions.

## Credits

Simulator: J. Xu et al., *SurRoL*, IROS 2021. Networks: T. Huang et al., *Demonstration-guided reinforcement learning with efficient exploration for task automation of surgical robot*, ICRA 2023. Both under the MIT licence, and neither is copied here. Claude Opus 5.6 wrote the program and this text, directed by KAI-YUE.
