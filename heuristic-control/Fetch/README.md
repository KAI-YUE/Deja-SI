# Fetch robot arm (Gymnasium-Robotics)

Four classic tasks for a simulated arm: reach a point, push a cube to it, pick the cube up and carry it there, or hit a puck so that it slides there. The arm has 50 steps and loses a point for every step the goal is not met, so 0 is perfect.

The players are short rules. The sliding one also uses 1,500 fitted numbers. There is no neural network.

## Results

Mean score over 1,000 fresh attempts per task, ± standard error.

| | Program | TQC, a neural network | Program's success at the last step | |
|---|---:|---:|---:|---|
| Slide | **-26.76 ± 0.31** | -29.21 ± 0.21 | 88.6% | program ahead |
| Pick and place | -9.31 ± 0.11 | -9.33 ± 0.13 | 100% | tie |
| Reach | -1.62 ± 0.03 | -1.66 ± 0.02 | 100% | tie |
| Push | -9.34 ± 0.13 | **-8.80 ± 0.10** | 99.8% | network ahead |

The TQC scores are the ones [published by RL Baselines3 Zoo](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/benchmark.md), over 3,000 attempts.

### What this does not show

- We did not run TQC ourselves. Its scores are for version 1 of the tasks and ours are for version 4, in another simulator build.
- The programs had plenty of practice: more than 100,000 attempts, or 5 million steps. TQC trained for 20,000 steps on Reach, 1 million on Push and on Pick and place, and 3 million on Slide.
- The observation gives exact positions. A real robot has to find the object in camera images.

## The sliding task starts in the wrong place

EnvPool 1.4.0 starts FetchSlide half a metre too far forward, and a third of its goals end up where the puck can't stay. We [reported it](https://github.com/sail-sg/envpool/issues/467). Our Slide score uses the official start, set by one option in [evaluate.py](evaluate.py). We have no score for EnvPool's default start.

## How it works

**Reach** is one line: move by the remaining distance.

**Push** goes behind the cube, lowers the closed fingers and pushes. It slows down early enough for the cube to slide the last bit. When the cube is not in the way, the hand stays on the table.

**Pick and place** slides the open fingers around the cube from the side, closes them while still arriving, and carries the cube to the near edge of the goal.

**Slide** hits once:

1. Friction takes the same speed from the puck at every step, so the launch speed for any goal follows from a formula.
2. Cubic formulas predict how the puck leaves the hand. They were fitted to about 30,000 practice hits.
3. The hand stands next to the puck, tries hundreds of possible hits in the formulas and plays the best one.

The hand moves about 3 cm per step at most, which is too slow for the far goals. Lifting it slightly during the hit sends the puck further, up to about 0.65 m.

### What did not work

- Dragging the puck or the cube from above: the finger slips.
- Swinging down onto the back of the puck: it goes far, but lands 5 to 6 cm off.
- Chasing the puck to hit it again: it is faster than the hand.
- More tuning for Push: the last round of automatic search changed nothing.

## Run

```bash
pip install -r requirements.txt
python evaluate.py slide 2028000000      # also reach, push, pick
```

## Protocol

- The program and the test were committed before this test, which was run once.
- It was the second look at fresh attempts. An earlier, untidied version with the same rules, frozen but not committed, scored -26.93 on Slide, -9.08 on Pick and place, -1.63 on Reach and -9.35 on Push. Nothing was tuned in between.
- The players see only the public observation and the step number, and they remember their own past.
- Claude read EnvPool's reset code to find the wrong start. Nothing else from the simulator's source was used.
- The scripts that recorded the hits and fitted the formulas are not included.

## Credits

Tasks: M. Plappert et al., *Multi-Goal Reinforcement Learning*, 2018, now in [Gymnasium-Robotics](https://github.com/Farama-Foundation/Gymnasium-Robotics). Simulator: [EnvPool](https://github.com/sail-sg/envpool). Claude Opus 5.6 wrote the program and this text, directed by KAI-YUE.
