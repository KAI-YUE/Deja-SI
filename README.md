# Deja-SI

Can small programs written by an LLM do jobs we now give to neural networks?

Before deep learning, experts designed the features by hand: SIFT for images, word lists for sentiment. Neural networks took over because they learn their own. Now an LLM can play the expert, cheaply and fast. Each project here takes a known benchmark, lets Claude write the program, and reports how far it gets, including what did not work.

The programs use hand-written rules, counts and shallow classical models. No neural network runs inside them.

| Task | Our program | It passes | Still ahead |
|---|---:|---|---|
| [Film review sentences (SST-2)](heuristic-sentiment-analysis/SST-2) | 88.5% | BERT-Mini (85.9%) | BERT-Small (89.7%) |
| [Tweets (TweetEval)](heuristic-sentiment-analysis/TweetEval) | 66.9 average recall | best SVM system of the 2017 contest (64.9) | contest winners, neural (68.1) |
| [Traffic signs (GTSRB)](heuristic-computer-vision/GTSRB) | 99.27% | multi-scale CNN (98.31%), average person (98.84%) | contest winner, CNNs (99.46%), our own CNNs (99.64%) |
| [Heart traces, ECG (PTB-XL)](heuristic-signal-processing/PTB-XL) | 0.946 mean AUC over 71 findings | the benchmark's best networks (0.925), two networks trained here (0.918, 0.922); level with S4 (0.942) | none we found |
| [Traffic lights, simulated (RESCO)](heuristic-control/RESCO) | 18.0 s of delay per car on Cologne 1 | IDQN, a neural network, on average on all six maps (27.2 at best on Cologne 1) | IDQN's best runs on three maps, by 0.3 s, 1.7 s and, after one traffic lock, 24 s |
| [Aircraft collision avoidance (HorizontalCAS)](heuristic-control/HorizontalCAS) | 1,260 hits in 10,000 late encounters, with a safety proof | 40 neural networks (2,041), their table (2,059) | the networks, on time spent nearby |
| [Surgical needle handover, simulated (SurRoL)](heuristic-control/NeedleRegrasp) | 100% | DEX, a neural network (78.5%), and the simulator's own script (96%) | none we tested |
| [Robot arm, simulated (Fetch)](heuristic-control/Fetch) | -26.76 on sliding a puck (0 is perfect) | TQC, a neural network (-29.21); ties on two other tasks | TQC on pushing (-8.80 against -9.34) |

Each version is committed before it is scored on test data, and every look at test data is counted.

Inspired by [beating-neural-nets](https://github.com/Trinkle23897/beating-neural-nets).
