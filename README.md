# Deja-SI

Can small programs written by an LLM do jobs we now give to neural networks?

Before deep learning, experts designed the features by hand: SIFT for images, word lists for sentiment. Neural networks took over because they learn their own. Now an LLM can play the expert, cheaply and fast. Each project here takes a known benchmark, lets Claude write the program, and reports how far it gets, including what did not work.

The programs use hand-written rules, counts and shallow classical models. No neural network runs inside them.

| Task | Our program | Neural networks it passes | Neural networks still ahead |
|---|---:|---|---|
| [Film review sentences (SST-2)](heuristic-sentiment-analysis/SST-2) | 88.5% | BERT-Mini (85.9%) | BERT-Small (89.7%) |

Each version is committed before it is scored on test data, and every look at test data is counted.

The idea follows [RSI-heuristic-learning](https://github.com/lidangzzz/RSI-heuristic-learning) and [beating-neural-nets](https://github.com/Trinkle23897/beating-neural-nets).
