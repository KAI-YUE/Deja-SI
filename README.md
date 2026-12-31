# heuristic-sst2

Is this film review sentence positive or negative? A 38 KB program for GLUE SST-2 with no neural network and no pretrained weights. An LLM agent wrote the word list and the rules.

## Results

| System | Neural | Accuracy on the 1,821 test sentences |
|---|---|---:|
| Always "negative" | no | 50.1 |
| Rules alone, no training | no | 77.6 |
| Bigram naive Bayes ([Socher et al. 2013](https://aclanthology.org/D13-1170/)) | no | 83.1 |
| Logistic regression on words and word pairs | no | 83.1 |
| BERT-Tiny ([Google](https://github.com/google-research/bert)) | yes | 83.2 |
| RNTN (Socher et al. 2013) | yes | 85.4 |
| BERT-Mini (Google) | yes | 85.9 |
| **This program** | **no** | **86.3** (95% interval 84.7–87.9) |
| BERT-Small (Google) | yes | 89.7 |

The leads over RNTN and BERT-Mini are within the interval. On the GLUE validation set (872 sentences) the program gets 85.3 (83.0–87.6), and 85.6 in five-fold cross-validation on training sentences.

The test labels come from the Stanford Sentiment Treebank, which GLUE's test set is built from. The BERT rows are Google's published GLUE scores on the same sentences. They were not rerun here.

## How it works

1. [`lexicon.py`](lexicon.py): 2,228 words and 100-odd set phrases with a sentiment, written by hand.
2. [`rules.py`](rules.py): negation ("not funny"), turns ("X, but Y"), concessions ("although X, Y"), unreal praise ("could have been"), and word endings.
3. [`model.py`](model.py), step 1: three logistic regressions over words, word pairs, letter groups and the rules score any phrase.
4. [`model.py`](model.py), step 2: one logistic regression weighs the scores of a sentence's clauses.

## Run

```bash
pip install -r requirements.txt
./get_data.sh
python crossval.py
python evaluate.py
```

`evaluate.py` takes about 80 seconds on 16 cores.

## Protocol

- The model trains on `train.tsv` only.
- The version was [committed](../../commits/main) before validation or test was scored. Each was then scored once.
- The second half of the word list was written after reading mistakes on training sentences, so cross-validation is slightly optimistic.
- The agent that wrote the words is a language model. It knows English from its own training and may have seen these reviews there. "No pretrained weights" describes the program, not how it was written.
- One of the 1,821 test sentences also appears in `train.tsv`.

## Where it fails

Sarcasm ("if there's a heaven for bad movies, Deuces Wild is on its way"), comparisons ("more intellectually scary than dramatically involving"), and praise built from dark words ("painful, horrifying and oppressively tragic, this film should not be missed").

## Credits

The idea follows [RSI-heuristic-learning](https://github.com/lidangzzz/RSI-heuristic-learning), which does the same for CoLA. No code is shared. Claude Opus 5.6 wrote the code and this text, directed by KAI-YUE.
