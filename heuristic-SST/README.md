# heuristic-SST

Is this film review sentence positive or negative? A small program for SST-2, the two-class version of the Stanford Sentiment Treebank used in GLUE, with no neural network. An LLM agent wrote the word list and the rules.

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
| Version 1: SST-2 training data only | no | 86.3 (95% interval 84.7–87.9) |
| **Version 2: plus word counts from IMDB reviews** | **no** | **88.5** (87.0–89.9) |
| BERT-Small (Google) | yes | 89.7 |

| | Cross-validation | GLUE validation (872) | Test (1,821) |
|---|---:|---:|---:|
| Version 1 | 85.6 | 85.3 | 86.3 |
| Version 2 | 87.2 | 86.8 | 88.5 |

Version 2 fixes 110 of version 1's test mistakes and makes 71 new ones (sign test p = 0.005). On validation the gain is within noise (p = 0.23). BERT-Mini is below version 2's interval. BERT-Small is ahead, though inside the interval.

The test labels come from the Stanford Sentiment Treebank, which GLUE's test set is built from. The BERT rows are Google's published GLUE scores on the same sentences. They were not rerun here.

## How it works

1. [`lexicon.py`](lexicon.py): 2,228 words and 83 set phrases with a sentiment, written by hand.
2. [`rules.py`](rules.py): negation ("not funny"), turns ("X, but Y"), concessions ("although X, Y"), unreal praise ("could have been"), and word endings.
3. [`corpus.py`](corpus.py): counts words in 98,462 IMDB reviews. Words in positive reviews score higher, and words used alike share scores. This places 35,292 words that are not in the hand-written list.
4. [`model.py`](model.py), step 1: two logistic regressions over words, word pairs, letter groups, the rules and the corpus numbers score any phrase.
5. [`model.py`](model.py), step 2: one logistic regression weighs the scores of a sentence's clauses.

## Run

```bash
pip install -r requirements.txt
./get_data.sh
python corpus.py
python crossval.py
python evaluate.py
```

`corpus.py` and `evaluate.py` take about a minute each on 16 cores. Version 1 is the git tag `heuristic-SST-v1`.

## Protocol

- SST-2 labels come from `train.tsv` only. Version 2 also uses the IMDB reviews and their labels ([Maas et al. 2011](https://ai.stanford.edu/~amaas/data/sentiment/)).
- Each version was committed before it was scored on validation and test. Each was scored once, so both sets have been used twice.
- 21 short stock sentences from validation and test, such as "I hate this movie", also occur in the IMDB reviews. Without them version 2 still gets 88.5 on test.
- The second half of the word list was written after reading mistakes on training sentences, so cross-validation is slightly optimistic.
- The agent that wrote the words is a language model. It knows English from its own training and may have seen these reviews there. "No neural network" describes the program, not how it was written.
- One of the 1,821 test sentences also appears in `train.tsv`.

## Where it fails

Sarcasm ("if there's a heaven for bad movies, Deuces Wild is on its way"), comparisons ("more intellectually scary than dramatically involving"), and praise built from dark words ("painful, horrifying and oppressively tragic, this film should not be missed").

Scores in `results/v2` are rounded to three decimals, so one correct validation sentence reads as 0.0.

## Tried without gain

On cross-validation: word vectors with kernels, nearest sentences, word pairs with gaps, boosted trees, and self-teaching on review sentences.

## Credits

The idea follows [RSI-heuristic-learning](https://github.com/lidangzzz/RSI-heuristic-learning), which does the same for CoLA. No code is shared. Claude Opus 5.6 wrote the code and this text, directed by KAI-YUE.
