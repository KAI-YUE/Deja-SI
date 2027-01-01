# TweetEval sentiment

Is this tweet positive, neutral or negative? A small program for SemEval-2017 Task 4A, the sentiment task of TweetEval, with no neural network.

## Results

The score is average recall: the share of each class that is found, averaged over the three classes. Always guessing one class scores 33.3.

| System | Neural | 12,284 test tweets |
|---|---|---:|
| BiLSTM ([TweetEval](https://arxiv.org/abs/2010.12421)) | yes | 58.3 |
| SVM on words and letters (TweetEval) | no | 62.9 |
| Best SVM system of the 2017 contest ([INGEOTEC](https://aclanthology.org/S17-2130/), 7th) | no | 64.9 |
| **This program** | **no** | **66.9** (95% interval 66.0–67.7) |
| Contest winners ([SemEval-2017](https://aclanthology.org/S17-2088/)) | yes | 68.1 |
| RoBERTa-base (TweetEval) | yes | 71.3 |
| BERTweet ([TweetEval leaderboard](https://github.com/cardiffnlp/tweeteval)) | yes | 73.4 |

It would have tied for fifth of 38 teams in 2017, with resources those teams did not have: an LLM to write the rules.

| Cross-validation | Validation (2,000) | Test (12,284) |
|---:|---:|---:|
| 70.5 | 70.8 | 66.9 |

The test tweets are newer than the training tweets and more often negative. Published systems drop too: the TweetEval SVM goes from 68.4 on validation to 62.9 on test.

## How it works

1. [`lexicon.py`](lexicon.py): words and set phrases with a sentiment, written by hand.
2. [`rules.py`](rules.py): escapes, stretched words ("yesssss"), hashtags, emoticons, capitals and negation. All user names count as one, so who is named never changes the answer.
3. [`knowledge.py`](knowledge.py): word scores counted from IMDB reviews by [the SST-2 project](../SST-2), and words that tweets use alike.
4. [`model.py`](model.py): four logistic regressions see a tweet in different ways. A fifth weighs their scores.

On cross-validation, plain word pairs give 64.1, the rules alone 63.4, and words, letters and rules together 68.8. The IMDB scores and tweet word senses add 0.5, and the second step 1.2.

## Run

```bash
pip install -r requirements.txt
(cd ../SST-2 && ./get_data.sh && python corpus.py)
./get_data.sh
python crossval.py
python evaluate.py
```

`evaluate.py` takes about a minute on 16 cores, `crossval.py` about four.

## Protocol

- Sentiment labels come from the TweetEval training tweets and the IMDB reviews.
- The version was committed before validation or test was scored. Each was scored once.
- Copies of a tweet stay in one cross-validation fold. No test tweet appears in the training set. Nine validation tweets do.
- The agent that wrote the words is a language model and may have seen these tweets in its own training.
- Tweets are not stored here. `get_data.sh` fetches them from TweetEval.

## Credits

Claude Opus 5.6 wrote the code and this text, directed by KAI-YUE.
