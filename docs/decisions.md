# Design decisions

This file records the main choices behind the project: what I decided, what I considered instead, the evidence, and what is still uncertain.

## The task and the dataset: CLINC150

**Decision.** I study adaptive inference on intent classification with out-of-scope requests, using the full version of CLINC150 (Larson and others, 2019).

**Why.**
- It tests both halves of the question. Its 150 intents test accuracy, and its 1,200 out-of-scope requests, 1,000 of them in the test split, test what a model does with requests it doesn't support. Most intent datasets have no out-of-scope requests at all.
- It's the standard benchmark for this, so my numbers can be set against published ones. Larson and others report BERT at 96.2% in-scope accuracy and 52.3% out-of-scope recall (the share of out-of-scope requests declined) when a probability threshold decides, and at 96.9% and 40.3% when out-of-scope requests are trained as a 151st intent ([Table 2](https://aclanthology.org/D19-1131/)).
- Its requests are short, 8.3 words on average, which keeps training and timing on a laptop practical.
- Its licence, CC BY 3.0, allows use with credit.

**Alternatives.**
- **BANKING77** ([Casanueva and others, 2020](https://aclanthology.org/2020.nlp4convai-1.5/)) has 13,083 requests over 77 finer banking intents that are harder to tell apart, but no out-of-scope requests.
- **Intents held out of CLINC150 itself**, as in [Zhang and others (2022)](https://aclanthology.org/2022.nlp4convai-1.2/) and [Zhou and others (2023)](https://aclanthology.org/2023.acl-long.595/). The out-of-scope requests are then close to supported ones, which is harder. CLINC150's own are mostly about other topics: of 100 that Zhang and others checked, 4 related to banking and none to credit cards. I keep the standard split, so results stay comparable, and list the harder test as future work.
- **Out-of-scope requests trained as a 151st intent.** This assumes examples of what users will ask that the assistant doesn't support. With BERT, Larson and others found it declined fewer out-of-scope test requests than a threshold did: 40.3% against 52.3%.

**Evidence.** `make data` checks the file's SHA-256 fingerprint and that every intent has 100 training, 20 validation and 30 test requests. It also counts repeats across splits: ignoring case and punctuation, 26 of the 4,500 in-scope test requests repeat the wording of a training request, and 22 of the 3,000 validation requests do.

**Uncertain.**
- Crowd workers wrote the out-of-scope requests from topic prompts, so they may be easier to spot than real ones. Some are mislabelled: [Podolskiy and others (2021)](https://arxiv.org/abs/2101.03778) found "give me the weather forecast for today" labelled out of scope.
- Of the 26 repeated test requests, 2 carry a different intent from their training twin. "where did you grow up" is `where_are_you_from` in the test split and `how_old_are_you` in training, so a model that learned the training data well must get it wrong. The other 24 can be answered from memory. Both effects are under 1% of the test set.

## How each split is used

**Decision.**
- The models train on the 15,000 in-scope training requests only. CLINC150's 100 out-of-scope training requests are never used.
- Every choice made after training uses the validation split. It is halved at random, with 10 requests of each intent in each half. One half is for fitting settings to the data, such as how much to soften the models' probabilities and where to set thresholds. The other half is held back to certify the threshold for stopping early, so the statistical guarantee that comes with it is not weakened by reusing data.
- The 100 out-of-scope validation requests inform no choice.
- The test split is used once per standard run, for the reported numbers, and never to choose anything.
- Training settings are not tuned. They are the ones Larson and others published for BERT on CLINC150 (`hyperparameters.csv` in their repository): a learning rate of 4e-5 with a warm-up over the first 10% of steps, batches of 32 and 5 epochs. They used them for BERT-large, the 24-layer version; I apply them to the 12-layer BERT-base. The models keep their weights from the last epoch.

**Why.**
- A request is only unfamiliar if the model has never seen anything like it. Setting a threshold with out-of-scope examples, even validation ones, tells the system what unfamiliar looks like in advance.
- Choosing anything on the test set would overstate the results.
- A threshold certified on data that also fitted other settings would not carry its guarantee. That is why the validation split is halved ([Angelopoulos and others, 2021](https://arxiv.org/abs/2110.01052)).

**Alternatives.**
- Larson and others set their threshold for the best validation score with out-of-scope requests treated as a 151st intent (section 3.2). Zhang and others (2022) maximised in-scope accuracy plus out-of-scope recall on validation. Both use out-of-scope validation requests, so my out-of-scope recall is not directly comparable with theirs.
- Tuning the learning rate and the number of epochs on validation would probably add a little accuracy, but it would use validation data for training choices too.

**Trade-offs.** Each validation half has 1,500 in-scope requests, so a threshold set on one carries sampling error. The 100 out-of-scope validation requests could have compared the out-of-scope scores, but a recall of 50% measured on 100 requests has a standard error of 5 points.

## Pinned downloads

**Decision.** Every download has a fixed address and a SHA-256 fingerprint, a value computed from the file's exact bytes, in `src/config.py`. CLINC150 comes from commit `828f809` of its repository. A download resumes from where it broke off, and the file only takes its real name once its fingerprint matches.

**Why.** Every number in the README has to come from a known copy of the data. The check also catches a download that broke part way and a file changed at its source. Resuming matters on a slow or unreliable connection.

**Alternatives.**
- **The Hugging Face copy of CLINC150** (`clinc/clinc_oos`) has no configuration for the full version, and folds the out-of-scope requests into every split under one intent label. Separating them again would add a step that could go wrong.
- **Committing the data.** CC BY 3.0 would allow it, with credit, but a pinned download gives the same copy without adding someone else's 2.5 MB file to the repository's history.

**Evidence.** Tests check that a download with the wrong fingerprint is discarded, that an existing file that doesn't match is refused and left alone, that a broken download resumes from where it stopped, that a server that ignores the resume request restarts the file cleanly, and that a missing file is not retried.
