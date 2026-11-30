# Design decisions

This file records the main choices behind the project: what I decided, what I considered instead, the evidence, and what is still uncertain.

## The task and the dataset: CLINC150

**Decision.** I study adaptive inference on intent classification with out-of-scope requests, using the full version of CLINC150 (Larson and others, 2019).

**Why.**
- It tests both halves of the question. Its 150 intents test accuracy, and its 1,200 out-of-scope requests, 1,000 of them in the test split, test what a model does with requests it doesn't support. Larson and others found that none of the other short-request intent datasets they compared offered a way to test this ([section 5 and Table 4](https://aclanthology.org/D19-1131/)).
- Later work on spotting out-of-scope requests uses it widely, including [Podolskiy and others (2021)](https://arxiv.org/abs/2101.03778), [Zhang and others (2022)](https://aclanthology.org/2022.nlp4convai-1.2/) and [Zhou and others (2023)](https://aclanthology.org/2023.acl-long.595/), so my numbers can be set against published ones. Larson and others report results for BERT, a language model pretrained on large amounts of English text and then fine-tuned for the task. It reaches 96.2% in-scope accuracy and 52.3% out-of-scope recall (the share of out-of-scope requests declined) when a request is declined whenever the model's probability for its best intent falls below a threshold, and 96.9% and 40.3% when out-of-scope requests are trained as a 151st intent (Table 2).
- Its requests are short, 8.3 words on average, which keeps training and timing on a laptop practical.
- Its licence, CC BY 3.0, allows use with credit.

**Alternatives.**
- **BANKING77** ([Casanueva and others, 2020](https://aclanthology.org/2020.nlp4convai-1.5/)) has 13,083 requests over 77 finer banking intents that are harder to tell apart, but no out-of-scope requests.
- **Intents held out of CLINC150 itself**, as in Zhang and others (2022) and Zhou and others (2023). The out-of-scope requests are then close to supported ones, which is harder.
  - CLINC150 groups its intents into 10 domains, or subject areas, of 15 intents each. Zhang and others checked 100 of its out-of-scope validation requests against the two domains they studied: 4 related to banking and none to credit cards. Larson and others, though, describe the out-of-scope requests as "often similar in topic to in-scope queries" (section 5).
  - Zhou and others' method uses early exits to spot out-of-scope requests on CLINC150, with held-out intents. It is the closest earlier work to this project.
  - I keep the standard split, so results stay comparable with the wider literature, and list the harder test in [docs/future_work.md](future_work.md).
- **Out-of-scope requests trained as a 151st intent.** This assumes examples of what users will ask that the assistant doesn't support. With BERT, Larson and others found it declined fewer out-of-scope test requests than a threshold did: 40.3% against 52.3%.

**Evidence.** `make data` checks the file's SHA-256 fingerprint and that every intent has 100 training, 20 validation and 30 test requests. It also counts repeats across splits. Ignoring case and punctuation, 26 of the 4,500 in-scope test requests repeat the wording of a training request, and so do 22 of the 3,000 in-scope validation requests. In each case 2 of the repeats carry a different intent.

**Uncertain.**
- Larson and others had crowd workers, people paid online to write requests, produce the out-of-scope requests in two ways: requests written for one of the 150 intents that turned out to match none of them, and requests written for topic prompts drawn from Quora, Wikipedia and elsewhere (section 2.2). Zhang and others found pretrained models much less robust to out-of-scope requests close to a supported intent than to CLINC150's own (Table 4, with 5 or 10 training requests per intent within one domain), so CLINC150 may flatter out-of-scope detection.
- Some out-of-scope requests are mislabelled. Podolskiy and others found "give me the weather forecast for today" labelled out of scope.
- Of the 26 repeated test requests, 2 carry a different intent from their training twin. "where did you grow up" is `where_are_you_from` in the test split and `how_old_are_you` in training, so a model that learned the training data well must get it wrong. The other 24 can be answered from memory. Both effects are under 1% of the test set.

## How each split is used

**Decision.**
- The models train on the 15,000 in-scope training requests only. CLINC150's 100 out-of-scope training requests are never used.
- Every choice made after training uses the validation split. It is halved at random, with 10 requests of each intent and 50 out-of-scope requests in each half.
  - One half is for fitting settings to the data, such as how far to soften the models' probabilities and where to set thresholds.
  - The other half is held back to check the threshold for early exits. The plan is for that check to come with a statistical guarantee: a promise, such as "at most 1 in 100 early answers differs from the full network's", that holds with a stated probability for requests like the validation ones. Reusing data that already fitted other settings would weaken the promise.
- The 100 out-of-scope validation requests are not used to choose anything.
- The test split is used once per standard run, for the reported numbers, and never to choose anything.
- Training settings are fixed before training starts and not tuned on validation. The change that adds training records them.

**Why.**
- A request is only unfamiliar if the model has never seen anything like it. Setting a threshold with out-of-scope examples, even validation ones, tells the system what unfamiliar looks like in advance.
- Choosing anything on the test set would overstate the results.
- A threshold checked on data that also fitted other settings would not carry its guarantee, which is why the validation split is halved ([Angelopoulos and others, 2021](https://arxiv.org/abs/2110.01052)).
- The halves are drawn by hashing each request's position with a fixed seed, so they are the same on every Python version.

**Alternatives.**
- Larson and others set their threshold for the best validation score with out-of-scope requests treated as a 151st intent (section 3.2). Zhang and others (2022) maximised in-scope accuracy plus out-of-scope recall on validation. Both use out-of-scope validation requests, so my out-of-scope recall is not directly comparable with theirs.
- Tuning the training settings on validation might add accuracy, an assumption I haven't tested, but it would use validation data for training choices too.

**Trade-offs.** Each validation half has 1,500 in-scope requests, so a threshold set on one carries sampling error. The 100 out-of-scope validation requests could have compared ways of spotting out-of-scope requests, but a recall of 50% measured on 100 requests has a standard error of 5 points: the typical size of the error from measuring on a sample rather than on every possible request.

## Pinned downloads

**Decision.** Every download has a fixed address and a SHA-256 fingerprint, a value computed from the file's exact bytes, in `src/config.py`. CLINC150 comes from commit `828f809` of its repository. A download resumes from where it broke off, tries up to 6 times in a run when the network fails, and stops at once on a problem with this computer, such as a full disk. The file only takes its real name once its fingerprint matches.

**Why.** Every number in the README has to come from a known copy of the data. The check also catches a download that broke part way and a file changed at its source. Resuming matters on a slow or unreliable connection, and stopping at once on a local problem avoids minutes of pointless retries.

**Alternatives.**
- **The [Hugging Face copy of CLINC150](https://huggingface.co/datasets/clinc/clinc_oos)** (`clinc/clinc_oos`) has configurations only for the small, imbalanced and plus versions, not the full one, and folds the out-of-scope requests into every split under one intent label. Separating them again would add a step that could go wrong.
- **Committing the data.** CC BY 3.0 would allow it, with credit, but a pinned download gives the same copy without adding someone else's 2.5 MB file to the repository's history.

**Evidence.** Tests check that:
- a download with the wrong fingerprint is discarded, and an existing file that doesn't match is refused and left alone;
- a download resumes after a reset connection, and after a server closes the connection early without reporting an error;
- a server that ignores the resume request restarts the file cleanly, and a partial file that is already complete is accepted;
- a busy or failing server (HTTP 408, 429 and 5xx responses) is tried again;
- a missing file, a certificate failure and a file that can't be written stop the download at once.
