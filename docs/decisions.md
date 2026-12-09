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
  - The other half is held back to check the threshold for early exits. That check comes with a statistical guarantee: a promise, such as "at most 1 in 100 requests gets a different answer from the one the last exit would give", that holds with a stated probability for requests like the validation ones. Reusing data that already fitted other settings would weaken the promise.
- The 100 out-of-scope validation requests are not used to choose anything.
- The test split is used once per standard run, for the reported numbers, and never to choose anything.
- Training settings are fixed before training starts and not tuned on validation (see "Training the models" below).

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
- a busy or failing server (HTTP 408, 429 and 5xx responses), a refused connection, a failed name lookup, a timeout and a network that is down are tried again;
- a missing file, a certificate failure and a file that can't be written stop the download at once.

## The pretrained network: BERT-base

**Decision.** Every model starts from BERT-base, uncased ([Devlin and others, 2019](https://aclanthology.org/N19-1423/)), at revision `86b5e09` of Google's repository on Hugging Face. It has 12 layers, a vector of 768 numbers per word piece, 109 million weights and a vocabulary of 30,522 word pieces. Its file's fingerprint is pinned in `src/config.py`, like the data's, and so are its shape and settings, which a test checks against the `config.json` published with it.

**Why.**
- Starting from a pretrained network pays off on CLINC150. In Larson and others' Table 2, fine-tuned BERT reached 96.2% in-scope accuracy with a threshold. The next best, a small network on pretrained sentence vectors, reached 93.4%, and the rest, which include classifiers built on word counts or word vectors, 88.2% to 90.9%.
- Much of the work on early exits for text builds on it, including DeeBERT ([Xin and others, 2020](https://aclanthology.org/2020.acl-main.204/)), CascadeBERT ([Li and others, 2021](https://aclanthology.org/2021.findings-emnlp.43/)) and Zhou and others' (2023) early-exit method on CLINC150. PABEE ([Zhou and others, 2020](https://arxiv.org/abs/2006.04152)) reports its main results with ALBERT, a lighter version of BERT that shares one set of weights across its layers, and BERT-base as its second network (its Tables 1 and 2). So my results can be set beside theirs.
- Its 12 layers give 12 places to stop.
- It is licensed under Apache 2.0, and published as a safetensors file, a format that holds only numbers, so loading it runs no code.

**Alternatives.**
- **RoBERTa** ([Liu and others, 2019](https://arxiv.org/abs/1907.11692)), BERT's design pretrained in a different way, spotted out-of-scope requests on CLINC150 better than BERT-base in [Podolskiy and others (2021)](https://arxiv.org/abs/2101.03778) (Table 2). Scoring requests by the Mahalanobis distance described below, under "Saving what each exit says", its AUROC averaged 98.4% over 10 runs, against 97.3% for BERT-base, where AUROC is the chance that a random in-scope request looks more in scope than a random out-of-scope one. The paper uses both sizes of RoBERTa, and the table doesn't say which it reports. I keep BERT-base, because the published early-exit results above that I compare with use it.
- **DistilBERT**, a 6-layer copy of BERT trained to imitate it, has only 6 places to stop. As a separately pretrained small network it would make a further comparison, which I list in [docs/future_work.md](future_work.md).
- **The compact BERTs of [Turc and others (2019)](https://arxiv.org/abs/1908.08962)** are separately pretrained too, and most have no safetensors file on [Hugging Face](https://huggingface.co/google/bert_uncased_L-4_H-512_A-8): only Python pickle files, which can run code when loaded, and copies for two other frameworks, TensorFlow and Flax.
- **A network trained from scratch** on CLINC150's 15,000 training requests. Larson and others' results above suggest it would be less accurate.

**Evidence.** `make data` checks the weights' fingerprint. It reports that requests average 11.0 word pieces, counting the markers BERT adds, and that the longest has 33, so the limit of 64 never cuts one.

**Trade-offs.** 109 million weights is a great deal for 150 intents, and the file is 440 MB. That is the point of the study, though: a large network gives early exits the most room to save.

## Writing the network in PyTorch

**Decision.** I wrote BERT's layers in PyTorch, in `src/encoder.py`, together with a loader that maps the published weights onto them. Each layer has two parts:
- self-attention, computed with PyTorch's `scaled_dot_product_attention`, in which every word piece's vector takes in information from all the others;
- a feed-forward network that transforms each vector on its own: two matrix products with a GELU function between them, a smooth curve that passes positive values and damps negative ones.

Each part adds its input back to its output (a residual connection), then rescales every vector to a standard spread (layer normalisation). The model runs the layers one at a time, so it can stop at any exit and skip the layers above it.

**Why.**
- Stopping early needs control over each layer. Hugging Face's `BertModel` runs all 12 layers in one call. Asking it for every layer's output still runs every layer, so it would save nothing.
- The project is meant to show how the network works, not to wrap a library.
- When it runs, the model needs only PyTorch, the tokenizers library and the safetensors library.

**Alternatives.**
- **Driving Hugging Face's layers from my own loop.** This would work, but it would tie the code to the library's internal names, which change between versions.
- **DeeBERT's published code**, kept among Hugging Face's research examples, was written for an older version of that library.

**Evidence.**
- On every run of the checks on GitHub, a small BERT with random weights gives the same output in my code as in Hugging Face's `BertModel`, to within 0.00001 at every layer and in the pooler. Its last exit's scores match Hugging Face's `BertForSequenceClassification` given the same final layer, and a shallow model's vectors match the reference's at the same depth.
- Weights named the older way load identically, and a missing weight is reported by name.
- Dropout, which zeroes a random share of values while training so the network can't lean on any one of them, acts in training and never when answering.
- With Google's weights, locally, my layers agree with Hugging Face's to within 0.00005 at all 13 hidden states and the pooler, on six requests.
- Stopping early gives exactly the answer the same exit gives when every layer runs, and a test confirms the layers above it never run.

**Trade-offs.** Keeping the layer code correct is my job rather than a library's. The comparisons with the reference implementation guard it.

## The exits

**Decision.** Each exit reads the vector of the first word piece, the [CLS] marker, after its layer. It passes it through three steps:
- a dense layer, a matrix product plus a bias, followed by tanh, a function that squashes each value into the range −1 to 1;
- dropout;
- a linear layer that gives each intent a score, called a logit.

Every exit's dense layer starts from BERT's pretrained pooler, the dense layer BERT learned in pretraining by judging whether one sentence follows another. The final linear layer starts from small random weights, drawn as BERT draws them for new layers.

**Why.**
- This is DeeBERT's exit, in its [published code](https://github.com/huggingface/transformers/blob/v4.40.0/examples/research_projects/deebert/src/modeling_highway_bert.py). It is also the classifier BERT itself uses after its last layer, so the full model's only exit and a multi-exit model's last exit are built the same way.
- It is cheap. Counting the matrix products in FLOPs, floating-point operations, where each multiplication and each addition counts as one, an exit takes 1.4 million against a layer's 156 million for a request of average length, 11 word pieces: 0.9%. A multi-exit model's 11 extra exits add 7.8 million weights to the full model's 109.6 million, 7.1%. `make data` prints these figures.

**Alternatives.**
- **One pooler shared by every exit.** PABEE's paper describes a linear layer at each exit, but its [published code](https://github.com/huggingface/transformers/blob/v4.40.0/examples/research_projects/bert-loses-patience/pabee/modeling_pabee_bert.py) first passes every layer's [CLS] vector through BERT's own pooler, shared by all the exits. That takes the same computation as my exits, with 11 fewer poolers of 590,592 weights each (768 × 768 plus 768 biases), 6.5 million in all. BERxiT's [published code](https://github.com/castorini/berxit/blob/master/transformers/modeling_highway_bert.py) ([Xin and others, 2021](https://aclanthology.org/2021.eacl-main.8/)) gives every exit its own pooler started from BERT's, exactly as I do.
- **A heavier exit with its own attention**, as in FastBERT ([Liu and others, 2020](https://aclanthology.org/2020.acl-main.537/)). Its Table 1 puts it at 46.1 million FLOPs against 1,810 million for a layer, both at 128 word pieces, about 2.5%. Its exit works on every word piece, so that share stays about the same at any length, nearly three times my exit's 0.9% at 11 word pieces.
- **Averaging all the word pieces' vectors** instead of reading [CLS] alone.

**Uncertain.** I took this design from the literature and haven't compared the alternatives on this data.

## Training the models

**Decision.** I train eight kinds of model, each with five seeds, 0 to 4:
- **the full model**, fine-tuned with one exit after layer 12;
- **a multi-exit model trained jointly**, with all 12 exits fine-tuned at once on one loss. Each exit's cross-entropy, a measure of how wrong its probabilities are, is weighted by its depth, so exit j counts j/78, as in [PABEE](https://arxiv.org/abs/2006.04152) (its equation 6);
- **a multi-exit model trained in two stages**: the full model of the same seed, frozen, with exits added after its first 11 layers and trained on the plain sum of their losses ([DeeBERT](https://aclanthology.org/2020.acl-main.204/), section 3.1);
- **five shallow models**, the first 2, 4, 6, 8 or 10 layers of BERT, each fine-tuned on its own with one exit after its last layer.

Every model except the two-stage model's added exits is fine-tuned with the settings Larson and others used with BERT-large on CLINC150, listed in their repository's `hyperparameters.csv`: 5 epochs in batches of 32, at a learning rate of 4e-5 that rises from zero over the first 10% of steps and falls back to zero by the end.
- The learning rate sets the size of each step the weights take. The optimiser turns each batch's gradients, how the loss would change as each weight changes, into those steps.
- The optimiser is AdamW with a weight decay of 0.01, a gentle pull of every weight towards zero.
- As in BERT's own training code ([`optimization.py`](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/optimization.py)), biases and layer normalisation are left out of the decay, and the gradients are scaled down whenever their combined size exceeds 1 (clipping).
- AdamW's other settings are PyTorch's defaults. Two differ from BERT's code. Epsilon, a tiny number that stops a division by zero, is 1e-8 rather than 1e-6. And PyTorch applies Adam's bias correction, which allows for its running averages starting at zero; BERT's code leaves it out, so its steps are larger: about twice PyTorch's when the warm-up ends, and still about 5% larger at the last step.

The exits added in the second stage learn for 5 epochs at a learning rate of 2e-4, with the same schedule and optimiser. They learn from the [CLS] vectors of the frozen layers, computed once with dropout off, as the exits will see them when answering.

Every model keeps its weights from the last epoch. The seed fixes the starting weights of the new layers, the dropout and the order of the training requests.

**Why.**
- Joint and two-stage training are the two standard ways to train exits. The two-stage model's last exit is exactly the full model, so any difference in its answers comes from stopping early; the joint model's exits shape the shared layers too, which may help the early exits or harm the last one.
- Shallow models are the comparison early exits must beat. A model that always runs its first 4 layers costs a third as much as the full model, every time, with no rule to tune. In CascadeBERT's Table 2 ([Li and others, 2021](https://aclanthology.org/2021.findings-emnlp.43/)), BERT's first 4 layers fine-tuned alone averaged 76.5 over six tasks from GLUE, a standard set of English text tasks, against 72.3 for DeeBERT and 75.9 for PABEE, all running about a third of BERT's layers. The scores are on the tasks' test sets.
- Five seeds show how much a result moves by chance. PyTorch lists some operations on Apple's GPU as not exactly repeatable, among them one that fine-tuning uses ([PyTorch 2.15's documentation](https://docs.pytorch.org/docs/2.15/generated/torch.use_deterministic_algorithms.html)), so training may not repeat exactly even with a fixed seed, and the spread covers that too.
- Computing the frozen layers' vectors once means the second stage runs the network over the training requests a single time, instead of once per epoch, and never works out gradients for it.

**Alternatives.**
- **Equal weights for the joint loss**, as in The Right Tool for the Job ([Schwartz and others, 2020](https://aclanthology.org/2020.acl-main.593/)) and BERxiT's joint scheme.
- **Weights that grow during training.** PABEE says its weights follow [Kaya and others (2019)](https://arxiv.org/abs/1810.07052), but Kaya and others raise each exit's weight gradually during training, up to its share of the network's computation (section 3), where PABEE fixes the weights from the start.
- **BERxiT's alternating scheme**, which switches between the last exit's loss and the sum of all of them, did better than joint training in later layers in its tests.
- **Self-distillation**, in which the early exits learn to imitate the last one (FastBERT).
- **Running the frozen layers again on every pass, with dropout on.** DeeBERT's [published code](https://github.com/huggingface/transformers/blob/v4.40.0/examples/research_projects/deebert/run_glue_deebert.py) does this, and reuses the first stage's learning rate and epochs. Dropout would show each exit slightly different versions of every request, which may help it generalise, at the cost of running the whole network for every batch.
- **Tuning the learning rate and epochs on validation**, which the split rules forbid.

**Evidence.** Tests check that:
- fine-tuning a small model on the sample takes it from chance to over 90% right;
- building and fine-tuning a model on the CPU is exactly repeatable from the seed alone, and changes with another seed;
- training the added exits leaves every frozen weight untouched, starts them from the full model's trained weights, and takes them from chance to over 60% right on a small random network;
- the full model trains before the two-stage model, and each stage uses its own settings;
- a two-stage model is built only on the full model of the same seed and intents, is refused if that model is missing, and is trained again when it changes;
- a saved model gives the same answers after loading.

`make smoke` runs the whole pipeline at toy scale on the CPU, and the tests run it too. It checks that every model trains and saves its outputs, that a second run redoes nothing, and that the two-stage model's last exit gives exactly the full model's answers.

**Uncertain.**
- Larson and others used their settings with BERT-large, not BERT-base, and I found nothing saying how they chose them. They may not suit BERT-base.
- The second stage's settings are an assumption. FastBERT gives only a learning rate of 2e-4 and 5 epochs for exits on a frozen network ([Liu and others, 2020](https://aclanthology.org/2020.acl-main.537/), section 4.3), and its exits learned by imitating the last exit, not from the labels. The warm-up, decay, batch size and clipping copy the fine-tuning settings, and I haven't tried others. In the training run the added exits' loss was still falling in the fifth epoch, so they may be under-trained, which would make the two-stage model's early exits look worse than they could be.
- [Uppaal and others (2023)](https://aclanthology.org/2023.acl-long.717/) found that distance-based out-of-scope detection weakens as fine-tuning goes on, so a fixed 5 epochs may not be best for that.

## Saving what each exit says

**Decision.** After training, every model runs over the validation and test requests and the typo copies of the test requests, and the program saves every exit's logits. It also saves, at every exit, each request's Mahalanobis distance ([Lee and others, 2018](https://arxiv.org/abs/1807.03888)): how far its [CLS] vector lies from the nearest intent's training requests, allowing for how spread out and correlated the vector's numbers are. The centres and their shared spread are fitted on the in-scope training requests at each exit. The distance divides by the spread in every direction, so the spread must be non-zero in all of them (invertible), and layer normalisation, the last step of every layer, leaves one direction with none: once rescaled, each vector's numbers always sum to zero. A ridge, a tiny amount added to each dimension's variance, 1e-6 of that variance, fixes this.

**Why.**
- Saving every exit's output lets the evaluation try any exit rule offline, without running the models again.
- In Podolskiy and others' tests on CLINC150, the Mahalanobis distance had a higher AUROC than the model's own confidence for both networks they tried with each. Averaged over 10 runs, it was 95.2% against 94.1% for a convolutional network, and 98.4% against 97.1% for RoBERTa. By another measure in their Table 2, AUPR, which tracks how precise its alarms are across thresholds, it did better for RoBERTa (94.5% against 91.2%) but worse for the convolutional network (76.2% against 80.8%). With BERT-base, for which they report no confidence result, its AUROC was 97.3%.
- Fitting it on training requests only keeps out-of-scope data out of every setting. Lee and others also nudged each input before scoring it and combined the distances from several layers, tuning both on out-of-distribution examples or, in one variant, on adversarial examples: inputs altered slightly to fool the model. I use the plain distance at each exit, which has nothing to tune, as Podolskiy and others did.
- Scaling the ridge by each dimension's own variance keeps the distance independent of each dimension's units, as the distance itself is.

**Alternatives.**
- **The model's own confidence**, its largest probability, comes free with the logits, and the evaluation uses it too.
- **Distance to the nearest training requests** ([Sun and others, 2022](https://arxiv.org/abs/2204.06507)) makes no assumption about the shape of each intent's cluster, but needs the training vectors kept for every exit.
- **Averaging all word pieces' vectors over all layers** first. [Chen and others (2022)](https://aclanthology.org/2022.findings-emnlp.497/) found this raised AUROC on CLINC150 only from 97.58 to 97.88 (Table 5).

**Evidence.** Tests check that:
- the distance equals the textbook formula, is unchanged when a dimension is rescaled, and is larger for requests far from every intent;
- vectors shaped by layer normalisation have a spread that can't be inverted, and the ridge still gives them finite, sensible distances;
- the centres come from the training requests only;
- outputs come back in the order the requests went in, and every set gets each exit's logits and distances;
- saved outputs are reused, and redone when the model behind them changes.

## Harder copies of the test requests

**Decision.** Three copies of the test split have typing slips in about 5%, 10% and 20% of their letters: a letter dropped, doubled, swapped with the next one or replaced by a random letter. The slips depend only on the request, the rate and one fixed seed, so every model sees the same copies, on any Python version.

**Why.** The brief asks how adaptive inference treats difficult inputs. Requests with slips are harder versions of the same requests, with the same answers, so they show whether a model spends more computation on harder inputs and whether its answers stay reliable.

**Alternatives.** Paraphrases written by people, which would need new data; attacks built to make a model run every layer, which Han and others' survey of dynamic networks describes ([2022](https://arxiv.org/abs/2102.04906), section 7.5); and held-out intents, listed in future work.

**Uncertain.** The slips are made up, not collected from real typing, so they show only one kind of difficulty.

## Calibrating each exit

**Decision.** Each exit's logits are divided by a number of its own, its temperature, before they become probabilities: temperature scaling ([Guo and others, 2017](https://arxiv.org/abs/1706.04599)), with one temperature per exit. Each temperature is chosen to make the right intents as probable as possible, which means the lowest negative log-likelihood, on the in-scope requests of the fitting half of the validation split.

Calibration is measured on the in-scope test requests, before and after, by the expected calibration error (ECE). It sorts answers into 15 bins by confidence, takes the gap between confidence and accuracy in each bin, and averages the gaps, weighted by how many answers each bin holds. I also report ECE with bins that hold equal numbers of answers, the negative log-likelihood, and the Brier score, the mean squared gap between the probabilities and the right answer.

**Why.**
- The exit rules compare an exit's confidence with a threshold, which only makes sense if confidence means what it says: of the answers given with 90% confidence, about 90% should be right. Modern networks are often overconfident (Guo and others), and an overconfident early exit would let wrong answers out early; an underconfident one would hold right answers back and waste computation. Here almost every exit turned out underconfident (see the README).
- Dividing every logit by the same number never changes which intent wins, so accuracy stays the same. The Right Tool for the Job ([Schwartz and others, 2020](https://aclanthology.org/2020.acl-main.593/)) used one temperature per exit for its exit decisions in the same way.
- 15 equal-width bins match Guo and others. But an accurate model gives most of its answers near full confidence, where equal-width bins lump them together and can understate the error ([Kumar and others, 2019](https://arxiv.org/abs/1909.10155)). Bins of equal size are less biased ([Roelofs and others, 2022](https://arxiv.org/abs/2012.08668)), so I report both.

**Alternatives.**
- **No calibration.** The thresholds below would still be certified, but one shared threshold would mean something different at each exit.
- **Matrix scaling**, which fits a full matrix to the logits. With many classes it overfits: in Guo and others' Table 1 its ECE was 25.49% for ResNet-110 on CIFAR-100, a 100-class image task. It can also change which intent wins.

**Uncertain.** Out-of-scope requests have no right intent, so calibration covers in-scope requests only. Each temperature is fitted on 1,500 requests.

## The exit rules

**Decision.** Four rules decide where a request stops:
- **last**: every request runs to the last exit, as the full-computation baseline for any model;
- **confidence**: stop at the first exit whose calibrated confidence in its top intent reaches a threshold shared by all exits, as in The Right Tool for the Job;
- **patience**: stop once the top intent has stayed the same for a set number of exits in a row, as in PABEE;
- **gated confidence**: as confidence, but an exit may answer only if the request's Mahalanobis distance there is within the limit beyond which that exit declines requests (below). A confident early answer to an unfamiliar request is never let out; the request runs on instead.

**Why.**
- Confidence is the simplest rule and the one most used with temperature scaling. Patience needs no calibration and is the best-known alternative.
- An out-of-scope request can look confident at an early exit. Gating sends requests that look unfamiliar on to deeper exits, which may tell them apart better. Zhou and others (2023) used out-of-scope detection at every exit of a multi-exit BERT on CLINC150 for a related purpose, with a different detector.

**Alternatives.**
- **Entropy** of the probabilities instead of the top probability, as in DeeBERT and FastBERT.
- **A learned decision to exit**, as in BERxiT. The authors of HashEE ([Sun and others, 2022](https://aclanthology.org/2022.findings-acl.189/)) found that how hard a request is is itself hard to learn: their learned predictors barely beat always guessing the most common answer.
- **A threshold per exit**, which would multiply the settings to certify.

**Trade-offs.** Under the gated rule, a request that stops early is never declined there, because its distance is within that exit's limit. So every request it declines reaches the last exit and is declined there just as the last-exit rule would decline it. Its out-of-scope recall can't be higher than the last-exit rule's, and its in-scope declines are a subset of the last-exit rule's.

## Choosing exit thresholds with a guarantee

**Decision.** Each rule's setting is checked on the certifying half of the validation split. The promise is that, with 95% confidence, at most 1% of in-scope requests get a different answer from the one the model's own last exit would give. The answer is the intent picked, before any decision to decline, so the promise says nothing about how often a request is declined. The candidate thresholds, 38 of them, run from 0.9999 down to about 0.5, evenly spaced on a log scale of 1 minus the threshold; for patience, from 11 exits in a row down to 1. They are tested in that order, from the most cautious, each with an exact binomial test: the chance of seeing so few disagreements if the true rate were 1%, worked out from the binomial distribution rather than an approximation to it. The search stops at the first candidate that fails. The last one to pass is used, and if even the first fails, every request runs to the last exit. This is fixed-sequence testing within Learn then Test ([Angelopoulos and others, 2021](https://arxiv.org/abs/2110.01052), section 2 and Algorithm 1).

**Why.**
- A threshold picked by eye, or to balance accuracy against speed on the same data, makes no promise about new requests. This one does: if new requests are like the validation ones, the chance that the chosen threshold's true disagreement rate is above 1% is at most 5%.
- Agreement with the last exit needs no labels, and it isolates what stopping early changes. CAT ([Schuster and others, 2021](https://aclanthology.org/2021.emnlp-main.406/)) and CALM ([Schuster and others, 2022](https://arxiv.org/abs/2207.07061)) control early exits by agreement with the full model too, and CALM uses the same testing scheme.
- Because the order of the candidates is fixed before the data are seen, no correction for trying many candidates is needed.
- With 1,500 requests, certifying 1% means observing at most 8 disagreements, about 0.5%; that slack is the price of the promise.

**Alternatives.**
- **A Bonferroni correction** over all 38 candidates instead of a fixed order: each is tested at a 38th of the 5% allowed, so that the chance of passing any unsafe one stays at most 5%. It needs no order, but is more cautious.
- **Conformal risk control** ([Angelopoulos and others, 2022](https://arxiv.org/abs/2208.02814)), which promises the rate only on average over validation sets, not with stated confidence.
- **The methods of [Jazbec and others (2024)](https://arxiv.org/abs/2405.20915)** for early-exit networks: one promises the rate on average, like conformal risk control, and one with stated confidence, using an upper confidence bound on the risk. On CALM's summarisation model, the second saved more computation than CALM's Learn then Test procedure under the same promise (their Figure 2). Both need the average risk to fall as the threshold rises (their Propositions 1 and 2), which fixed-sequence testing doesn't need.
- **Bounding the loss of accuracy** against the last exit instead of disagreement, which needs labels and lets an early exit that corrects the last one count in its favour.

**Uncertain.**
- The promise holds for in-scope requests like the validation ones, on average over intents. It says nothing about requests with typing slips or out-of-scope requests, which the evaluation reports separately.
- It limits disagreement with the last exit, not mistakes: an early answer can differ from the last exit's and still be right.

## Declining requests

**Decision.** At the exit where a request stops, it is declined as out of scope in one of two ways:
- **by confidence**: if its calibrated confidence is below the level that 95% of the fitting half's in-scope requests reach at that exit ([Hendrycks and Gimpel, 2017](https://arxiv.org/abs/1610.02136));
- **by distance**: if its Mahalanobis distance there is beyond the distance that 95% of them stay within.

Every exit rule is tried with both, except gated confidence, which always declines by distance.

**Why.**
- The limits come from in-scope requests only, so no out-of-scope example informs them.
- Accepting 95% of in-scope requests is the usual point at which out-of-scope detectors are compared: the share of out-of-scope requests still accepted there is called FPR95.
- Confidence comes free with every answer. The distance did better in Podolskiy and others' tests.

**Alternatives.**
- **Limits set with out-of-scope examples**, as Larson and others and Zhang and others did, which this project rules out.
- **Out-of-scope requests as a 151st intent**, which Larson and others found declined fewer of them.
- **The energy score** ([Liu and others, 2020](https://arxiv.org/abs/2010.03759)), the log of the summed exponentials of the logits. The evaluation measures it at every exit but doesn't use it to decline.
- **A guaranteed false-alarm rate** for in-scope requests, certified like the exit threshold (Angelopoulos and others, 2021, section 3.4). Certifying both thresholds at once needs a joint test, which I list in [docs/future_work.md](future_work.md).

**Trade-offs.** By design about 5% of in-scope requests are declined, and a declined in-scope request counts as a wrong answer. So in-scope accuracy sits several points below the share of answers that are right. Larson and others' 96.2% came from a threshold set with out-of-scope validation requests, so it isn't comparable.

## What the evaluation measures

**Decision.** For every model and seed, on the test requests and their typo copies:
- **in-scope accuracy**: the share of in-scope requests answered with the right intent, where a declined request counts as wrong, as in Larson and others;
- **out-of-scope recall**: the share of out-of-scope requests declined, as in Larson and others;
- **the share of right answers** before declining, and the share that differ from the last exit's;
- **where declines happen**: the share of in-scope requests declined at an early exit and at the last, and how many of the early declines the last exit would have kept and answered right;
- **the rule that comes closest to breaking the promise** on each set of requests, in its worst seed, which `make evaluate` prints;
- **layers used and FLOPs** per request, averaged over in-scope and over out-of-scope requests, and how many requests stop at each layer;
- **for each exit**, as if every request stopped there: accuracy, the calibration measures above, and how well confidence, energy and distance tell in-scope from out-of-scope requests, by AUROC, AUPR with out-of-scope requests as the ones to find, and FPR95.

Results are reported as the mean and spread across the five seeds. `make evaluate` writes them to `results/evaluation.json`, and every seed's own results to `results/evaluation_seeds.json`.

**The headline comparison, fixed before seeing any test result.** The two-stage model with the confidence rule, declining by distance, against the full model declining by distance. They give the same answer at the last exit and decline in the same way, so any difference comes from stopping early. Every other combination is reported alongside it.

**Why.**
- In-scope accuracy and out-of-scope recall are Larson and others' measures, so the numbers read the same way as theirs, though the thresholds differ.
- AUROC and AUPR need no threshold, so they compare the scores themselves. FPR95 shows the cost at a fixed operating point.
- FLOPs count the arithmetic a request needs on any machine. Time is measured separately, by the benchmark, because the two can disagree.

**Uncertain.** One fixed split, with 4,500 in-scope and 1,000 out-of-scope test requests, limits how small a difference can be told from chance. The spread across seeds shows how much training varies, not how much the test sample does.

## Timing the models

**Decision.** `make benchmark` times twelve systems on this MacBook Pro, every one declining by distance with the settings the evaluation chose for its seed:
- the full model;
- two controls on the two-stage model, which give exactly the full model's answers: one runs every exit but checks none, and one checks every exit's confidence but is never confident enough to stop;
- the two-stage and joint models with the confidence and gated rules;
- the five shallow models.

For each of the five seeds, on the CPU with 8 threads and on Apple's GPU through PyTorch's MPS backend, both in 32-bit floating point, it times a fixed sample of 1,000 test requests, 818 in scope and 182 out of scope, in the test split's mix:
- **one at a time**: from the request's word pieces on the CPU to its intent and decision back on the CPU, after 50 untimed requests, in 3 rounds whose order shifts by a third of the systems each time, so that no system is always timed early or late;
- **in batches of 64**, in the sample's order, with each request dropped from its batch once its exit rule accepts it and declined at the exit that answered it, timed in the same rounds. Every system first makes one untimed pass in batches. A batched pass is short, so a passing disturbance moves it a lot; each seed's figure is the middle of its three rounds.

Reading a value back from Apple's GPU makes the CPU wait for it, so the batched code reads one number at each exit, how many requests finished there, and picks out the finished and remaining requests by position. Without a rule, only the last exit runs.

It checks every decision made while timing, in every round, against the evaluation's decision for the same request, and counts the FLOPs of those decisions on the same 1,000 requests, so that time and FLOPs describe the same work. It records the machine, the operating system, the Python and PyTorch versions, the threads, and, from 15-second samples just before and after each device's timings, the power source, the energy mode, the load and the idle processor time. It refuses to start on battery power or with less than 70% of processor time idle. If either is found just before a device's timings, it waits up to ten minutes for the machine to settle; if either is found just after them, they may have been disturbed, so it times that seed on that device again, up to three attempts in all. It stops without writing results if the machine doesn't settle, and keeps the readings of any timings it waited for or discarded.

**Why.**
- FLOPs count arithmetic, but not the cost of reading an exit's answer, of Python running each layer, or of the device waiting for each decision. Only time shows what a user would feel.
- One request at a time is how an assistant answers its users. DeeBERT, PABEE and The Right Tool for the Job timed at that batch size too, on Nvidia GPUs.
- Batches use the hardware better. A batch shrinks as requests exit, but every layer still runs on all the requests left, so early exits may save less there. [Sun and others (2022)](https://aclanthology.org/2022.findings-acl.189/) measured the largest throughput on an Nvidia GeForce RTX 3090, at the batch size that gave it: FastBERT's 3.5-fold saving in FLOPs gave 2.0 times the throughput on SNLI and 3.1 times on IMDb (Table 5).
- The two controls split what checking exits costs: running the exits' small classifiers, and checking their confidence, which on the GPU means waiting to read it back.
- Checking the decisions shows that the system timed is the system evaluated, and counting FLOPs on the timed requests compares time and FLOPs on the same work.
- Shifting the order spreads slow changes in the machine's speed, from heat or background work, over the systems.
- On this Mac, the load average stayed between about 3 and 10 while the processors were 75% to 80% idle, so idle time is the better guide here.
- Other work on the machine, such as the security software's scheduled scans, can take idle time below the floor for a while. Waiting for such a burst to end keeps it out of the timings without giving up the run, and timing a pass again keeps out a burst still running when the pass ends.
- I assume Apple's GPU prepares its code for each new batch size the first time it meets it, so the untimed pass lets every system meet its batch sizes before the timings start.

**Alternatives.**
- **PyTorch's `torch.utils.benchmark.Timer`**, which repeats one fixed statement many times. An early exit's work changes from request to request, so I time each request myself; reading the answer back as a number waits for the device to finish.
- **Timing whole passes** over the sample, which would hide the spread between requests.
- **Half precision on the GPU**, which could be faster, though I haven't tested it, and changes the answers, so the evaluation's numbers would no longer hold.
- **Compiling the model** with `torch.compile`, which could cut Python's overhead; I list it in [docs/future_work.md](future_work.md).

**Uncertain.**
- The timings hold only for this machine, its software versions, its background work and this implementation, which makes every stopping decision on the CPU in a Python loop. Another implementation, such as one that decides on the GPU, could change the GPU's results.
- A 70% idle floor still allows about three cores of other work beside an 8-thread run. Cursor, which I work in, and the machine's security software ran alongside, with the screen on; shifting the order spreads their effect, but can't remove it.
- On the GPU, the systems that check every exit varied more from round to round than the full model. Drawing the screen uses the GPU too, which may explain it; I haven't tested that, and the idle time the benchmark reads covers only the processors, not the GPU.
