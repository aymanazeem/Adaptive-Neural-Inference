# Adaptive Neural Inference

This project asks whether a neural network can spend less computation on easy inputs and more on hard ones, and still be reliable. I'm building it in PyTorch around intent classification: working out what a person wants from a short request to a virtual assistant, such as "move 50 dollars into savings", and declining requests the assistant doesn't support.

A network of this kind processes a request through a stack of layers, each refining the last one's result. I give it an early exit after each layer: a small classifier that can answer there, so that an easy request stops early and a hard one carries on through more layers.

The repository holds the data step, the network with its early exits, the training, the evaluation, the timings on Apple Silicon and the automatic checks. The reasons behind each choice are in [docs/decisions.md](docs/decisions.md).

## What I found

These results come from the standard run: eight kinds of model, each trained five times with seeds 0 to 4 by `make train`, then judged by `make evaluate` on CLINC150's 5,500 test requests, of which 1,000 are out of scope. Every setting was chosen on validation data first. Each figure is the mean ± the standard deviation over the five seeds. Computation is counted in GFLOPs, billions of floating-point operations, per request, and time is measured separately, at the end of this section. The terms are explained in the sections below.

**The comparison I fixed before seeing any test result costs accuracy.** It sets the two-stage model, stopping at the first exit confident enough and declining by distance, against the full model declining the same way. Both give the same answer at the last exit, so any difference comes from stopping early.

| | In-scope accuracy | Out-of-scope recall | Layers per in-scope request | GFLOPs per in-scope request |
| --- | ---: | ---: | ---: | ---: |
| Full model | 93.1 ± 0.2% | 89.1 ± 0.5% | 12 | 1.855 |
| Two-stage model, confidence rule | 90.1 ± 0.3% | 88.8 ± 0.6% | 6.25 ± 0.23 | 0.980 ± 0.036 |

Stopping early cuts the computation to 53% of the full model's, and only 0.41 ± 0.18% of answers differ from the full model's, within the 1% promised. But in-scope accuracy falls by 3.0 points, and nearly all of that comes from declining at the early exits. They decline 3.2 ± 0.4% of in-scope requests, and 3.0 ± 0.4 points of those are requests the full model would have kept and answered right. The requests that run to the last exit get the full model's own decision there, and they include most of the requests the full model declines: 4.9 ± 0.3% of in-scope requests are declined at the last exit, against 5.4 ± 0.2% by the full model.

**Gating the early exits on the distance avoids that cost, largely by construction.** Under the gated rule, also fixed in advance, a request may stop early only where its distance is within that exit's limit, so it is never declined there, and every request it declines is one the full model declines too. The two-stage model then keeps the full model's in-scope accuracy, 93.1 ± 0.2%, at 52% of its computation (6.19 ± 0.10 layers). Its out-of-scope recall can't be higher than the full model's, and is 87.5 ± 0.5% against 89.1 ± 0.5%. The patience rule keeps 92.4 ± 0.2% at 77% of the computation. Declining by confidence instead, after the confidence rule, keeps in-scope accuracy at 93.3 ± 0.2%, the full model's when it declines by confidence, but its out-of-scope recall is 81.0 ± 1.4%.

![Stopping at the first confident exit halves the computation but costs in-scope accuracy; gated, it keeps the full model's](docs/charts/trade_off.png)

**Shallow models are a strong baseline.** BERT's first 6 layers, fine-tuned on their own, reach 91.7 ± 0.4% at 0.929 GFLOPs, better than the two-stage model's confidence rule at about the same computation, though below the gated rule. Up to 8 layers, a shallow model answers more requests right, before declining any, than either multi-exit model's exit at the same depth: 90.2% at layer 2, against 77.3% for the joint model and 59.0% for the two-stage model. At 10 layers the three are within 0.3 points of each other.

**Training all exits together helps exits 2 to 9 and costs a little at the last.** Before declining, the joint model's exits are right 85.5% of the time at layer 3, against 66.2% for exits added to the frozen full model. At layer 1 it is right 20.5% of the time, against 30.4%, and at its last exit 95.8%, against 96.4%. With the confidence rule it stops sooner, after 5.20 ± 0.50 layers, at 91.6 ± 0.3% in-scope accuracy.

![Training all exits together makes exits 2 to 9 more accurate](docs/charts/exits.png)

**Hard and unfamiliar requests run deepest.** Under the comparison fixed in advance, 91% of out-of-scope requests and 69% of the in-scope requests answered wrong, before any declining, run all 12 layers, against 8% of those answered right.

![Out-of-scope and wrongly answered requests run deepest](docs/charts/stopping.png)

**Harder requests get more computation, and the promise doesn't cover them.** With typing slips in about 5%, 10% and 20% of letters, the two-stage model's confidence rule uses 8.27, 9.57 and 10.90 layers on average, against 6.25 on clean requests, and every model's in-scope accuracy falls: the full model's to 72.5%, 54.6% and 27.5%. The 1% promise was made for requests like the validation ones, and with slips some rules break it. For each set of requests, `make evaluate` names the rule whose answers differ most often from its last exit's:

| Requests | Rule whose answers differ most | Mean over seeds | Worst seed |
| --- | --- | ---: | ---: |
| Test requests | joint, confidence rule | 0.56% | 0.78% |
| Slips in about 5% of letters | joint, patience rule | 1.40% | 1.64% |
| Slips in about 10% of letters | joint, patience rule | 1.88% | 2.58% |
| Slips in about 20% of letters | joint, patience rule | 2.45% | 2.82% |

![With more typing slips the early exits use more layers, and every model's accuracy falls](docs/charts/typos.png)

**Almost every exit was underconfident, and temperature scaling reduces the error.** Every fitted temperature is below 1, which means the exit's probabilities were too cautious, except at the two-stage model's 10th and 11th exits, where they lie close to 1, up to 1.07. On average over the seeds, scaling reduces the calibration error at every exit, from as much as 54% to at most 9.0%. The first exits stay poorly calibrated, though: from 3.6% to 7.7% after scaling for the two-stage model's first three, and from 4.2% to 9.0% for the joint model's first five. For the full model the error falls from 1.83% to 0.83% measured with bins of equal width, and from 1.70% to 1.46% with bins that each hold the same number of answers, which are less biased.

![On average over the seeds, temperature scaling reduces every exit's calibration error](docs/charts/calibration.png)

**At the last exit the distance spots out-of-scope requests better than confidence.** At the full model's last exit, its AUROC is 97.7 ± 0.1%, against 96.1 ± 0.1% for confidence, close to the 97.3% that [Podolskiy and others (2021)](https://arxiv.org/abs/2101.03778) report for BERT-base (Table 2). Its AUROC passes 95% from layer 3 in the joint model, but only from layer 10 in the two-stage model, and at the two-stage model's exits 6 to 9 confidence does better than the distance.

![At the last exit the distance separates out-of-scope requests better than confidence](docs/charts/out_of_scope.png)

**There is room for better exit rules.** If every in-scope request could stop at the first exit that answers it right, the two-stage model would need 2.71 ± 0.03 layers on average and get 98.3 ± 0.1% right. No real rule can know that in advance, but the gap to 6.25 layers shows how much a better rule could save.

<details>
<summary>Every model and exit rule, as <code>make evaluate</code> prints it</summary>

On the test requests, as the mean ± standard deviation over the seeds. In-scope accuracy, out-of-scope recall and the share that differs from the last exit are percentages; layers and GFLOPs are per in-scope request.

| Model | Exit rule and how it declines | In-scope accuracy | Out-of-scope recall | Layers | GFLOPs | Differs from last exit |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| full | last exit, declining by confidence | 93.3 ± 0.2 | 82.9 ± 1.0 | 12.00 ± 0.00 | 1.854 ± 0.000 | 0.00 ± 0.00 |
| full | last exit, declining by distance | 93.1 ± 0.2 | 89.1 ± 0.5 | 12.00 ± 0.00 | 1.855 ± 0.000 | 0.00 ± 0.00 |
| joint | last exit, declining by confidence | 92.7 ± 0.2 | 78.5 ± 2.3 | 12.00 ± 0.00 | 1.854 ± 0.000 | 0.00 ± 0.00 |
| joint | last exit, declining by distance | 92.6 ± 0.1 | 87.0 ± 1.0 | 12.00 ± 0.00 | 1.855 ± 0.000 | 0.00 ± 0.00 |
| joint | confidence exit, declining by distance | 91.6 ± 0.3 | 87.0 ± 1.2 | 5.20 ± 0.50 | 0.806 ± 0.077 | 0.56 ± 0.17 |
| joint | gated exit, declining by distance | 92.7 ± 0.2 | 83.9 ± 0.8 | 5.01 ± 0.33 | 0.781 ± 0.052 | 0.56 ± 0.10 |
| joint | patience exit, declining by distance | 92.6 ± 0.2 | 86.9 ± 0.8 | 8.62 ± 0.38 | 1.342 ± 0.059 | 0.52 ± 0.06 |
| two_stage | last exit, declining by confidence | 93.3 ± 0.2 | 82.9 ± 1.0 | 12.00 ± 0.00 | 1.854 ± 0.000 | 0.00 ± 0.00 |
| two_stage | last exit, declining by distance | 93.1 ± 0.2 | 89.1 ± 0.5 | 12.00 ± 0.00 | 1.855 ± 0.000 | 0.00 ± 0.00 |
| two_stage | confidence exit, declining by distance | 90.1 ± 0.3 | 88.8 ± 0.6 | 6.25 ± 0.23 | 0.980 ± 0.036 | 0.41 ± 0.18 |
| two_stage | gated exit, declining by distance | 93.1 ± 0.2 | 87.5 ± 0.5 | 6.19 ± 0.10 | 0.973 ± 0.016 | 0.44 ± 0.13 |
| two_stage | patience exit, declining by distance | 92.4 ± 0.2 | 88.4 ± 0.9 | 9.15 ± 0.37 | 1.424 ± 0.058 | 0.29 ± 0.06 |
| first_2 | last exit, declining by confidence | 88.5 ± 0.5 | 60.3 ± 1.7 | 2.00 ± 0.00 | 0.310 ± 0.000 | 0.00 ± 0.00 |
| first_2 | last exit, declining by distance | 88.1 ± 0.4 | 80.3 ± 1.9 | 2.00 ± 0.00 | 0.312 ± 0.000 | 0.00 ± 0.00 |
| first_4 | last exit, declining by confidence | 89.9 ± 0.4 | 68.1 ± 1.6 | 4.00 ± 0.00 | 0.619 ± 0.000 | 0.00 ± 0.00 |
| first_4 | last exit, declining by distance | 89.6 ± 0.6 | 83.6 ± 1.0 | 4.00 ± 0.00 | 0.620 ± 0.000 | 0.00 ± 0.00 |
| first_6 | last exit, declining by confidence | 92.0 ± 0.3 | 76.7 ± 1.3 | 6.00 ± 0.00 | 0.928 ± 0.000 | 0.00 ± 0.00 |
| first_6 | last exit, declining by distance | 91.7 ± 0.4 | 87.5 ± 1.7 | 6.00 ± 0.00 | 0.929 ± 0.000 | 0.00 ± 0.00 |
| first_8 | last exit, declining by confidence | 92.5 ± 0.5 | 80.9 ± 1.6 | 8.00 ± 0.00 | 1.236 ± 0.000 | 0.00 ± 0.00 |
| first_8 | last exit, declining by distance | 92.3 ± 0.3 | 88.3 ± 0.7 | 8.00 ± 0.00 | 1.238 ± 0.000 | 0.00 ± 0.00 |
| first_10 | last exit, declining by confidence | 93.1 ± 0.4 | 82.6 ± 2.4 | 10.00 ± 0.00 | 1.545 ± 0.000 | 0.00 ± 0.00 |
| first_10 | last exit, declining by distance | 92.8 ± 0.2 | 89.6 ± 1.2 | 10.00 ± 0.00 | 1.546 ± 0.000 | 0.00 ± 0.00 |

`results/evaluation.json` holds every measure for every exit, rule and set of requests, and `results/evaluation_seeds.json` each seed's own results.

</details>

### How long it takes

**On this Mac's CPU, stopping early saves time, a little less than the FLOPs suggest; on its GPU it costs time one request at a time, and saves a little in batches, on average over the seeds.** I timed every model on the MacBook Pro this project runs on: an Apple M1 Max with 8 performance and 2 efficiency cores and 32 GB of memory, running macOS 26.7.1, Python 3.13.16 and PyTorch 2.15.0, in 32-bit floating point. It was on mains power in its automatic energy mode, with the screen on, and its processors were 75% to 80% idle in the 15-second samples taken before and after each device's timings; Cursor, which I work in, and the machine's security software ran alongside. For each of the five seeds, the same 1,000 test requests, 182 of them out of scope, were timed one at a time after a warm-up, and in batches of 64, in three rounds. Every decision made while timing matched the evaluation's, and the FLOPs are counted on the same requests, so they differ from those above, which count in-scope test requests only.

| Mean time per request, one at a time | CPU, 8 threads | Apple's GPU | GFLOPs |
| --- | ---: | ---: | ---: |
| Full model | 26.41 ± 0.36 ms | 5.98 ± 0.14 ms | 1.901 |
| Two-stage model, running every exit but checking none | 27.97 ± 0.45 ms | 6.52 ± 0.14 ms | 1.917 |
| Two-stage model, checking every exit but never stopping early | 28.46 ± 0.63 ms | 11.61 ± 1.44 ms | 1.917 |
| Two-stage model, confidence rule | 17.18 ± 0.46 ms | 7.15 ± 0.54 ms | 1.169 ± 0.037 |
| Two-stage model, gated rule | 18.68 ± 0.47 ms | 7.48 ± 0.34 ms | 1.166 ± 0.018 |
| Joint model, confidence rule | 15.01 ± 0.97 ms | 6.36 ± 0.39 ms | 1.006 ± 0.069 |
| First 6 layers alone | 13.47 ± 0.28 ms | 3.79 ± 0.20 ms | 0.952 |

On the CPU, the two-stage model's confidence rule takes 65% of the full model's time and needs 61% of its FLOPs; the joint model's takes 57% and needs 53%. Checking an exit after every layer costs time that FLOPs hardly count. Running the two-stage model's 11 extra exits makes a request 1.56 ms slower, 6% more, and checking each exit's confidence adds about 0.5 ms more, though the exits add under 1% to the FLOPs.

On Apple's GPU, checking the exits is what costs. Running every exit without checking any adds 0.54 ms, 9% more. But to check an exit, the program has to wait for the GPU to finish it and read its answer back. That adds about 5.1 ms more on average, and 4.2 ms for the median request, the one in the middle: checking every exit without ever stopping takes 194% of the full model's mean time and 180% of its median. A third of that system's rounds were much slower than the rest, at 11.9 to 16.1 ms a request against 10.3 to 10.8 ms, while the full model's rounds took 5.8 to 6.3 ms. Drawing the screen uses the GPU too, which may explain it, though I haven't tested that; the idle time read before and after each device's timings covers only the processors. So, on average over the seeds, stopping early makes requests slower there: the two-stage model takes 120% of the full model's time with the confidence rule and 125% with the gated rule, and the joint model 106% and 120%. Shallow models have no exits to check and save time on both: the first 6 layers take 51% of the full model's time on the CPU and 63% on the GPU.

In batches of 64, the early-exit models answer 27% to 52% more requests a second than the full model on the CPU, and 7% to 19% more on the GPU, on average over the seeds; on the GPU, one read at each exit serves the whole batch. [Sun and others (2022)](https://aclanthology.org/2022.findings-acl.189/) found a similar gap in batches on an Nvidia GeForce RTX 3090, where FastBERT's 3.5-fold saving in FLOPs gave 2.0 and 3.1 times the throughput on two datasets.

![One request at a time, stopping early saves time on the CPU and costs time on Apple's GPU](docs/charts/latency.png)

<details>
<summary>Every system timed, as <code>make benchmark</code> prints it</summary>

As the mean ± standard deviation over the five seeds. Requests a second in batches is the middle of three rounds for each seed. The last column is the lowest share, over the seeds and rounds, of the timed decisions that matched the evaluation's.

| System | Device | Median per request (ms) | Mean per request (ms) | 90th percentile (ms) | Requests a second in batches | Agrees with the evaluation |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| full, last exit, declining by distance | cpu | 26.66 ± 0.23 | 26.41 ± 0.36 | 27.94 ± 0.56 | 388 ± 6 | 100.0% |
| full, last exit, declining by distance | mps | 5.94 ± 0.14 | 5.98 ± 0.14 | 6.74 ± 0.22 | 1135 ± 40 | 100.0% |
| two_stage, every exit run, none read, declining by distance | cpu | 28.18 ± 0.30 | 27.97 ± 0.45 | 29.45 ± 0.63 | 376 ± 9 | 100.0% |
| two_stage, every exit run, none read, declining by distance | mps | 6.48 ± 0.15 | 6.52 ± 0.14 | 7.30 ± 0.18 | 1129 ± 21 | 100.0% |
| two_stage, every exit checked, none taken, declining by distance | cpu | 28.73 ± 0.54 | 28.46 ± 0.63 | 29.95 ± 0.77 | 371 ± 5 | 100.0% |
| two_stage, every exit checked, none taken, declining by distance | mps | 10.67 ± 0.29 | 11.61 ± 1.44 | 14.58 ± 6.84 | 973 ± 27 | 100.0% |
| two_stage, confidence exit, declining by distance | cpu | 15.82 ± 0.70 | 17.18 ± 0.46 | 28.76 ± 0.49 | 533 ± 10 | 100.0% |
| two_stage, confidence exit, declining by distance | mps | 6.51 ± 0.33 | 7.15 ± 0.54 | 10.96 ± 0.43 | 1269 ± 76 | 100.0% |
| two_stage, gated exit, declining by distance | cpu | 17.11 ± 0.66 | 18.68 ± 0.47 | 31.57 ± 0.56 | 495 ± 13 | 100.0% |
| two_stage, gated exit, declining by distance | mps | 6.73 ± 0.28 | 7.48 ± 0.34 | 12.07 ± 0.31 | 1209 ± 53 | 100.0% |
| joint, confidence exit, declining by distance | cpu | 13.57 ± 1.45 | 15.01 ± 0.97 | 28.38 ± 0.61 | 590 ± 30 | 100.0% |
| joint, confidence exit, declining by distance | mps | 5.81 ± 0.57 | 6.36 ± 0.39 | 10.95 ± 0.31 | 1346 ± 176 | 100.0% |
| joint, gated exit, declining by distance | cpu | 14.37 ± 1.30 | 16.04 ± 0.77 | 31.23 ± 0.70 | 556 ± 20 | 100.0% |
| joint, gated exit, declining by distance | mps | 6.02 ± 0.59 | 7.18 ± 1.06 | 12.81 ± 1.64 | 1317 ± 82 | 100.0% |
| first_2, last exit, declining by distance | cpu | 4.85 ± 0.11 | 4.87 ± 0.10 | 5.19 ± 0.13 | 2111 ± 106 | 100.0% |
| first_2, last exit, declining by distance | mps | 1.85 ± 0.03 | 1.94 ± 0.06 | 2.34 ± 0.24 | 5192 ± 206 | 100.0% |
| first_4, last exit, declining by distance | cpu | 9.25 ± 0.14 | 9.18 ± 0.16 | 9.71 ± 0.17 | 1126 ± 20 | 100.0% |
| first_4, last exit, declining by distance | mps | 2.72 ± 0.03 | 2.80 ± 0.03 | 3.28 ± 0.17 | 3059 ± 49 | 100.0% |
| first_6, last exit, declining by distance | cpu | 13.59 ± 0.28 | 13.47 ± 0.28 | 14.22 ± 0.34 | 764 ± 12 | 100.0% |
| first_6, last exit, declining by distance | mps | 3.66 ± 0.08 | 3.79 ± 0.20 | 4.39 ± 0.40 | 2180 ± 35 | 100.0% |
| first_8, last exit, declining by distance | cpu | 17.99 ± 0.36 | 17.78 ± 0.36 | 18.75 ± 0.44 | 577 ± 9 | 100.0% |
| first_8, last exit, declining by distance | mps | 4.43 ± 0.13 | 4.53 ± 0.17 | 5.16 ± 0.29 | 1687 ± 39 | 100.0% |
| first_10, last exit, declining by distance | cpu | 22.36 ± 0.43 | 22.10 ± 0.43 | 23.31 ± 0.49 | 463 ± 7 | 100.0% |
| first_10, last exit, declining by distance | mps | 5.32 ± 0.12 | 5.38 ± 0.18 | 6.10 ± 0.26 | 1370 ± 33 | 100.0% |

`results/benchmark.json` holds every round, seed and setting, the FLOPs of each system's decisions, and the machine's power, load and idle time before and after each device's timings.

</details>

**Limits.** These results rest on one dataset with one fixed split, and its out-of-scope requests may be easier to spot than those a real assistant meets (see [docs/decisions.md](docs/decisions.md)). The typing slips are made up. The timings hold only for this machine, its software versions, its background work and this implementation, which makes every stopping decision on the CPU; deciding on the GPU could change the GPU's results.

## The data

I use CLINC150 (Larson and others, 2019), a public set of requests to a virtual assistant. Each of its 22,500 in-scope requests is labelled with one of 150 intents, the job the person wants done, across 10 areas such as banking, travel and small talk. Another 1,200 requests are out of scope: they match none of the intents, and a good assistant should decline them.

`make data` downloads the full version of the dataset from a fixed commit of its repository. It checks the file's SHA-256 fingerprint, a value computed from the file's exact bytes, so that any change to the file shows. It also checks the sizes the authors published, and counts the requests that repeat across splits.

| Split | In scope | Out of scope | What I use it for |
| --- | ---: | ---: | --- |
| Training | 15,000 | 100, never used | Training the models |
| Validation | 3,000 | 100, not used to choose anything | Choosing settings after training, such as when a request may take an early exit and when to decline it |
| Test | 4,500 | 1,000 | The reported results, and nothing else |

No model sees an out-of-scope request while training, so the test shows how each one treats requests that fit none of the intents it was trained on. Ignoring case and punctuation, 26 in-scope test requests (0.6%) repeat the wording of a training request, and 2 of those carry a different intent there. No out-of-scope test request repeats a training request.

## The network

The network is BERT-base (Devlin and others, 2019), a language model that Google pretrained on large amounts of English text and published, with 109 million weights, the numbers a network learns. Training fine-tunes it, adjusting those weights to classify CLINC150's intents.

BERT first splits a request into word pieces from a fixed vocabulary: common words stay whole and rarer ones split into parts. CLINC150's requests average 11.0 word pieces, counting the markers BERT adds at the start and end, and the longest has 33. Each piece becomes a vector of 768 numbers, and 12 layers refine all of them in turn. In each layer, every piece takes in information from every other piece (self-attention), then each is transformed on its own.

I wrote the 12 layers out in PyTorch myself, rather than calling a library's version, so that the network can run one layer at a time and stop after any of them. Loaded with Google's published weights, my version gives the same output as Hugging Face's reference implementation of BERT to within 0.00005 at every layer, on the requests the tests try.

An exit is a small classifier that reads the vector of the first piece after one layer and gives each of the 150 intents a score. It starts from a layer BERT learned in pretraining, by judging whether one sentence follows another. I count computation in FLOPs, floating-point operations. I count the matrix products, which are almost all of the arithmetic, and each multiplication and each addition in them counts as one. For a request of average length, a layer takes 156 million FLOPs and an exit 1.4 million, 0.9% as much. The same code builds the three kinds of model I compare:

- **the full model**: all 12 layers, with one exit after the last;
- **multi-exit models**: an exit after every layer, so a request can stop after any of them;
- **shallow models**: only the first few layers, with one exit after the last, for comparison with stopping early.

## Training

Every model is fine-tuned on the 15,000 training requests and never sees a validation or test request while training. I train each kind of model five times, with seeds 0 to 4. A seed fixes the random starting weights of the new layers, the order of the training requests and the dropout, which switches off a random share of the network's values at each training step so that it can't lean on any one of them. The five runs show how much results vary by chance alone.

- **The full model** and **the shallow models** (the first 2, 4, 6, 8 or 10 layers) are fine-tuned with the settings Larson and others used on CLINC150 with BERT-large, a bigger version of BERT. I don't tune them on this data, which keeps the validation split free for choices made after training. These are 5 epochs (passes over the training requests) in batches of 32. The learning rate, the size of each adjustment to the weights, is 4e-5, rising from zero over the first 10% of steps and falling back to zero by the end. The model kept is the one after the last epoch.
- **The multi-exit model trained jointly** learns all 12 exits at once, with the same settings, from one combined loss: each exit's cross-entropy, a measure of how wrong its probabilities are, weighted by its depth, as in PABEE ([Zhou and others, 2020](https://arxiv.org/abs/2006.04152)).
- **The multi-exit model trained in two stages** is the full model, frozen, with exits added after its first 11 layers and trained on their own, as in DeeBERT ([Xin and others, 2020](https://aclanthology.org/2020.acl-main.204/)). Its last exit is therefore exactly the full model, so any difference in its answers comes from stopping early.

Training runs on the MacBook Pro's Apple GPU, through PyTorch's MPS backend. PyTorch lists some operations on that GPU as not exactly repeatable, among them one that training uses whenever it adjusts how word pieces become vectors, before the first layer ([PyTorch 2.15's documentation](https://docs.pytorch.org/docs/2.15/generated/torch.use_deterministic_algorithms.html)). So training may not repeat exactly even with a fixed seed, which is another reason for five seeds. After training, the program runs every model over the validation and test requests and saves what every exit says. It also saves how far each request lies from the training requests at each exit, the Mahalanobis distance ([Lee and others, 2018](https://arxiv.org/abs/1807.03888)), a score for spotting out-of-scope requests. From these, the evaluation can try any rule for stopping early without running the models again.

To test harder versions of the requests, it also runs every model on three copies of the test split with typing slips added to about 5%, 10% and 20% of the letters: a letter dropped, doubled, swapped with the next or replaced. The slips are the same for every model.

## Judging the models

The evaluation reads the saved outputs and never runs a model again. It chooses every setting it needs on the validation split before it reads a single test request. The validation split is cut into two halves of 1,550 requests, each with 10 requests of every intent and 50 out-of-scope requests, and only the in-scope ones are used:

- **Calibration.** A model's confidence, the probability it gives its top intent, should mean what it says: of the answers it gives with 90% confidence, about 90% should be right. Each exit gets a temperature, a number its scores are divided by ([Guo and others, 2017](https://arxiv.org/abs/1706.04599)), fitted on the first half to make the right intents as probable as possible, which usually brings its confidence closer to its accuracy. This never changes which intent an exit picks.
- **Exit rules.** The confidence rule stops a request at the first exit whose confidence reaches a threshold. The patience rule stops once several exits in a row agree. The gated rule is the confidence rule, except that an exit may only answer a request that looks like the training requests by its Mahalanobis distance. The last-exit rule runs every request through every layer, as the baseline.
- **A guaranteed threshold.** Each rule tests its thresholds on the second half in a fixed order, from the most cautious, and uses the last one that passes a statistical test before one fails. The test checks a promise: with 95% confidence, at most 1% of in-scope requests get a different answer from the one the last exit would give ([Angelopoulos and others, 2021](https://arxiv.org/abs/2110.01052)). The answer here is the intent picked, before any decision to decline. The promise holds for requests like the validation ones.
- **Declining.** Where a request stops, it is declined as out of scope if its confidence is lower, or in the second version its distance larger, than 95% of the first half's in-scope requests manage at that exit. So about 5% of in-scope requests are declined by design, and no out-of-scope request informs any limit.

On the test requests and their typo copies, it then measures:
- **in-scope accuracy**, the share of in-scope requests given the right intent, where a declined in-scope request counts as wrong;
- **out-of-scope recall**, the share of out-of-scope requests declined;
- **calibration error**, the average gap between confidence and accuracy, before and after the temperatures;
- **how well each exit's scores separate** in-scope from out-of-scope requests, by AUROC: the chance that a random in-scope request looks more in scope than a random out-of-scope one;
- **the layers and FLOPs** each request uses.

The comparison I fixed before seeing any test result is the two-stage model with the confidence rule, declining by distance, against the full model declining by distance. Both give the same answer at the last exit and decline the same way, so any difference comes from stopping early. Every other combination is reported too, and every number is the mean and spread over the five seeds.

## Running it

You need `make` and Python 3.12, 3.13 or 3.14, the versions the project supports. The automatic checks on GitHub use Python 3.13. On an Apple Silicon Mac, `make install` installs PyTorch's standard build, which can use Apple's GPU; on Linux, its CPU-only build.

```
make install PYTHON=python3.13   # creates .venv and installs the pinned packages
make data                        # downloads CLINC150 and BERT (440 MB), checks them, and prints the figures above
make train                       # trains every model with every seed, then saves each exit's outputs; takes hours
make evaluate                    # chooses every setting on validation data, then judges every model on the test requests
make benchmark                   # times every model on the CPU and Apple's GPU; about an hour and a half, on mains power, with other work stopped
make charts                      # draws the charts above from the evaluation's and benchmark's results
make test                        # runs the tests, which need no downloads
make smoke                       # runs the whole pipeline at toy scale on the CPU, in under a minute
```

`make train` keeps each trained model and its saved outputs in `checkpoints/`, which Git ignores, and skips any that are already done, so it can be stopped and resumed. It trains a two-stage model again if the full model below it has changed, and saves a model's outputs again if the model has changed.

`make smoke` uses a tiny network with random weights and the small sample of requests the tests use, in a throwaway folder. It shows that every step runs and hands the next what it needs, and says nothing about the real results.

Three tests need Google's downloaded files: one compares my network with Hugging Face's on the real weights, and two check the tokeniser and the published settings. They run once `make data` has downloaded the files, and are skipped otherwise, as on GitHub.

## Sources and credits

| Data | What I use it for | Licence |
| --- | --- | --- |
| [CLINC150](https://github.com/clinc/oos-eval), the full version at commit `828f809` | Training and evaluating every model | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), credited to Larson and others (2019) and Clinc. `make data` downloads it, and Git ignores it. |
| [BERT-base, uncased](https://huggingface.co/google-bert/bert-base-uncased), revision `86b5e09` | The pretrained weights every model starts from, and its tokeniser | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0), credited to Google (Devlin and others, 2019). `make data` downloads it, and Git ignores it. |

Larson, S., Mahendran, A., Peper, J. J., Clarke, C., Lee, A., Hill, P., Kummerfeld, J. K., Leach, K., Laurenzano, M. A., Tang, L. and Mars, J. (2019), "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction", EMNLP-IJCNLP 2019, [aclanthology.org/D19-1131](https://aclanthology.org/D19-1131/).

Devlin, J., Chang, M.-W., Lee, K. and Toutanova, K. (2019), "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", NAACL-HLT 2019, [aclanthology.org/N19-1423](https://aclanthology.org/N19-1423/).

Google Research, BERT's training code, [`optimization.py` at commit `eedf571`](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/optimization.py), for two fine-tuning settings: its weight decay, a gentle pull of every weight towards zero that leaves out biases and layer normalisation, and its gradient clipping, which scales the gradients down whenever their combined size exceeds 1.

Xin, J., Tang, R., Lee, J., Yu, Y. and Lin, J. (2020), "DeeBERT: Dynamic Early Exiting for Accelerating BERT Inference", ACL 2020, [aclanthology.org/2020.acl-main.204](https://aclanthology.org/2020.acl-main.204/).

Zhou, W., Xu, C., Ge, T., McAuley, J., Xu, K. and Wei, F. (2020), "BERT Loses Patience: Fast and Robust Inference with Early Exit", NeurIPS 2020, [arxiv.org/abs/2006.04152](https://arxiv.org/abs/2006.04152).

Liu, W., Zhou, P., Wang, Z., Zhao, Z., Deng, H. and Ju, Q. (2020), "FastBERT: a Self-distilling BERT with Adaptive Inference Time", ACL 2020, [aclanthology.org/2020.acl-main.537](https://aclanthology.org/2020.acl-main.537/).

Lee, K., Lee, K., Lee, H. and Shin, J. (2018), "A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks", NeurIPS 2018, [arxiv.org/abs/1807.03888](https://arxiv.org/abs/1807.03888).

Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017), "On Calibration of Modern Neural Networks", ICML 2017, [arxiv.org/abs/1706.04599](https://arxiv.org/abs/1706.04599).

Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I. and Lei, L. (2021), "Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control", [arxiv.org/abs/2110.01052](https://arxiv.org/abs/2110.01052).

Podolskiy, A., Lipin, D., Bout, A., Artemova, E. and Piontkovskaya, I. (2021), "Revisiting Mahalanobis Distance for Transformer-Based Out-of-Domain Detection", AAAI 2021, [arxiv.org/abs/2101.03778](https://arxiv.org/abs/2101.03778).

Hendrycks, D. and Gimpel, K. (2017), "A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks", ICLR 2017, [arxiv.org/abs/1610.02136](https://arxiv.org/abs/1610.02136).

Liu, W., Wang, X., Owens, J. D. and Li, Y. (2020), "Energy-based Out-of-distribution Detection", NeurIPS 2020, [arxiv.org/abs/2010.03759](https://arxiv.org/abs/2010.03759).

Roelofs, R., Cain, N., Shlens, J. and Mozer, M. C. (2022), "Mitigating Bias in Calibration Error Estimation", AISTATS 2022, [arxiv.org/abs/2012.08668](https://arxiv.org/abs/2012.08668).

Sun, T., Liu, X., Zhu, W., Geng, Z., Wu, L., He, Y., Ni, Y., Xie, G., Huang, X. and Qiu, X. (2022), "A Simple Hash-Based Early Exiting Approach For Language Understanding and Generation", Findings of ACL 2022, [aclanthology.org/2022.findings-acl.189](https://aclanthology.org/2022.findings-acl.189/).

Schwartz, R., Stanovsky, G., Swayamdipta, S., Dodge, J. and Smith, N. A. (2020), "The Right Tool for the Job: Matching Model and Instance Complexities", ACL 2020, [aclanthology.org/2020.acl-main.593](https://aclanthology.org/2020.acl-main.593/).

PyTorch 2.15 documentation, [`torch.use_deterministic_algorithms`](https://docs.pytorch.org/docs/2.15/generated/torch.use_deterministic_algorithms.html), which lists the operations that are normally not repeatable, including on Apple's GPU.

Built with PyTorch 2.15, Hugging Face's tokenizers and safetensors libraries for the tokeniser and the weights file, and matplotlib for the charts. Hugging Face's transformers library is used only by the tests, as the reference my network is checked against. `requirements.txt` pins every version.

The test file `data/fixtures/clinc_sample.json` follows CLINC150's format, but its requests are my own, and none matches a request in CLINC150.

## Licence

The code is under the [MIT licence](LICENSE). CLINC150 and BERT keep their own licences, listed above.
