# Adaptive Neural Inference

This project asks whether a neural network can spend less computation on easy inputs and more on hard ones, and still be reliable. I'm building it in PyTorch around intent classification: working out what a person wants from a short request to a virtual assistant, such as "move 50 dollars into savings", and declining requests the assistant doesn't support.

A network of this kind processes a request through a stack of layers, each refining the last one's result. I plan to give it an early exit after each layer: a small classifier that can answer there, so that an easy request stops early and a hard one carries on through more layers.

Right now the repository holds the data step, the network with its early exits, the training, and the automatic checks. The evaluation and the timings on Apple Silicon follow in later changes, and this page will describe each one, with its results, as it lands. The reasons behind each choice are in [docs/decisions.md](docs/decisions.md).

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

The network is BERT-base (Devlin and others, 2019), a language model that Google pretrained on large amounts of English text and published, with 109 million weights, the numbers a network learns. Training will fine-tune it, adjusting those weights to classify CLINC150's intents.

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

Training runs on the MacBook Pro's Apple GPU, through PyTorch's MPS backend. Some of its operations are not exactly repeatable, even with a fixed seed, which is another reason for five seeds. After training, the program runs every model over the validation and test requests and saves what every exit says. It also saves how far each request lies from the training requests at each exit, the Mahalanobis distance, a score for spotting out-of-scope requests. From these, the evaluation can try any rule for stopping early without running the models again.

To test harder versions of the requests, it also runs every model on three copies of the test split with typing slips added to about 5%, 10% and 20% of the letters: a letter dropped, doubled, swapped with the next or replaced. The slips are the same for every model.

## Running it

You need `make` and Python 3.12, 3.13 or 3.14, the versions the project supports. The automatic checks on GitHub use Python 3.13. On an Apple Silicon Mac, `make install` installs PyTorch's standard build, which can use Apple's GPU; on Linux, its CPU-only build.

```
make install PYTHON=python3.13   # creates .venv and installs the pinned packages
make data                        # downloads CLINC150 and BERT (440 MB), checks them, and prints the figures above
make train                       # trains every model with every seed, then saves each exit's outputs; takes hours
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

Xin, J., Tang, R., Lee, J., Yu, Y. and Lin, J. (2020), "DeeBERT: Dynamic Early Exiting for Accelerating BERT Inference", ACL 2020, [aclanthology.org/2020.acl-main.204](https://aclanthology.org/2020.acl-main.204/).

Zhou, W., Xu, C., Ge, T., McAuley, J., Xu, K. and Wei, F. (2020), "BERT Loses Patience: Fast and Robust Inference with Early Exit", NeurIPS 2020, [arxiv.org/abs/2006.04152](https://arxiv.org/abs/2006.04152).

Built with PyTorch 2.15, and Hugging Face's tokenizers and safetensors libraries for the tokeniser and the weights file. Hugging Face's transformers library is used only by the tests, as the reference my network is checked against. `requirements.txt` pins every version.

The test file `data/fixtures/clinc_sample.json` follows CLINC150's format, but its requests are my own, and none matches a request in CLINC150.

## Licence

The code is under the [MIT licence](LICENSE). CLINC150 and BERT keep their own licences, listed above.
