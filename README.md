# Adaptive Neural Inference

This project asks whether a neural network can spend less computation on easy inputs and more on hard ones, and still be reliable. I'm building it in PyTorch around intent classification: working out what a person wants from a short request to a virtual assistant, such as "move 50 dollars into savings", and declining requests the assistant doesn't support.

A network of this kind processes a request through a stack of layers, each refining the last one's result. I plan to give it an early exit after each layer: a small classifier that can answer there, so that an easy request stops early and a hard one carries on through more layers.

Right now the repository holds the data step and the automatic checks. The model, its training, the evaluation and the timings on Apple Silicon follow in later changes, and this page will describe each one, with its results, as it lands. The reasons behind each choice are in [docs/decisions.md](docs/decisions.md).

## The data

I use CLINC150 (Larson and others, 2019), a public set of requests to a virtual assistant. Each of its 22,500 in-scope requests is labelled with one of 150 intents, the job the person wants done, across 10 areas such as banking, travel and small talk. Another 1,200 requests are out of scope: they match none of the intents, and a good assistant should decline them.

`make data` downloads the full version of the dataset from a fixed commit of its repository. It checks the file's SHA-256 fingerprint, a value computed from the file's exact bytes, so that any change to the file shows. It also checks the sizes the authors published, and counts the requests that repeat across splits.

| Split | In scope | Out of scope | What I use it for |
| --- | ---: | ---: | --- |
| Training | 15,000 | 100, never used | Training the models |
| Validation | 3,000 | 100, not used to choose anything | Choosing settings after training, such as when a request may take an early exit and when to decline it |
| Test | 4,500 | 1,000 | The reported results, and nothing else |

No model sees an out-of-scope request while training, so the test shows how each one treats requests that fit none of the intents it was trained on. Ignoring case and punctuation, 26 in-scope test requests (0.6%) repeat the wording of a training request, and 2 of those carry a different intent there. No out-of-scope test request repeats a training request.

## Running it

You need `make` and Python 3.12, 3.13 or 3.14, the versions the project supports. The automatic checks on GitHub use Python 3.13.

```
make install PYTHON=python3.13   # creates .venv and installs the pinned packages
make data                        # downloads CLINC150 and checks it
make test                        # runs the tests, which need no downloads
```

## Sources and credits

| Data | What I use it for | Licence |
| --- | --- | --- |
| [CLINC150](https://github.com/clinc/oos-eval), the full version at commit `828f809` | Training and evaluating every model | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), credited to Larson and others (2019) and Clinc. `make data` downloads it, and Git ignores it. |

Larson, S., Mahendran, A., Peper, J. J., Clarke, C., Lee, A., Hill, P., Kummerfeld, J. K., Leach, K., Laurenzano, M. A., Tang, L. and Mars, J. (2019), "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction", EMNLP-IJCNLP 2019, [aclanthology.org/D19-1131](https://aclanthology.org/D19-1131/).

The test file `data/fixtures/clinc_sample.json` follows CLINC150's format, but its requests are my own, and none matches a request in CLINC150.

## Licence

The code is under the [MIT licence](LICENSE). CLINC150 keeps its own licence, listed above.
