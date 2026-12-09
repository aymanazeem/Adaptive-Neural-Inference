"""Every setting, path, seed, model revision and download in the project, in one place."""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Downloads stay on this computer and out of Git.
RAW_DIR = ROOT / "data" / "raw"
FIXTURES_DIR = ROOT / "data" / "fixtures"


@dataclass(frozen=True)
class Download:
    """A file fetched from a fixed address and accepted only if its SHA-256 fingerprint matches."""

    url: str
    path: Path
    sha256: str


# A download tries this many times in one run, waiting twice as long after each failure, up to
# the longest wait. What arrived is kept, so the next run resumes from there.
DOWNLOAD_ATTEMPTS = 6
DOWNLOAD_TIMEOUT = 60  # seconds without data before a try counts as failed
DOWNLOAD_LONGEST_WAIT = 30  # seconds

# CLINC150 (Larson and others, 2019), CC BY 3.0, pinned to the last commit of its repository.
CLINC_COMMIT = "828f8093932c8fe6ca7936c3d2e52903b1c523de"
CLINC_FULL = Download(
    url=f"https://raw.githubusercontent.com/clinc/oos-eval/{CLINC_COMMIT}/data/data_full.json",
    path=RAW_DIR / "clinc150" / "data_full.json",
    sha256="36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0",
)

# The label the dataset gives to requests outside its 150 supported intents.
OOS_INTENT = "oos"

# The sizes Larson and others published for the full version: 150 intents, with this many
# requests of each per split, and this many out-of-scope requests per split. The 100 out-of-scope
# training requests are not used, so that no model sees out-of-scope data in training.
CLINC_INTENTS = 150
CLINC_PER_INTENT = {"train": 100, "val": 20, "test": 30}
CLINC_OUT_OF_SCOPE = {"val": 100, "test": 1_000}

# The validation split is halved, 10 requests per intent each: settings are fitted on one half and
# the threshold for early exits is checked on the other. This seed fixes which half each request is in.
HALVES_SEED = 0

# BERT-base, uncased (Devlin and others, 2019), Apache 2.0, pinned to one revision of its Hugging
# Face repository. The weights file's fingerprint is the one Hugging Face publishes for it.
BERT_REPO = "google-bert/bert-base-uncased"
BERT_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
BERT_DIR = RAW_DIR / "models" / "bert-base-uncased"
BERT_FILES = {
    name: Download(url=f"https://huggingface.co/{BERT_REPO}/resolve/{BERT_REVISION}/{name}", path=BERT_DIR / name, sha256=sha256)
    for name, sha256 in (
        ("config.json", "7160e1553ad2ca51d8c1cb066be533db31826e12d173824c1bb0cb1a4f187d20"),
        ("tokenizer.json", "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98"),
        ("model.safetensors", "68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3"),
    )
}

# BERT-base's shape, its dropout rate and the spread of starting values for new weights, as its
# config.json publishes them; a test checks them against the downloaded file.
BERT_SHAPE = {
    "vocab_size": 30_522,
    "hidden": 768,
    "layers": 12,
    "heads": 12,
    "intermediate": 3_072,
    "max_positions": 512,
    "type_vocab": 2,
    "eps": 1e-12,
    "dropout": 0.1,
    "init_std": 0.02,
}

DOWNLOADS = (CLINC_FULL, *BERT_FILES.values())

# Longer requests are cut to this many word pieces. CLINC150's longest needs far fewer.
MAX_PIECES = 64

# Trained models and their outputs stay on this computer and out of Git.
CHECKPOINTS_DIR = ROOT / "checkpoints"

# Every model is trained once with each of these seeds, which fix the random starting weights of
# the exits, the dropout and the order of the training data.
SEEDS = (0, 1, 2, 3, 4)


@dataclass(frozen=True)
class Training:
    learning_rate: float
    warmup: float  # the share of steps over which the learning rate rises from zero, before falling back to zero
    batch_size: int
    epochs: int
    weight_decay: float
    max_grad_norm: float


# The settings Larson and others used with BERT-large on CLINC150 (hyperparameters.csv in their
# repository), used as they are rather than tuned, so that the validation split stays free for later
# choices. The weight decay and clipping follow BERT's own training code (optimization.py).
FINE_TUNE = Training(learning_rate=4e-5, warmup=0.1, batch_size=32, epochs=5, weight_decay=0.01, max_grad_norm=1.0)

# Exits added to a frozen, already fine-tuned model learn on fixed features. The learning rate and
# epochs are those FastBERT (Weijie Liu and others, 2020, section 4.3) used for its exits, which
# learned on a frozen model (section 3.2) by imitating the last exit; the rest copies FINE_TUNE.
# All of it is an assumption.
HEADS = Training(learning_rate=2e-4, warmup=0.1, batch_size=32, epochs=5, weight_decay=0.01, max_grad_norm=1.0)

ALL_LAYERS = tuple(range(1, 13))


@dataclass(frozen=True)
class Variant:
    """One way to build and train a model. `stage` is "fine-tune" (every weight trains, starting from
    BERT) or "heads" (exits are added to the frozen full model of the same seed, and only they train)."""

    name: str
    exits: tuple[int, ...]
    stage: str
    description: str


VARIANTS = {
    variant.name: variant
    for variant in (
        Variant("full", (12,), "fine-tune", "all 12 layers, with one exit after the last"),
        Variant("joint", ALL_LAYERS, "fine-tune", "an exit after every layer, all trained together"),
        Variant("two_stage", ALL_LAYERS, "heads", "the full model, frozen, with exits added after every layer"),
        *(Variant(f"first_{k}", (k,), "fine-tune", f"only the first {k} layers, with one exit after the last") for k in (2, 4, 6, 8, 10)),
    )
}

# Requests per batch when a model runs over many requests without learning: for the saved
# outputs, and for the fixed vectors the second stage's exits learn from.
INFERENCE_BATCH = 256

# Before the covariance of an exit's vectors is inverted for the Mahalanobis distance, this share
# of each dimension's own variance is added to it. BERT's vectors come out of layer normalisation,
# which makes their covariance exactly singular, so it can't be inverted without this ridge.
MAHALANOBIS_RIDGE = 1e-6

# The chance that each letter gets a typing slip in the harder copies of the test requests, and
# the seed that picks the slips, the same for every model.
TYPO_RATES = (0.05, 0.1, 0.2)
TYPO_SEED = 0

# The evaluation's summary, which the README and charts read, is committed, and so are the charts.
RESULTS_DIR = ROOT / "results"
CHARTS_DIR = ROOT / "docs" / "charts"

# The promise an exit threshold must keep: an early answer differs from the last exit's on at
# most EPSILON of in-scope requests, shown with confidence 1 - DELTA on the certifying half of
# the validation split (Learn then Test with fixed-sequence testing; Angelopoulos and others, 2021).
EPSILON = 0.01
DELTA = 0.05

# Candidate confidence thresholds, tried from the most cautious, 0.9999, to the most aggressive,
# about 0.5, in steps evenly spaced on a log scale of 1 minus the threshold.
THRESHOLDS = tuple(1 - 10 ** (-4 + k / 10) for k in range(38))

# Each exit accepts the requests that score at least as well as this share of the in-scope
# requests in the fitting half of the validation split, and declines the rest as out of scope.
KEEP = 0.95

# Calibration error uses 15 bins, as in Guo and others (2017).
ECE_BINS = 15

# The timing benchmark. It times a fixed sample of test requests, in the test split's mix of
# in-scope and out-of-scope requests: one at a time, after a warm-up, in rounds whose order
# rotates; then in batches. On the CPU it uses 8 threads, as many as the benchmark machine has
# performance cores, though macOS decides which cores run them.
BENCHMARK_REQUESTS = 1000
BENCHMARK_SAMPLE_SEED = 0
BENCHMARK_WARMUP = 50
BENCHMARK_ROUNDS = 3
BENCHMARK_THREADS = 8
BENCHMARK_BATCH = 64
BENCHMARK_DEVICES = ("cpu", "mps")

# Timing refuses to start on battery power or with less than this share of processor time idle,
# measured over this many seconds. Before each device's timings it waits up to this long for the
# machine to settle; if the machine is on battery or busy just after them, it times them again, up
# to this many attempts in all.
BENCHMARK_MIN_IDLE = 70.0
BENCHMARK_IDLE_SECONDS = 15
BENCHMARK_SETTLE_SECONDS = 600
BENCHMARK_ATTEMPTS = 3

# The systems timed, all declining by distance: the full model; two controls on the two-stage model
# that give the full model's answers, one running every exit without checking any, one checking
# every exit without stopping; each multi-exit model with the confidence and gated rules; and the
# shallow models.
BENCHMARK_SYSTEMS = (
    ("full", "last exit, declining by distance"),
    ("two_stage", "every exit run, none read, declining by distance"),
    ("two_stage", "every exit checked, none taken, declining by distance"),
    ("two_stage", "confidence exit, declining by distance"),
    ("two_stage", "gated exit, declining by distance"),
    ("joint", "confidence exit, declining by distance"),
    ("joint", "gated exit, declining by distance"),
    *((f"first_{layers}", "last exit, declining by distance") for layers in (2, 4, 6, 8, 10)),
)
