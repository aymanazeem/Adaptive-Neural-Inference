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


# CLINC150 (Larson and others, 2019), CC BY 3.0, pinned to the last commit of its repository.
CLINC_COMMIT = "828f8093932c8fe6ca7936c3d2e52903b1c523de"
CLINC_FULL = Download(
    url=f"https://raw.githubusercontent.com/clinc/oos-eval/{CLINC_COMMIT}/data/data_full.json",
    path=RAW_DIR / "clinc150" / "data_full.json",
    sha256="36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0",
)

DOWNLOADS = (CLINC_FULL,)

# The label the dataset gives to requests outside its 150 supported intents.
OOS_INTENT = "oos"

# The sizes Larson and others published for the full version: 100 training, 20 validation and
# 30 test requests per intent, and 100 validation and 1,000 test out-of-scope requests. Its 100
# out-of-scope training requests are not used, so that no model sees out-of-scope data in training.
CLINC_COUNTS = {"intents": 150, "train": 15_000, "val": 3_000, "test": 4_500, "oos_val": 100, "oos_test": 1_000}

# The validation split is halved, 10 requests per intent each, so that settings are fitted on one
# half and the threshold for stopping early is certified on the other. This seed fixes the halves.
HALVES_SEED = 0
