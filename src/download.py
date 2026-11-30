"""Download pinned files once, resume broken downloads, and refuse any file whose fingerprint differs."""

import hashlib
import http.client
import time
import urllib.error
import urllib.request
from pathlib import Path

from src import config
from src.config import Download

CHUNK = 1 << 20


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(item: Download, *, attempts: int = 20, timeout: float = 60.0, opener=urllib.request.urlopen, sleep=time.sleep) -> Path:
    """Return the path of a verified copy of `item`, downloading it first if needed.

    A partial download waits beside the target as `<name>.part` and is resumed on the next attempt,
    so a slow or broken connection loses nothing. The file only takes its real name once its
    SHA-256 matches the pinned value, so a corrupt or replaced file is never used.
    """
    if item.path.exists():
        if sha256_of(item.path) == item.sha256:
            return item.path
        raise ValueError(f"{item.path} does not match its pinned SHA-256. Delete it and run again.")
    item.path.parent.mkdir(parents=True, exist_ok=True)
    part = item.path.with_name(item.path.name + ".part")
    for attempt in range(1, attempts + 1):
        try:
            _download(item.url, part, timeout, opener)
            break
        except urllib.error.HTTPError as error:
            if error.code < 500 and error.code != 429:
                raise
            if attempt == attempts:
                raise
        except (urllib.error.URLError, OSError, http.client.HTTPException):
            if attempt == attempts:
                raise
        sleep(min(2**attempt, 30))
    actual = sha256_of(part)
    if actual != item.sha256:
        part.unlink()
        raise ValueError(f"{item.url} has SHA-256 {actual}, not the pinned {item.sha256}, so it was discarded.")
    part.replace(item.path)
    return item.path


def main() -> None:
    for item in config.DOWNLOADS:
        print(f"{item.path.relative_to(config.ROOT)}: ", end="", flush=True)
        size = fetch(item).stat().st_size
        print(f"{size:,} bytes, fingerprint matches")


def _download(url: str, part: Path, timeout: float, opener) -> None:
    have = part.stat().st_size if part.exists() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    try:
        response = opener(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        if error.code == 416 and have:
            return  # the part file already holds every byte; its checksum decides
        raise
    with response:
        if have and response.status != 206:
            have = 0  # the server ignored the range, so start the file again
        with part.open("ab" if have else "wb") as out:
            for block in iter(lambda: response.read(CHUNK), b""):
                out.write(block)


if __name__ == "__main__":
    main()
