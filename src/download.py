"""Download pinned files once, resume broken downloads, and refuse any file whose fingerprint differs."""

import hashlib
import http.client
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path

from src import config
from src.config import Download

CHUNK = 1 << 20


class Interrupted(Exception):
    """The connection failed in a way worth retrying. What arrived so far is kept."""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(
    item: Download,
    *,
    attempts: int = config.DOWNLOAD_ATTEMPTS,
    timeout: float = config.DOWNLOAD_TIMEOUT,
    opener=urllib.request.urlopen,
    sleep=time.sleep,
    report=print,
) -> Path:
    """Return the path of a verified copy of `item`, downloading it first if needed.

    A partial download waits beside the target as `<name>.part`, and every later try resumes it, in
    this run or the next. The file only takes its real name once its SHA-256 fingerprint matches
    the pinned value, so a corrupt or replaced file is never used. Only network failures are
    retried; a problem on this computer, such as a full disk, stops the download at once."""
    if item.path.exists():
        if sha256_of(item.path) == item.sha256:
            return item.path
        raise ValueError(f"{item.path} does not match its pinned SHA-256. Delete it and run again.")
    item.path.parent.mkdir(parents=True, exist_ok=True)
    part = item.path.with_name(item.path.name + ".part")
    report(f"Downloading {item.path.name}" + (f", resuming after {part.stat().st_size:,} bytes" if part.exists() else ""))
    for attempt in range(1, attempts + 1):
        try:
            _download(item.url, part, timeout, opener)
            break
        except Interrupted as error:
            if attempt == attempts:
                raise Interrupted(f"{item.url} failed {attempts} times, last with: {error}. Run again to resume.") from error
            wait = min(2**attempt, config.DOWNLOAD_LONGEST_WAIT)
            report(f"  {item.path.name}: {error}; trying again in {wait} s ({attempt + 1} of {attempts})")
            sleep(wait)
    actual = sha256_of(part)
    if actual != item.sha256:
        part.unlink()
        raise ValueError(f"{item.url} has SHA-256 {actual}, not the pinned {item.sha256}, so it was discarded.")
    part.replace(item.path)
    return item.path


def _download(url: str, part: Path, timeout: float, opener) -> None:
    have = part.stat().st_size if part.exists() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    try:
        response = opener(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        if error.code == 416 and have:
            return  # the part file already holds every byte; its fingerprint decides
        if error.code >= 500 or error.code in (408, 429):
            raise Interrupted(f"HTTP {error.code}") from error
        raise
    except urllib.error.URLError as error:
        if isinstance(error.reason, ssl.SSLCertVerificationError):
            raise
        raise Interrupted(str(error.reason)) from error
    except (OSError, http.client.HTTPException) as error:  # only network calls are inside this try
        if isinstance(error, ssl.SSLCertVerificationError):
            raise
        raise Interrupted(str(error) or type(error).__name__) from error
    with response:
        if have and response.status != 206:
            have = 0  # the server ignored the range, so start the file again
        expected = response.headers.get("Content-Length")
        written = 0
        with part.open("ab" if have else "wb") as out:
            while True:
                try:
                    block = response.read(CHUNK)
                except (OSError, http.client.HTTPException) as error:  # the read alone; writing errors stop at once
                    raise Interrupted(str(error) or type(error).__name__) from error
                if not block:
                    break
                out.write(block)
                written += len(block)
    # A server that closes the connection early can end the stream cleanly, without an error.
    if expected is not None and written < int(expected):
        raise Interrupted(f"the connection closed after {have + written:,} of {have + int(expected):,} bytes")


def main() -> None:
    for item in config.DOWNLOADS:
        size = fetch(item).stat().st_size
        print(f"{item.path.relative_to(config.ROOT)}: {size:,} bytes, fingerprint matches")


if __name__ == "__main__":
    main()
