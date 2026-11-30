import hashlib
import io
import urllib.error

import pytest

from src.config import Download
from src.download import fetch

PAYLOAD = bytes(range(256)) * 40


class Server:
    """Stands in for a web server: serves PAYLOAD, optionally honouring Range and dropping connections."""

    def __init__(self, payload=PAYLOAD, drop_after=(), honour_range=True, error=None):
        self.payload = payload
        self.drop_after = list(drop_after)  # bytes sent before each successive connection breaks
        self.honour_range = honour_range
        self.error = error
        self.ranges = []

    def __call__(self, request, timeout):
        self.ranges.append(request.get_header("Range"))
        if self.error is not None:
            raise self.error
        start = 0
        if self.honour_range and request.get_header("Range"):
            start = int(request.get_header("Range").removeprefix("bytes=").rstrip("-"))
        drop = self.drop_after.pop(0) if self.drop_after else None
        return Response(self.payload[start:], 206 if start else 200, drop)


class Response:
    def __init__(self, body, status, drop):
        self.body = io.BytesIO(body)
        self.status = status
        self.drop = drop
        self.sent = 0

    def read(self, size):
        if self.drop is not None and self.sent >= self.drop:
            raise ConnectionResetError("connection dropped")
        if self.drop is not None:
            size = min(size, self.drop - self.sent)
        block = self.body.read(size)
        self.sent += len(block)
        return block

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def item(tmp_path, payload=PAYLOAD):
    return Download(url="https://example.org/file.bin", path=tmp_path / "file.bin", sha256=hashlib.sha256(payload).hexdigest())


def test_a_verified_download_takes_its_real_name(tmp_path):
    path = fetch(item(tmp_path), opener=Server(), sleep=lambda s: None)
    assert path.read_bytes() == PAYLOAD
    assert not (tmp_path / "file.bin.part").exists()


def test_a_file_already_verified_needs_no_network(tmp_path):
    (tmp_path / "file.bin").write_bytes(PAYLOAD)
    server = Server()
    fetch(item(tmp_path), opener=server)
    assert server.ranges == []


def test_a_download_with_the_wrong_fingerprint_is_discarded(tmp_path):
    wrong = Download(url="https://example.org/file.bin", path=tmp_path / "file.bin", sha256="0" * 64)
    with pytest.raises(ValueError, match="discarded"):
        fetch(wrong, opener=Server(), sleep=lambda s: None)
    assert list(tmp_path.iterdir()) == []


def test_an_existing_file_that_does_not_match_is_refused_and_kept(tmp_path):
    (tmp_path / "file.bin").write_bytes(b"something else")
    with pytest.raises(ValueError, match="does not match"):
        fetch(item(tmp_path), opener=Server())
    assert (tmp_path / "file.bin").read_bytes() == b"something else"


def test_a_broken_download_resumes_where_it_stopped(tmp_path):
    server = Server(drop_after=[1000, 3000])
    pauses = []
    path = fetch(item(tmp_path), opener=server, sleep=pauses.append)
    assert path.read_bytes() == PAYLOAD
    assert server.ranges == [None, "bytes=1000-", "bytes=4000-"]
    assert len(pauses) == 2


def test_a_server_that_ignores_the_range_restarts_the_file_cleanly(tmp_path):
    server = Server(drop_after=[1000], honour_range=False)
    path = fetch(item(tmp_path), opener=server, sleep=lambda s: None)
    assert path.read_bytes() == PAYLOAD


def test_a_missing_file_is_not_retried(tmp_path):
    server = Server(error=urllib.error.HTTPError("https://example.org/file.bin", 404, "Not Found", {}, None))
    with pytest.raises(urllib.error.HTTPError):
        fetch(item(tmp_path), opener=server, sleep=lambda s: None)
    assert len(server.ranges) == 1


def test_after_the_last_attempt_the_partial_file_waits_for_the_next_run(tmp_path):
    server = Server(drop_after=[500, 500, 500])
    with pytest.raises(ConnectionResetError):
        fetch(item(tmp_path), attempts=3, opener=server, sleep=lambda s: None)
    assert (tmp_path / "file.bin.part").read_bytes() == PAYLOAD[:1500]
    assert not (tmp_path / "file.bin").exists()
    assert fetch(item(tmp_path), opener=Server(), sleep=lambda s: None).read_bytes() == PAYLOAD
