import hashlib
import http.client
import io
import socket
import ssl
import urllib.error

import pytest

from src.config import Download
from src.download import Interrupted, fetch

PAYLOAD = bytes(range(256)) * 40
QUIET = {"sleep": lambda seconds: None, "report": lambda line: None}


class Server:
    """Stands in for a web server: serves PAYLOAD, optionally honouring Range, and can fail each
    connection in turn, by resetting it, by closing it early without an error, or with an error."""

    def __init__(self, payload=PAYLOAD, drops=(), honour_range=True, errors=()):
        self.payload = payload
        self.drops = list(drops)  # per connection: None, ("reset", bytes) or ("close", bytes)
        self.honour_range = honour_range
        self.errors = list(errors)  # raised by successive connections before any data
        self.ranges = []

    def __call__(self, request, timeout):
        self.ranges.append(request.get_header("Range"))
        if self.errors:
            raise self.errors.pop(0)
        start = 0
        if self.honour_range and request.get_header("Range"):
            start = int(request.get_header("Range").removeprefix("bytes=").rstrip("-"))
        drop = self.drops.pop(0) if self.drops else None
        return Response(self.payload[start:], 206 if start else 200, drop)


class Response:
    def __init__(self, body, status, drop):
        self.body = io.BytesIO(body)
        self.status = status
        self.headers = {"Content-Length": str(len(body))}
        self.drop = drop
        self.sent = 0

    def read(self, size):
        if self.drop is not None:
            how, after = self.drop
            if self.sent >= after:
                if how == "reset":
                    raise ConnectionResetError("connection reset")
                if how == "timeout":
                    raise TimeoutError("timed out")
                return b""  # the server closed the connection cleanly, before the end
            size = min(size, after - self.sent)
        block = self.body.read(size)
        self.sent += len(block)
        return block

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def http_error(code):
    return urllib.error.HTTPError("https://example.org/file.bin", code, "error", {}, None)


def item(tmp_path, payload=PAYLOAD):
    return Download(url="https://example.org/file.bin", path=tmp_path / "file.bin", sha256=hashlib.sha256(payload).hexdigest())


def test_a_verified_download_takes_its_real_name(tmp_path):
    path = fetch(item(tmp_path), opener=Server(), **QUIET)
    assert path.read_bytes() == PAYLOAD
    assert not (tmp_path / "file.bin.part").exists()


def test_a_file_already_verified_needs_no_network(tmp_path):
    (tmp_path / "file.bin").write_bytes(PAYLOAD)
    server = Server()
    fetch(item(tmp_path), opener=server, **QUIET)
    assert server.ranges == []


def test_a_download_with_the_wrong_fingerprint_is_discarded(tmp_path):
    wrong = Download(url="https://example.org/file.bin", path=tmp_path / "file.bin", sha256="0" * 64)
    with pytest.raises(ValueError, match="discarded"):
        fetch(wrong, opener=Server(), **QUIET)
    assert list(tmp_path.iterdir()) == []


def test_an_existing_file_that_does_not_match_is_refused_and_kept(tmp_path):
    (tmp_path / "file.bin").write_bytes(b"something else")
    with pytest.raises(ValueError, match="does not match"):
        fetch(item(tmp_path), opener=Server(), **QUIET)
    assert (tmp_path / "file.bin").read_bytes() == b"something else"


def test_a_reset_connection_resumes_where_it_stopped_and_says_so(tmp_path):
    server = Server(drops=[("reset", 1000), ("reset", 3000)])
    lines = []
    path = fetch(item(tmp_path), opener=server, sleep=lambda s: None, report=lines.append)
    assert path.read_bytes() == PAYLOAD
    assert server.ranges == [None, "bytes=1000-", "bytes=4000-"]
    assert sum("trying again" in line for line in lines) == 2


def test_a_connection_closed_early_without_an_error_also_resumes(tmp_path):
    server = Server(drops=[("close", 2500)])
    path = fetch(item(tmp_path), opener=server, **QUIET)
    assert path.read_bytes() == PAYLOAD
    assert server.ranges == [None, "bytes=2500-"]


def test_a_read_that_times_out_resumes(tmp_path):
    server = Server(drops=[("timeout", 700)])
    assert fetch(item(tmp_path), opener=server, **QUIET).read_bytes() == PAYLOAD
    assert server.ranges == [None, "bytes=700-"]


@pytest.mark.parametrize(
    "error",
    [
        urllib.error.URLError(ConnectionRefusedError("connection refused")),
        urllib.error.URLError(socket.gaierror("name or service not known")),
        http.client.RemoteDisconnected("remote end closed connection"),
        TimeoutError("timed out"),
        OSError(50, "Network is down"),
    ],
)
def test_a_connection_that_fails_to_open_is_tried_again(tmp_path, error):
    server = Server(errors=[error])
    assert fetch(item(tmp_path), opener=server, **QUIET).read_bytes() == PAYLOAD
    assert len(server.ranges) == 2


def test_the_report_counts_every_byte_received_when_resuming(tmp_path):
    server = Server(drops=[("reset", 1000), ("close", 3000)])
    lines = []
    fetch(item(tmp_path), opener=server, sleep=lambda s: None, report=lines.append)
    assert any(f"closed after 4,000 of {len(PAYLOAD):,} bytes" in line for line in lines)


def test_a_server_that_ignores_the_range_restarts_the_file_cleanly(tmp_path):
    server = Server(drops=[("reset", 1000)], honour_range=False)
    path = fetch(item(tmp_path), opener=server, **QUIET)
    assert path.read_bytes() == PAYLOAD


@pytest.mark.parametrize("code", [500, 503, 429, 408])
def test_a_busy_or_failing_server_is_tried_again(tmp_path, code):
    server = Server(errors=[http_error(code)])
    assert fetch(item(tmp_path), opener=server, **QUIET).read_bytes() == PAYLOAD
    assert len(server.ranges) == 2


def test_a_part_file_that_is_already_complete_is_accepted(tmp_path):
    (tmp_path / "file.bin.part").write_bytes(PAYLOAD)
    server = Server(errors=[http_error(416)])
    assert fetch(item(tmp_path), opener=server, **QUIET).read_bytes() == PAYLOAD
    assert server.ranges == [f"bytes={len(PAYLOAD)}-"]


def test_a_missing_file_is_not_retried(tmp_path):
    server = Server(errors=[http_error(404)])
    with pytest.raises(urllib.error.HTTPError):
        fetch(item(tmp_path), opener=server, **QUIET)
    assert len(server.ranges) == 1


def test_a_certificate_failure_is_not_retried(tmp_path):
    server = Server(errors=[urllib.error.URLError(ssl.SSLCertVerificationError("certificate verify failed"))])
    with pytest.raises(urllib.error.URLError):
        fetch(item(tmp_path), opener=server, **QUIET)
    assert len(server.ranges) == 1


def test_a_problem_writing_the_file_is_not_retried(tmp_path):
    (tmp_path / "file.bin.part").mkdir()  # the part file cannot be written
    server = Server()
    with pytest.raises(OSError):
        fetch(item(tmp_path), opener=server, **QUIET)
    assert len(server.ranges) == 1


def test_after_the_last_attempt_the_partial_file_waits_for_the_next_run(tmp_path):
    server = Server(drops=[("reset", 500)] * 3)
    with pytest.raises(Interrupted, match="Run again to resume"):
        fetch(item(tmp_path), attempts=3, opener=server, **QUIET)
    assert (tmp_path / "file.bin.part").read_bytes() == PAYLOAD[:1500]
    assert not (tmp_path / "file.bin").exists()
    assert fetch(item(tmp_path), opener=Server(), **QUIET).read_bytes() == PAYLOAD
