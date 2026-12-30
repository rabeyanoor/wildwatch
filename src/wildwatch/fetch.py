"""Resumable, chunked download that several mirrors share.

One connection to any LILA mirror is slow on a home line, so the archive is
fetched as 1 MB ranges over a few connections, small enough that a dropped
connection loses little. Ranges are requested in order, so
the finished prefix of the archive can be decoded before the rest arrives.
"""
from __future__ import annotations

import base64
import hashlib
import os
import ssl
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import certifi

PATH = "caltechcameratraps/eccv_18_all_images_sm.tar.gz"
MIRRORS = [
    "https://storage.googleapis.com/public-datasets-lila/",
    "https://lilawildlife.blob.core.windows.net/lila-wildlife/",
]
CHUNK = 1 << 20
CTX = ssl.create_default_context(cafile=certifi.where())


def head(url: str) -> tuple[int, str | None]:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=30, context=CTX) as r:
        md5 = None
        for v in r.headers.get_all("x-goog-hash") or []:
            for part in v.split(","):
                if part.strip().startswith("md5="):
                    md5 = base64.b64decode(part.strip()[4:]).hex()
        return int(r.headers["Content-Length"]), md5


def fetch_range(url: str, lo: int, hi: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={lo}-{hi - 1}"})
    with urllib.request.urlopen(req, timeout=60, context=CTX) as r:
        if r.status != 206:
            raise OSError(f"range request ignored (status {r.status})")
        buf = r.read()
    if len(buf) != hi - lo:
        raise OSError(f"short read {len(buf)} != {hi - lo}")
    return buf


def prefix_bytes(state: bytes, size: int) -> int:
    """Length of the contiguous finished prefix."""
    n = state.find(b"0")
    return size if n < 0 else n * CHUNK


def download(dest: Path, workers: int = 4, path: str = PATH) -> None:
    size, md5 = head(MIRRORS[0] + path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    n = -(-size // CHUNK)
    state_f = dest.with_suffix(".state")
    state = bytearray(state_f.read_bytes()) if state_f.exists() else bytearray(b"0" * n)
    if len(state) != n:
        raise SystemExit(f"{state_f} does not match the archive")
    fd = os.open(dest, os.O_RDWR | os.O_CREAT)
    os.ftruncate(fd, size)
    lock = threading.Lock()

    def one(i: int) -> int:
        lo, hi = i * CHUNK, min(size, (i + 1) * CHUNK)
        for attempt in range(40):
            try:
                buf = fetch_range(MIRRORS[(i + attempt) % len(MIRRORS)] + path, lo, hi)
                break
            except Exception as e:  # noqa: BLE001 - any network fault is retried
                if attempt == 39:
                    raise
                print(f"chunk {i} retry {attempt + 1}: {e}", file=sys.stderr, flush=True)
                time.sleep(min(60, 2 ** min(attempt, 6)))
        os.pwrite(fd, buf, lo)
        with lock:
            state[i] = ord("1")
            tmp = state_f.with_suffix(".tmp")
            tmp.write_bytes(state)
            tmp.replace(state_f)
        return hi - lo

    todo = [i for i in range(n) if state[i] == ord("0")]
    t0, got = time.time(), 0
    with ThreadPoolExecutor(workers) as ex:
        for k, f in enumerate(as_completed([ex.submit(one, i) for i in todo]), 1):
            got += f.result()
            if k % 50 == 0 or k == len(todo):
                rate = got / (time.time() - t0)
                left = (len(todo) - k) * CHUNK / rate / 60
                print(f"{n - len(todo) + k}/{n} chunks  {rate / 1e6:.2f} MB/s  ~{left:.0f} min left", flush=True)
    os.close(fd)
    if md5:
        h = hashlib.md5()
        with open(dest, "rb") as f:
            while b := f.read(1 << 24):
                h.update(b)
        if h.hexdigest() != md5:
            raise SystemExit(f"md5 mismatch: {h.hexdigest()} != {md5}")
        print("md5 verified")


if __name__ == "__main__":
    download(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 4)
