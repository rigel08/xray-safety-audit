"""Download the two MedMNIST v2 files and check them against the published MD5 sums.

    python -m src.download

Files come from Zenodo record 10519652 (no account needed):
    pneumoniamnist_128.npz    about   76 MB
    chestmnist_128.npz        about 1.4 GB
Re-running is safe: files that already match their checksum are skipped, and a partly
downloaded file is resumed.
"""
import hashlib
import ssl
import sys
import time
import urllib.error
import urllib.request

import certifi
from medmnist import INFO

from src.config import DATA_DIR, IMAGE_SIZE

DATASETS = ("pneumoniamnist", "chestmnist")


def npz_path(name: str):
    return DATA_DIR / name / f"{name}_{IMAGE_SIZE}.npz"


def md5_of(path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, destination, attempts: int = 20):
    """Stream a file to disk, resuming from where it stopped if the connection drops."""
    # python.org builds of Python on macOS don't use the system certificates; certifi fixes that.
    context = ssl.create_default_context(cafile=certifi.where())
    partial = destination.parent / (destination.name + ".part")
    for attempt in range(1, attempts + 1):
        done = partial.stat().st_size if partial.exists() else 0
        request = urllib.request.Request(url, headers={"User-Agent": "dataset-downloader"})
        if done:
            request.add_header("Range", f"bytes={done}-")
        try:
            with urllib.request.urlopen(request, context=context, timeout=60) as response:
                if done and response.status != 206:  # server ignored the resume request
                    done = 0
                total = done + int(response.headers.get("Content-Length", 0))
                last_print = 0.0
                with open(partial, "ab" if done else "wb") as out:
                    for block in iter(lambda: response.read(1 << 20), b""):
                        out.write(block)
                        done += len(block)
                        if time.time() - last_print > 15:
                            print(f"  {done / 1e6:7.0f} / {total / 1e6:.0f} MB", flush=True)
                            last_print = time.time()
            if total and done < total:
                raise ConnectionError(f"stopped early at {done} of {total} bytes")
            partial.rename(destination)
            return
        except (urllib.error.URLError, ConnectionError, TimeoutError, ssl.SSLError) as error:
            print(f"  attempt {attempt} failed ({error}); retrying", flush=True)
            time.sleep(min(30, 3 * attempt))
    raise RuntimeError(f"could not download {url}")


def main():
    for name in DATASETS:
        info = INFO[name]
        url, expected = info[f"url_{IMAGE_SIZE}"], info[f"MD5_{IMAGE_SIZE}"]
        destination = npz_path(name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and md5_of(destination) == expected:
            print(f"{destination.name}: already present, checksum OK")
            continue
        print(f"{destination.name}: downloading from {url}", flush=True)
        fetch(url, destination)
        actual = md5_of(destination)
        if actual != expected:
            sys.exit(f"{destination.name}: checksum mismatch ({actual} != {expected}); delete it and retry")
        print(f"{destination.name}: done, {destination.stat().st_size / 1e6:.1f} MB, checksum OK")


if __name__ == "__main__":
    main()
