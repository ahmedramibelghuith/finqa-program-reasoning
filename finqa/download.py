"""Download the official FinQA splits at a fixed revision and verify their checksums."""

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

REVISION = "0f16e2867befa6840783e58be38c9efb9229d742"
SOURCE = f"https://raw.githubusercontent.com/czyssrs/FinQA/{REVISION}/dataset"
SHA256 = {
    "train.json": "49f237eb9779b569473b26b08048867d04635a7cc39ad6a7a5664c55bb428db6",
    "dev.json": "a847fb7e0d61a3125a1e2909852df6b89f1ee64d2c5ff1bf689e332214deee51",
    "test.json": "831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc",
}


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(directory: Path, source: str = SOURCE, checksums: dict[str, str] = SHA256) -> list[str]:
    """Fetch missing splits. An existing file with different content is an error, never overwritten."""
    directory.mkdir(parents=True, exist_ok=True)
    fetched = []
    for name, expected in checksums.items():
        target = directory / name
        if target.exists():
            if _digest(target) != expected:
                raise ValueError(f"{target} differs from the official split. Move it away and download again")
            continue
        handle, temporary_name = tempfile.mkstemp(dir=directory, suffix=".part")
        temporary = Path(temporary_name)
        try:
            with os.fdopen(handle, "wb") as file, urllib.request.urlopen(f"{source}/{name}", timeout=60) as response:
                while block := response.read(1024 * 1024):
                    file.write(block)
            if _digest(temporary) != expected:
                raise ValueError(f"Checksum mismatch for {name}. Try the download again")
            temporary.chmod(0o644)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        fetched.append(name)
    return fetched
