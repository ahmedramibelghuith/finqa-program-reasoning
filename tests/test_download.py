import hashlib
import tempfile
import unittest
from pathlib import Path

from finqa.download import download


class DownloadTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.remote = Path(temporary.name) / "remote"
        self.data = Path(temporary.name) / "data"
        self.remote.mkdir()
        (self.remote / "test.json").write_bytes(b"[]")
        self.checksums = {"test.json": hashlib.sha256(b"[]").hexdigest()}

    def fetch(self):
        return download(self.data, self.remote.as_uri(), self.checksums)

    def test_downloads_once_and_reuses_a_verified_file(self):
        self.assertEqual(self.fetch(), ["test.json"])
        self.assertEqual((self.data / "test.json").read_bytes(), b"[]")
        self.assertEqual(self.fetch(), [])

    def test_bad_download_leaves_no_file_behind(self):
        (self.remote / "test.json").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            self.fetch()
        self.assertEqual(list(self.data.iterdir()), [])

    def test_existing_different_file_is_not_overwritten(self):
        self.data.mkdir()
        (self.data / "test.json").write_bytes(b"mine")
        with self.assertRaisesRegex(ValueError, "differs from the official split"):
            self.fetch()
        self.assertEqual((self.data / "test.json").read_bytes(), b"mine")
