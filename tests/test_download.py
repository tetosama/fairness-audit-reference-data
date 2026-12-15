import gzip
import hashlib
import io
import tarfile
from pathlib import Path

import pytest

from witness_audit import download


def test_official_input_is_preserved(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(download, "FULL_SHA", hashlib.sha256(b"original").hexdigest())
    monkeypatch.setattr(download, "fetch", lambda url, dest: dest.write_bytes(b"original"))
    download.hmda()
    monkeypatch.setattr(download, "fetch", lambda *_: pytest.fail("unexpected download"))
    download.hmda()
    assert download.HMDA.read_bytes() == b"original"
    download.HMDA.write_bytes(b"user data")
    with pytest.raises(ValueError, match="Move it aside"):
        download.hmda()
    assert download.HMDA.read_bytes() == b"user data"


@pytest.mark.parametrize("failure", ["404", "html"])
def test_hmda_fallback(tmp_path, monkeypatch, failure):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(download, "SUBSET_SHA", hashlib.sha256(b"snapshot").hexdigest())

    def fetch(url, dest):
        if url == download.OFFICIAL:
            if failure == "404":
                raise OSError("404")
            dest.write_bytes(b"<html>error</html>")
        else:
            dest.write_bytes(gzip.compress(b"snapshot"))

    monkeypatch.setattr(download, "fetch", fetch)
    download.hmda()
    assert download.HMDA.read_bytes() == b"snapshot"


def test_corrupt_snapshot_is_rejected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(download, "fetch", lambda url, dest: dest.write_bytes(gzip.compress(b"bad")))
    with pytest.raises(ValueError, match="checksum"):
        download.hmda()
    assert not download.HMDA.exists()


def test_results_check_all_files_before_writing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = Path("backups")
    folder.mkdir()
    archive = folder / "saved-results.tar.gz"
    paths = [Path("results") / run / "results.csv" for run in download.RUNS]
    with tarfile.open(archive, "w:gz") as out:
        for path in paths:
            info = tarfile.TarInfo(path.as_posix())
            info.size = 3
            out.addfile(info, io.BytesIO(b"csv"))
    with pytest.raises(ValueError, match="checksum"):
        download.results()
    monkeypatch.setattr(download, "RESULTS_SHA", download.sha256(archive))
    paths[-1].parent.mkdir(parents=True)
    paths[-1].write_bytes(b"local")
    with pytest.raises(ValueError, match="Local results differ"):
        download.results()
    assert not paths[0].exists() and paths[-1].read_bytes() == b"local"
    paths[-1].write_bytes(b"csv")
    download.results()
    assert all(p.read_bytes() == b"csv" for p in paths)
