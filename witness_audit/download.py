"""Fetch the exact HMDA input or saved experiment outputs used in the report."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import shutil
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen

OFFICIAL = "https://ffiec.cfpb.gov/v2/data-browser-api/view/csv?states=MD&years=2023&actions_taken=1,3"
RELEASE = "https://github.com/tetosama/fairness-audit-reference-data/releases/download/report-v1"
HMDA = Path("data/hmda_md_2023/hmda_md_2023.csv")
FULL_SHA = "8aee30159ec3d5b793fd0de77780d3de6b0be9b00bfbfbf8adbbb852c5b7a667"
SUBSET_SHA = "81c9acc0d766ff0f694d9d9151367a886e9efdbbc03112fcfe8693ec9cdae069"
RESULTS_SHA = "a7fb77b9f4d2aff8c432deb028d66660c338a2f37348bc6096e4c55d7e7c8f0e"
RUNS = ("hmda_md_2023", "adult", "hmda_md_2023_scale3", "hmda_md_2023_scale5", "adult_scale3")


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url: str, path: Path) -> None:
    with urlopen(url, timeout=60) as response, path.open("wb") as out:
        shutil.copyfileobj(response, out)


def asset(name: str, tmp: Path) -> Path:
    local = Path("backups") / name
    if local.is_file():
        return local
    path = tmp / name
    fetch(f"{RELEASE}/{name}", path)
    return path


def hmda() -> None:
    if HMDA.exists():
        if sha256(HMDA) in (FULL_SHA, SUBSET_SHA):
            print(f"Verified existing {HMDA}")
            return
        raise ValueError(f"Unrecognised file at {HMDA}. Move it aside before retrying.")
    HMDA.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=HMDA.parent) as folder:
        tmp = Path(folder)
        csv = tmp / "input.csv"
        try:
            fetch(OFFICIAL, csv)
            if sha256(csv) != FULL_SHA:
                raise ValueError("response differs from the original CSV")
        except (OSError, ValueError) as exc:
            print(f"HMDA request failed ({exc}). Using the 17-column snapshot.")
            snapshot = asset("hmda_md_2023.csv.gz", tmp)
            with gzip.open(snapshot, "rb") as src, csv.open("wb") as out:
                shutil.copyfileobj(src, out)
            if sha256(csv) != SUBSET_SHA:
                raise ValueError("HMDA snapshot checksum mismatch")
        csv.replace(HMDA)
    print(f"Verified {HMDA} (141,543 records)")


def results() -> None:
    # Check every destination before installing anything, including on a partial rerun.
    root = Path("results")
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as folder:
        tmp = Path(folder)
        archive = asset("saved-results.tar.gz", tmp)
        if sha256(archive) != RESULTS_SHA:
            raise ValueError("Saved results checksum mismatch")
        paths = [root / run / "results.csv" for run in RUNS]
        with tarfile.open(archive, "r:gz") as tar:
            for path in paths:
                member = tar.getmember(path.as_posix())
                if not member.isfile():
                    raise ValueError(f"Expected a regular file at {path}")
                staged = tmp / path.parent.name
                with tar.extractfile(member) as src, staged.open("wb") as out:
                    shutil.copyfileobj(src, out)
                if path.exists() and sha256(path) != sha256(staged):
                    raise ValueError(f"Local results differ at {path}. Use a clean checkout.")
        for path in paths:
            if not path.exists():
                path.parent.mkdir(exist_ok=True)
                (tmp / path.parent.name).replace(path)
    print("Verified all five results.csv files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["hmda", "results"])
    args = parser.parse_args()
    try:
        (hmda if args.dataset == "hmda" else results)()
    except (OSError, ValueError, EOFError, tarfile.TarError) as error:
        parser.exit(1, f"{error}\n")
