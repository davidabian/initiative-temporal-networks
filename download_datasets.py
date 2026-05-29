#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "lxml",
#   "py7zr",
# ]
# ///
"""
Download and prepare empirical input files for the initiative experiments.

This script intentionally does not redistribute third-party datasets. It downloads
public source files and creates the normalized input_nets/ directory expected by
run_experiments.py.

The Stack Exchange inputs are downloaded from the public Internet Archive
stackexchange item used for the paper's 2024-04 data-dump analyses. Stack Overflow
announced in July 2024 that it would no longer upload new data dumps to archive.org,
so this script targets the public archive.org files rather than newer authenticated
Stack Exchange dump downloads.

Default output:
  data_raw/       downloaded source files and extracted XML files
  input_nets/     normalized temporal edge lists for run_experiments.py
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import lxml.etree as ET

try:
    import py7zr
except ImportError:  # pragma: no cover
    py7zr = None


@dataclass(frozen=True)
class SourceFile:
    name: str
    url: str
    output_name: str
    kind: str  # snap_gz, networkrepository_zip


SNAP_AND_NR_SOURCES = [
    SourceFile(
        name="CollegeMsg",
        url="https://snap.stanford.edu/data/CollegeMsg.txt.gz",
        output_name="CollegeMsg.txt",
        kind="snap_gz",
    ),
    SourceFile(
        name="email-Eu-core-temporal",
        url="https://snap.stanford.edu/data/email-Eu-core-temporal.txt.gz",
        output_name="email-Eu-core-temporal.txt",
        kind="snap_gz",
    ),
    SourceFile(
        name="email-dnc",
        url="https://nrvis.com/download/data/dynamic/email-dnc.zip",
        output_name="email-dnc.edges",
        kind="networkrepository_zip",
    ),
    SourceFile(
        name="ia-radoslaw-email",
        url="https://nrvis.com/download/data/dynamic/ia-radoslaw-email.zip",
        output_name="ia-radoslaw-email.edges",
        kind="networkrepository_zip",
    ),
]

STACKEXCHANGE_SITES = {
    "math": {
        "archive": "math.stackexchange.com.7z",
        "url": "https://archive.org/download/stackexchange/math.stackexchange.com.7z",
        "output": "pairwise_stackexchange_math.csv",
    },
    "stat": {
        "archive": "stats.stackexchange.com.7z",
        "url": "https://archive.org/download/stackexchange/stats.stackexchange.com.7z",
        "output": "pairwise_stackexchange_stat.csv",
    },
    "physics": {
        "archive": "physics.stackexchange.com.7z",
        "url": "https://archive.org/download/stackexchange/physics.stackexchange.com.7z",
        "output": "pairwise_stackexchange_physics.csv",
    },
    "mathoverflow": {
        "archive": "mathoverflow.net.7z",
        "url": "https://archive.org/download/stackexchange/mathoverflow.net.7z",
        "output": "pairwise_stackexchange_mathoverflow.csv",
    },
}


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, *, force: bool = False) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        print(f"[download] exists: {dest}")
        return

    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {url}")
    with urllib.request.urlopen(url) as r, tmp.open("wb") as f:
        shutil.copyfileobj(r, f)
    tmp.replace(dest)
    print(f"[download] wrote: {dest}")


def copy_gzip_text(src_gz: Path, dest: Path) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with gzip.open(src_gz, "rt", encoding="utf-8", errors="replace") as fin, dest.open(
        "w", encoding="utf-8", newline=""
    ) as fout:
        for line in fin:
            fout.write(line)
            if line.strip() and not line.startswith("#") and not line.startswith("%"):
                n += 1
    return n


def extract_edge_file_from_zip(zip_path: Path, dest: Path, preferred_suffix: str = ".edges") -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        members = [m for m in z.namelist() if not m.endswith("/")]
        candidates = [m for m in members if Path(m).suffix.lower() == preferred_suffix]
        if not candidates:
            candidates = [m for m in members if Path(m).suffix.lower() in {".txt", ".edges", ".mtx"}]
        if not candidates:
            raise RuntimeError(f"No edge-list-like file found in {zip_path}. Members: {members[:20]}")

        # Prefer a file whose stem contains the desired dataset stem.
        dataset_stem = dest.stem.lower().replace("_", "-")
        candidates.sort(key=lambda m: (dataset_stem not in Path(m).stem.lower().replace("_", "-"), len(m)))
        chosen = candidates[0]
        print(f"[extract] {zip_path.name}: using {chosen}")
        with z.open(chosen) as fin, dest.open("wb") as fout:
            shutil.copyfileobj(fin, fout)

    # Count non-comment non-empty lines.
    n = 0
    with dest.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#") and not s.startswith("%"):
                n += 1
    return n


def build_user_account_map(users_xml: Path) -> dict[str, str]:
    user_map: dict[str, str] = {}
    context = ET.iterparse(str(users_xml), events=("end",), tag="row")
    for _, elem in context:
        user_id = elem.get("Id")
        account_id = elem.get("AccountId")
        if user_id and account_id:
            user_map[user_id] = account_id
        elem.clear()
    return user_map


def build_question_owner_map(posts_xml: Path, user_map: dict[str, str]) -> dict[str, tuple[str, str]]:
    questions: dict[str, tuple[str, str]] = {}
    context = ET.iterparse(str(posts_xml), events=("end",), tag="row")
    for _, elem in context:
        if elem.get("PostTypeId") == "1":
            post_id = elem.get("Id")
            owner_user_id = elem.get("OwnerUserId")
            creation_date = elem.get("CreationDate")
            if post_id and owner_user_id and creation_date and owner_user_id in user_map:
                questions[post_id] = (user_map[owner_user_id], creation_date)
        elem.clear()
    return questions


def build_stackexchange_edges(posts_xml: Path, user_map: dict[str, str], questions: dict[str, tuple[str, str]], out_csv: Path) -> int:
    rows: list[tuple[str, str, str]] = []
    context = ET.iterparse(str(posts_xml), events=("end",), tag="row")
    for _, elem in context:
        if elem.get("PostTypeId") == "2":
            parent_id = elem.get("ParentId")
            answer_owner_id = elem.get("OwnerUserId")
            answer_date = elem.get("CreationDate")
            if parent_id in questions and answer_owner_id in user_map and answer_date:
                answerer_account = user_map[answer_owner_id]
                questioner_account, _question_date = questions[parent_id]
                if answerer_account != questioner_account:
                    rows.append((answerer_account, questioner_account, answer_date))
        elem.clear()

    # Deterministic order. run_experiments.py re-sorts by timestamp for all computations,
    # so this affects only diffability, not scores.
    rows.sort(key=lambda r: (r[2], r[0], r[1]))

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "target", "timestamp"])
        writer.writerows(rows)
    return len(rows)


def extract_7z_members(archive: Path, out_dir: Path, members: Iterable[str]) -> None:
    if py7zr is None:
        raise SystemExit("py7zr is required for Stack Exchange .7z extraction. Run: pip install py7zr")
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = set(members)
    with py7zr.SevenZipFile(archive, mode="r") as z:
        names = z.getnames()
        targets = []
        for want in wanted:
            matches = [n for n in names if Path(n).name == want]
            if not matches:
                raise RuntimeError(f"{want} not found in {archive}")
            targets.extend(matches)
        z.extract(path=out_dir, targets=targets)


def find_extracted_file(root: Path, filename: str) -> Path:
    matches = list(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} under {root}")
    return matches[0]


def prepare_benchmark_sources(raw_dir: Path, input_dir: Path, *, force: bool) -> list[dict[str, object]]:
    manifest = []
    for src in SNAP_AND_NR_SOURCES:
        raw_path = raw_dir / Path(src.url).name
        out_path = input_dir / src.output_name
        download(src.url, raw_path, force=force)
        if src.kind == "snap_gz":
            n = copy_gzip_text(raw_path, out_path)
        elif src.kind == "networkrepository_zip":
            n = extract_edge_file_from_zip(raw_path, out_path)
        else:
            raise ValueError(src.kind)
        manifest.append(
            dict(
                dataset=src.name,
                source_url=src.url,
                output_file=str(out_path),
                n_output_records=n,
                sha256=sha256_file(out_path),
            )
        )
        print(f"[prepare] {out_path} records={n}")
    return manifest


def prepare_stackexchange(raw_dir: Path, input_dir: Path, *, force: bool) -> list[dict[str, object]]:
    manifest = []
    for site_key, spec in STACKEXCHANGE_SITES.items():
        archive_path = raw_dir / spec["archive"]
        download(spec["url"], archive_path, force=force)
        site_extract_dir = raw_dir / f"extracted_{site_key}"
        if force and site_extract_dir.exists():
            shutil.rmtree(site_extract_dir)
        posts_xml = site_extract_dir / "Posts.xml"
        users_xml = site_extract_dir / "Users.xml"
        if not posts_xml.exists() or not users_xml.exists():
            extract_7z_members(archive_path, site_extract_dir, ["Posts.xml", "Users.xml"])
            posts_xml = find_extracted_file(site_extract_dir, "Posts.xml")
            users_xml = find_extracted_file(site_extract_dir, "Users.xml")

        print(f"[stackexchange] parsing users for {site_key}")
        user_map = build_user_account_map(users_xml)
        print(f"[stackexchange] parsing questions for {site_key}")
        questions = build_question_owner_map(posts_xml, user_map)
        out_csv = input_dir / spec["output"]
        print(f"[stackexchange] writing {out_csv}")
        n = build_stackexchange_edges(posts_xml, user_map, questions, out_csv)
        manifest.append(
            dict(
                dataset=f"stackexchange_{site_key}",
                source_url=spec["url"],
                output_file=str(out_csv),
                n_output_records=n,
                sha256=sha256_file(out_csv),
            )
        )
        print(f"[stackexchange] {out_csv} records={n}")
    return manifest


def write_manifest(rows: list[dict[str, object]], input_dir: Path) -> None:
    path = input_dir / "MANIFEST.csv"
    keys = ["dataset", "source_url", "output_file", "n_output_records", "sha256"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[manifest] wrote {path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download and prepare empirical datasets for run_experiments.py.")
    p.add_argument("--all", action="store_true", help="Prepare both benchmark and Stack Exchange datasets.")
    p.add_argument("--benchmark-only", action="store_true", help="Prepare only SNAP/Network Repository datasets.")
    p.add_argument("--stackexchange-only", action="store_true", help="Prepare only Stack Exchange datasets.")
    p.add_argument("--raw-dir", default="data_raw", help="Directory for downloaded source files.")
    p.add_argument("--input-dir", default="input_nets", help="Directory of normalized files for run_experiments.py.")
    p.add_argument("--force", action="store_true", help="Redownload/recreate files even when they already exist.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if sum(bool(x) for x in [args.all, args.benchmark_only, args.stackexchange_only]) > 1:
        raise SystemExit("Use only one of --all, --benchmark-only, --stackexchange-only.")
    if not (args.all or args.benchmark_only or args.stackexchange_only):
        args.all = True

    raw_dir = Path(args.raw_dir)
    input_dir = Path(args.input_dir)
    input_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    if args.all or args.benchmark_only:
        rows.extend(prepare_benchmark_sources(raw_dir, input_dir, force=args.force))
    if args.all or args.stackexchange_only:
        rows.extend(prepare_stackexchange(raw_dir, input_dir, force=args.force))
    write_manifest(rows, input_dir)


if __name__ == "__main__":
    main()
