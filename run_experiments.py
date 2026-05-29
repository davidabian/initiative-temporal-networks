#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy",
#   "scipy",
#   "scikit-learn",
#   "matplotlib",
# ]
# ///
"""
Reproducibility code for the article:

Abián, D., Ilarri, S., Trillo-Lado, R., and Bernad, J.
Initiative in Directed Temporal Networks: An Order-Based Measure for
Early-Weighted Directionality.

This script runs the synthetic benchmark, pairwise empirical cross-site
analysis, and descriptive empirical summaries. It does not redistribute
third-party datasets; empirical inputs are expected in input_nets/ and can be
reconstructed locally with download_datasets.py.

Default behavior
----------------
With no experiment-selection flag, the script runs all three experiments:

1. synthetic benchmark;
2. pairwise empirical cross-site analysis;
3. descriptive empirical summaries.

Use exactly one of the following flags to run a single experiment only:

  --synthetic-only
  --pairwise-only
  --descriptive-only

Inputs
------
- One empirical input directory is used: input_nets by default.
- The directory can be reconstructed with download_datasets.py.
- Pairwise experiment: only input_nets/pairwise_*.csv.
- Descriptive experiment: all regular files in input_nets, including pairwise_*.csv.

Default outputs
---------------
out/
  synthetic/
    synthetic_aggregate.csv
    synthetic_replicates.csv          # only when --out-reps is supplied
    figures/
      fig_rho_auc_vs_mutau_sigma1_sigma3_1col.pdf
      fig_rho_auc_vs_mutau_sigma1_sigma3_1col.png

  pairwise/
    pairwise_file_summaries.csv
    pairwise_*_node_metrics.csv
    pairwise_spearman_iota_and_outfrac.csv
    pairwise_spearman_iota_fe_and_outfrac_fe.csv

  descriptive/
    descriptive_initiative_summary.csv
    iota_kde_plots/
      descriptive_<dataset>_iota_kde_by_n_threshold.pdf
      descriptive_<dataset>_iota_fe_kde_by_n_threshold.pdf
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import gaussian_kde, kendalltau, rankdata, spearmanr, truncnorm
from scipy.stats import t as student_t
from sklearn.metrics import roc_auc_score


LAMBDA_DISC09 = 0.9
LAMBDA_DISC07 = 0.7
N_THRESHOLDS = [2, 5, 20]
KDE_N_THRESHOLDS = [1, 2, 5, 10, 20]


# -----------------------------------------------------------------------------
# Core initiative computation
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class InitiativeMetrics:
    n: int
    n_out: int
    n_blocks: int
    has_ties: bool
    iota: float
    firstblock: float
    meanall: float
    disc09: float
    disc07: float


@dataclass(frozen=True)
class ReplicateResult:
    rep: int
    seed: int
    mu_tau: float
    sigma_tau: float
    coverage: float
    rho_iota: float
    rho_firstblock: float
    rho_meanall: float
    rho_base0: float
    rho_disc09: float
    rho_disc07: float
    auc_iota: float
    auc_firstblock: float
    auc_meanall: float
    auc_base0: float
    auc_disc09: float
    auc_disc07: float
    auc_n: float


def parse_timestamp_ns(ts: str) -> int:
    """Parse integer, floating-point seconds, or ISO-like timestamps into ns."""
    ts = str(ts).strip()
    if ts == "":
        raise ValueError("Empty timestamp.")

    if re.fullmatch(r"[+-]?\d+", ts):
        x = int(ts)
        ax = abs(x)

        if ax >= 10**17:      # nanoseconds
            return x
        if ax >= 10**14:      # microseconds
            return x * 1_000
        if ax >= 10**11:      # milliseconds
            return x * 1_000_000
        return x * 1_000_000_000  # seconds

    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+)", ts):
        return int(round(float(ts) * 1_000_000_000))

    if ts.endswith("Z"):
        ts = ts[:-1] + "+00:00"

    try:
        dt = datetime.fromisoformat(ts)
    except ValueError:
        dt = None
        for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
            try:
                dt = datetime.strptime(ts, fmt)
                break
            except ValueError:
                pass
        if dt is None:
            raise

    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc)
        epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    else:
        epoch = datetime(1970, 1, 1)

    delta = dt - epoch
    return (delta.days * 86400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000


def _normalize_colname(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.replace("\ufeff", "").strip().lower())


_SOURCE_COL_ALIASES = ("source", "src", "from", "sender", "caller", "author", "u", "origin", "origen", "accountidorigen", "accountidoriging", "accountidorigin")
_TARGET_COL_ALIASES = ("target", "dst", "destination", "to", "recipient", "receiver", "callee", "v", "destino", "accountiddestino", "accountiddestination")
_TIME_COL_ALIASES = ("timestamp", "time", "datetime", "date", "createdat", "created", "t")


def _resolve_csv_columns(fieldnames: Sequence[str]) -> Optional[Tuple[str, str, str]]:
    normalized: Dict[str, str] = {}
    for name in fieldnames:
        if name is None:
            continue
        key = _normalize_colname(name)
        if key and key not in normalized:
            normalized[key] = name

    def pick(candidates: Sequence[str]) -> Optional[str]:
        for cand in candidates:
            if cand in normalized:
                return normalized[cand]
        return None

    src = pick(_SOURCE_COL_ALIASES)
    dst = pick(_TARGET_COL_ALIASES)
    ts = pick(_TIME_COL_ALIASES)

    if src is None or dst is None or ts is None:
        return None
    return src, dst, ts


def _sorted_blocks(incidents: Sequence[Tuple[int, int]]) -> List[Tuple[int, int, int]]:
    """Return (timestamp, block_size, outgoing_count) blocks in increasing time."""
    if not incidents:
        return []

    xs = sorted(incidents, key=lambda x: x[0])
    blocks: List[Tuple[int, int, int]] = []
    idx = 0

    while idx < len(xs):
        t = xs[idx][0]
        m = 0
        q = 0

        while idx < len(xs) and xs[idx][0] == t:
            m += 1
            q += int(xs[idx][1])
            idx += 1

        blocks.append((t, m, q))

    return blocks


def _initiative_fraction_from_blocks(
    blocks: Sequence[Tuple[int, int, int]],
    *,
    h: int,
) -> Fraction:
    if h < 1:
        raise ValueError("h must be >= 1.")

    denom = (1 << h) - 1
    total = Fraction(0, 1)
    ell = 0

    for _, m, q in blocks:
        if ell >= h:
            break

        d = min(m, h - ell)
        weight_sum = ((1 << d) - 1) << (h - ell - d)
        total += Fraction(weight_sum * q, denom * m)
        ell += d

    return total


def compute_initiative_fraction(
    incidents: Sequence[Tuple[int, int]],
) -> Optional[Dict[str, Any]]:
    n = len(incidents)
    if n == 0:
        return None

    blocks = _sorted_blocks(incidents)
    if not blocks:
        return None

    return {
        "iota_frac": _initiative_fraction_from_blocks(blocks, h=n),
        "n": n,
        "has_ties": any(m > 1 for _, m, _ in blocks),
    }


def compute_prefix_iota(
    incidents: Sequence[Tuple[int, int]],
    *,
    h_max: int,
) -> Optional[Dict[str, Any]]:
    if h_max < 1:
        raise ValueError("h_max must be >= 1.")

    n = len(incidents)
    if n == 0:
        return None

    h = min(n, h_max)
    blocks = _sorted_blocks(incidents)
    if not blocks:
        return None

    ell = 0
    prefix_has_ties = False

    for _, m, _ in blocks:
        if ell >= h:
            break

        d = min(m, h - ell)
        if m > 1 and d > 0:
            prefix_has_ties = True

        ell += d

    frac = _initiative_fraction_from_blocks(blocks, h=h)

    return {
        "iota": float(frac),
        "iota_frac": frac,
        "h": h,
        "tie_free": not prefix_has_ties,
    }


@lru_cache(maxsize=None)
def achievable_tiefree_prefix_values_upto(k: int) -> frozenset[Fraction]:
    vals = set()

    for m in range(1, k + 1):
        denom = (1 << m) - 1
        for r in range(denom + 1):
            vals.add(Fraction(r, denom))

    return frozenset(vals)


def _distinct_fraction_count(values: Sequence[Fraction]) -> int:
    return len(set(values)) if values else 0


def compute_initiative_metrics(
    incidents: Sequence[Tuple[int, int]],
) -> Optional[InitiativeMetrics]:
    """Compute iota and simple baselines from a node's incident stream."""
    n = len(incidents)
    if n == 0:
        return None

    blocks = _sorted_blocks(incidents)
    if not blocks:
        return None

    n_out = 0
    ell = 0
    iota = 0.0
    disc_num_09 = disc_den_09 = 0.0
    disc_num_07 = disc_den_07 = 0.0
    pos0 = 0

    firstblock = blocks[0][2] / blocks[0][1]
    has_ties = any(m > 1 for _, m, _ in blocks)

    for _, m, q in blocks:
        p = q / m
        n_out += q

        inv2_ell = math.ldexp(1.0, -ell)
        inv2_m = math.ldexp(1.0, -m)
        inv2_new = math.ldexp(1.0, -(ell + m))

        denom = 1.0 - inv2_new
        a = (1.0 - inv2_ell) / denom
        b = inv2_ell * (1.0 - inv2_m) / denom
        iota = a * iota + b * p

        geom09 = (LAMBDA_DISC09 ** pos0) * (1.0 - LAMBDA_DISC09 ** m) / (1.0 - LAMBDA_DISC09)
        geom07 = (LAMBDA_DISC07 ** pos0) * (1.0 - LAMBDA_DISC07 ** m) / (1.0 - LAMBDA_DISC07)

        disc_num_09 += p * geom09
        disc_den_09 += geom09
        disc_num_07 += p * geom07
        disc_den_07 += geom07

        ell += m
        pos0 += m

    meanall = n_out / n

    return InitiativeMetrics(
        n=n,
        n_out=int(n_out),
        n_blocks=len(blocks),
        has_ties=bool(has_ties),
        iota=float(iota),
        firstblock=float(firstblock),
        meanall=float(meanall),
        disc09=float(disc_num_09 / disc_den_09) if disc_den_09 > 0 else float("nan"),
        disc07=float(disc_num_07 / disc_den_07) if disc_den_07 > 0 else float("nan"),
    )


# -----------------------------------------------------------------------------
# Generic statistics and I/O
# -----------------------------------------------------------------------------


def safe_auc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=np.float64)

    if y.size == 0 or np.unique(y).size < 2:
        return float("nan")

    if np.unique(s).size < 2:
        return 0.5

    return float(roc_auc_score(y, s))


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    if x.size < 2 or y.size < 2:
        return float("nan")

    return float(spearmanr(x, y).correlation)


def kendall_tau_b(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    if x.size < 2 or y.size < 2:
        return float("nan")

    if np.unique(x).size < 2 or np.unique(y).size < 2:
        return float("nan")

    return float(kendalltau(x, y, variant="b").statistic)


def _spearman_pair(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    if x.size < 3 or y.size < 3:
        return float("nan"), float("nan")

    res = spearmanr(x, y)
    return float(res.correlation), float(res.pvalue)


def _partial_spearman_rank_resid(
    x: np.ndarray,
    y: np.ndarray,
    controls: np.ndarray,
) -> Tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    C = np.asarray(controls, dtype=np.float64)

    if x.size < 3:
        return float("nan"), float("nan")

    if C.ndim == 1:
        C = C.reshape(-1, 1)

    rx = rankdata(x, method="average")
    ry = rankdata(y, method="average")
    RC = np.column_stack([rankdata(C[:, j], method="average") for j in range(C.shape[1])])
    X = np.column_stack([np.ones(x.size), RC])

    bx, *_ = np.linalg.lstsq(X, rx, rcond=None)
    by, *_ = np.linalg.lstsq(X, ry, rcond=None)

    ex = rx - X @ bx
    ey = ry - X @ by

    sx = float(np.std(ex))
    sy = float(np.std(ey))

    if sx < 1e-15 or sy < 1e-15:
        return 0.0, 1.0

    r = float(np.corrcoef(ex, ey)[0, 1])
    rank_x = int(np.linalg.matrix_rank(X))
    df = x.size - rank_x - 1

    if df <= 0 or not np.isfinite(r):
        return r, float("nan")

    r_clip = float(np.clip(r, -0.999999999, 0.999999999))
    tval = r_clip * math.sqrt(df / (1.0 - r_clip * r_clip))
    p = float(2.0 * student_t.sf(abs(tval), df))

    return r, p


def bootstrap_mean_ci_percentile(
    x: np.ndarray,
    *,
    B: int,
    rng: np.random.Generator,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]

    if x.size == 0:
        return float("nan"), float("nan"), float("nan")

    mu = float(x.mean())

    if B < 2 or x.size < 2:
        return mu, mu, mu

    idx = rng.integers(0, x.size, size=(B, x.size), dtype=np.int32)
    boot = x[idx].mean(axis=1)

    return (
        mu,
        float(np.quantile(boot, alpha / 2)),
        float(np.quantile(boot, 1 - alpha / 2)),
    )


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        with path.open("w", newline="") as f:
            f.write("")
        return

    keys = sorted({k for row in rows for k in row.keys()})

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def parse_float_list(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def ns_to_utc_date(ns: Optional[int]) -> str:
    if ns is None:
        return ""

    return datetime.fromtimestamp(ns / 1_000_000_000, tz=timezone.utc).strftime("%Y-%m-%d")


def normalize_loader_meta(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize loader-specific metadata so mixed CSV/text outputs have no blanks."""
    out = dict(meta)

    loader = str(out.get("loader", ""))

    # Loader-specific fields. Keep them present for every row.
    out.setdefault("csv_mode", "NA")
    out.setdefault("n_rows", "NA")
    out.setdefault("n_lines", "NA")
    out.setdefault("n_parsed", "NA")

    # Unified input-size diagnostics.
    if loader == "csv":
        out["input_record_count"] = out.get("n_rows", "NA")
        out["input_parse_count"] = out.get("n_used", "NA")
    elif loader == "text":
        out["input_record_count"] = out.get("n_lines", "NA")
        out["input_parse_count"] = out.get("n_parsed", "NA")
    else:
        out["input_record_count"] = "NA"
        out["input_parse_count"] = "NA"

    return out


def _summary_stats(x: Iterable[float]) -> Dict[str, float]:
    arr = np.asarray(list(x), dtype=np.float64)
    arr = arr[np.isfinite(arr)]

    if arr.size == 0:
        return {k: float("nan") for k in ("min", "q25", "mean", "std", "median", "q75", "max")}

    q25, med, q75 = np.quantile(arr, [0.25, 0.5, 0.75])

    return {
        "min": float(arr.min()),
        "q25": float(q25),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "median": float(med),
        "q75": float(q75),
        "max": float(arr.max()),
    }


# -----------------------------------------------------------------------------
# Shared empirical stream construction
# -----------------------------------------------------------------------------


def _add_directed_event(
    u: int,
    v: int,
    t_ns: int,
    incidents_full: Dict[int, List[Tuple[int, int]]],
    first_dyad: Dict[Tuple[int, int], Tuple[int, bool, bool]],
    nodes: set,
    seen: Optional[set],
) -> int:
    if seen is not None:
        key = (u, v, t_ns)
        if key in seen:
            return 0
        seen.add(key)

    nodes.add(u)
    nodes.add(v)

    incidents_full[u].append((t_ns, 1))
    incidents_full[v].append((t_ns, 0))

    a, b = (u, v) if u < v else (v, u)
    has_ab = (u == a and v == b)
    has_ba = (u == b and v == a)

    prev = first_dyad.get((a, b))

    if prev is None or t_ns < prev[0]:
        first_dyad[(a, b)] = (t_ns, has_ab, has_ba)
    elif t_ns == prev[0]:
        first_dyad[(a, b)] = (prev[0], prev[1] or has_ab, prev[2] or has_ba)

    return 1


def _first_dyad_to_fe_streams(
    first_dyad: Dict[Tuple[int, int], Tuple[int, bool, bool]],
) -> Dict[int, List[Tuple[int, int]]]:
    incidents_fe: Dict[int, List[Tuple[int, int]]] = defaultdict(list)

    for (a, b), (t_ns, has_ab, has_ba) in first_dyad.items():
        if has_ab:
            incidents_fe[a].append((t_ns, 1))
            incidents_fe[b].append((t_ns, 0))
        if has_ba:
            incidents_fe[b].append((t_ns, 1))
            incidents_fe[a].append((t_ns, 0))

    return incidents_fe


def load_csv_build_streams(
    csv_path: Path,
    *,
    dedup_presence_events: bool = True,
) -> Tuple[Dict[int, List[Tuple[int, int]]], Dict[int, List[Tuple[int, int]]], Dict[str, Any]]:
    """
    Load one CSV and build full and first-encounter incident streams.

    Header-based CSVs are resolved by source/target/timestamp aliases. If no
    compatible header is found, positional parsing is used:
      source = row[0], target = row[1], timestamp = row[-1].
    """
    incidents_full: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    first_dyad: Dict[Tuple[int, int], Tuple[int, bool, bool]] = {}
    seen: Optional[set] = set() if dedup_presence_events else None

    n_rows = 0
    n_used = 0
    nodes = set()
    t_min: Optional[int] = None
    t_max: Optional[int] = None

    with csv_path.open("r", newline="", encoding="utf-8", errors="replace") as f:
        first_line = f.readline()
        f.seek(0)
        first_row = next(csv.reader([first_line]), None)
        colspec = _resolve_csv_columns(first_row or [])
        csv_mode = "header" if colspec is not None else "positional"

        if colspec is not None:
            src_col, dst_col, ts_col = colspec
            reader = csv.DictReader(f)

            for row in reader:
                n_rows += 1

                try:
                    u = int(row[src_col])
                    v = int(row[dst_col])
                    if u == v:
                        continue
                    t_ns = parse_timestamp_ns(row[ts_col])
                except Exception:
                    continue

                used = _add_directed_event(
                    u, v, t_ns, incidents_full, first_dyad, nodes, seen,
                )

                if used:
                    n_used += 1
                    t_min = t_ns if t_min is None else min(t_min, t_ns)
                    t_max = t_ns if t_max is None else max(t_max, t_ns)

        else:
            reader = csv.reader(f)

            for row in reader:
                n_rows += 1

                if len(row) < 3:
                    continue

                try:
                    u = int(row[0])
                    v = int(row[1])
                    if u == v:
                        continue
                    t_ns = parse_timestamp_ns(row[-1])
                except Exception:
                    continue

                used = _add_directed_event(
                    u, v, t_ns, incidents_full, first_dyad, nodes, seen,
                )

                if used:
                    n_used += 1
                    t_min = t_ns if t_min is None else min(t_min, t_ns)
                    t_max = t_ns if t_max is None else max(t_max, t_ns)

    incidents_fe = _first_dyad_to_fe_streams(first_dyad)

    meta = {
        "file": csv_path.name,
        "loader": "csv",
        "csv_mode": csv_mode,
        "n_rows": n_rows,
        "n_used": n_used,
        "n_nodes": len(nodes),
        "t_min_ns": int(t_min) if t_min is not None else None,
        "t_max_ns": int(t_max) if t_max is not None else None,
        "t_min_utc": ns_to_utc_date(t_min),
        "t_max_utc": ns_to_utc_date(t_max),
    }

    return incidents_full, incidents_fe, meta


def parse_temporal_edge_text_line(line: str) -> Optional[Tuple[int, int, int]]:
    """
    Parse one plain-text temporal edge-list line.

    Supported line styles include:
      - u v t
      - u,v,t
      - u v w t
      - u,v,w,t

    The parser always uses:
      first token  -> source
      second token -> target
      last token   -> timestamp
    """
    s = line.strip()

    if not s or s.startswith("%") or s.startswith("#"):
        return None

    parts = [tok for tok in re.split(r"[\s,]+", s) if tok]

    if len(parts) < 3:
        return None

    u = int(parts[0])
    v = int(parts[1])
    t_ns = parse_timestamp_ns(parts[-1])

    return u, v, t_ns


def load_text_build_streams(
    path: Path,
    *,
    dedup_presence_events: bool = True,
) -> Tuple[Dict[int, List[Tuple[int, int]]], Dict[int, List[Tuple[int, int]]], Dict[str, Any]]:
    """Load a plain-text temporal edge list and build full and FE streams."""
    incidents_full: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    first_dyad: Dict[Tuple[int, int], Tuple[int, bool, bool]] = {}
    seen: Optional[set] = set() if dedup_presence_events else None

    nodes = set()
    n_lines = 0
    n_parsed = 0
    n_used = 0
    t_min: Optional[int] = None
    t_max: Optional[int] = None

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            n_lines += 1

            try:
                parsed = parse_temporal_edge_text_line(line)
            except Exception:
                continue

            if parsed is None:
                continue

            n_parsed += 1
            u, v, t_ns = parsed

            if u == v:
                continue

            used = _add_directed_event(
                u, v, t_ns, incidents_full, first_dyad, nodes, seen,
            )

            if used:
                n_used += 1
                t_min = t_ns if t_min is None else min(t_min, t_ns)
                t_max = t_ns if t_max is None else max(t_max, t_ns)

    incidents_fe = _first_dyad_to_fe_streams(first_dyad)

    meta = {
        "file": path.name,
        "loader": "text",
        "n_lines": n_lines,
        "n_parsed": n_parsed,
        "n_used": n_used,
        "n_nodes": len(nodes),
        "t_min_ns": int(t_min) if t_min is not None else None,
        "t_max_ns": int(t_max) if t_max is not None else None,
        "t_min_utc": ns_to_utc_date(t_min),
        "t_max_utc": ns_to_utc_date(t_max),
    }

    return incidents_full, incidents_fe, meta


def load_empirical_file_build_streams(
    path: Path,
    *,
    dedup_presence_events: bool = True,
) -> Tuple[Dict[int, List[Tuple[int, int]]], Dict[int, List[Tuple[int, int]]], Dict[str, Any]]:
    """
    Load a regular empirical input file.

    CSV files are parsed with header-aware CSV logic. Other regular files are
    parsed as plain-text temporal edge lists.
    """
    if path.suffix.lower() == ".csv":
        return load_csv_build_streams(path, dedup_presence_events=dedup_presence_events)

    return load_text_build_streams(path, dedup_presence_events=dedup_presence_events)


# -----------------------------------------------------------------------------
# Synthetic benchmark
# -----------------------------------------------------------------------------


def sample_tau_int(
    rng: np.random.Generator,
    *,
    N: int,
    T: int,
    mu_tau: float,
    sigma_tau: float,
) -> np.ndarray:
    if T < 2:
        raise ValueError("T must be at least 2.")

    lo, hi = 1.0, float(T - 1)
    mu = float(mu_tau)

    if sigma_tau <= 0.0:
        tau = int(np.clip(round(mu), 1, T - 1))
        return np.full(N, tau, dtype=np.int32)

    sigma = float(max(1e-9, sigma_tau))
    a = (lo - mu) / sigma
    b = (hi - mu) / sigma
    x = truncnorm.rvs(a, b, loc=mu, scale=sigma, size=N, random_state=rng)

    return np.clip(np.rint(x).astype(np.int32), 1, T - 1)


def g_at_time(t: int, tau_vec: np.ndarray) -> np.ndarray:
    return np.where(t < tau_vec, 1.0, -1.0).astype(np.float64)


def run_one_replicate(
    *,
    rep: int,
    base_seed: int,
    N: int,
    T: int,
    epsilon: float,
    mu_tau: float,
    sigma_tau: float,
) -> ReplicateResult:
    seed = int(
        base_seed
        + 1_000_003 * rep
        + 7_919 * int(round(10 * mu_tau))
        + 104_729 * int(round(10 * sigma_tau))
    )
    rng = np.random.default_rng(seed)

    theta = rng.uniform(-1.0, 1.0, size=N).astype(np.float64)
    theta_centered = theta - float(theta.mean())
    y = (theta > 0.0).astype(int)
    tau = sample_tau_int(rng, N=N, T=T, mu_tau=mu_tau, sigma_tau=sigma_tau)

    incidents: List[List[Tuple[int, int]]] = [[] for _ in range(N)]

    for t in range(T):
        perm = rng.permutation(N)
        i = perm[0::2].astype(np.int32)
        j = perm[1::2].astype(np.int32)

        gi = g_at_time(t, tau[i])
        gj = g_at_time(t, tau[j])

        p = 0.5 + (epsilon / 4.0) * (gi * theta_centered[i] - gj * theta_centered[j])

        if np.any(p < -1e-12) or np.any(p > 1.0 + 1e-12):
            raise RuntimeError("Orientation probability out of bounds.")

        i_to_j = rng.random(i.size) < p
        src = np.where(i_to_j, i, j).astype(np.int32)
        dst = np.where(i_to_j, j, i).astype(np.int32)

        for u, v in zip(src.tolist(), dst.tolist()):
            incidents[u].append((t, 1))
            incidents[v].append((t, 0))

    theta_obs: List[float] = []
    y_obs: List[int] = []
    n_obs: List[float] = []
    s_iota: List[float] = []
    s_firstblock: List[float] = []
    s_meanall: List[float] = []
    s_disc09: List[float] = []
    s_disc07: List[float] = []

    for node in range(N):
        met = compute_initiative_metrics(incidents[node])

        if met is None:
            continue

        theta_obs.append(float(theta[node]))
        y_obs.append(int(y[node]))
        n_obs.append(float(met.n))
        s_iota.append(float(met.iota))
        s_firstblock.append(float(met.firstblock))
        s_meanall.append(float(met.meanall))
        s_disc09.append(float(met.disc09))
        s_disc07.append(float(met.disc07))

    theta_a = np.asarray(theta_obs, dtype=np.float64)
    y_a = np.asarray(y_obs, dtype=int)
    base0_score = np.random.default_rng(seed + 424_242).random(y_a.size)

    iota_score = np.asarray(s_iota, dtype=np.float64)
    firstblock_score = np.asarray(s_firstblock, dtype=np.float64)
    meanall_score = np.asarray(s_meanall, dtype=np.float64)
    disc09_score = np.asarray(s_disc09, dtype=np.float64)
    disc07_score = np.asarray(s_disc07, dtype=np.float64)

    return ReplicateResult(
        rep=rep,
        seed=seed,
        mu_tau=float(mu_tau),
        sigma_tau=float(sigma_tau),
        coverage=float(np.mean([len(x) > 0 for x in incidents])),
        rho_iota=spearman_rho(theta_a, iota_score),
        rho_firstblock=spearman_rho(theta_a, firstblock_score),
        rho_meanall=spearman_rho(theta_a, meanall_score),
        rho_base0=spearman_rho(theta_a, base0_score),
        rho_disc09=spearman_rho(theta_a, disc09_score),
        rho_disc07=spearman_rho(theta_a, disc07_score),
        auc_iota=safe_auc(y_a, iota_score),
        auc_firstblock=safe_auc(y_a, firstblock_score),
        auc_meanall=safe_auc(y_a, meanall_score),
        auc_base0=safe_auc(y_a, base0_score),
        auc_disc09=safe_auc(y_a, disc09_score),
        auc_disc07=safe_auc(y_a, disc07_score),
        auc_n=safe_auc(y_a, np.asarray(n_obs, dtype=np.float64)),
    )


def summarize_setting(
    reps: Sequence[ReplicateResult],
    *,
    B: int,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    if not reps:
        return {}

    def arr(field: str) -> np.ndarray:
        return np.asarray([getattr(r, field) for r in reps], dtype=np.float64)

    out: Dict[str, Any] = {
        "mu_tau": float(reps[0].mu_tau),
        "sigma_tau": float(reps[0].sigma_tau),
        "R": len(reps),
    }

    fields = [
        "coverage",
        "rho_iota",
        "rho_firstblock",
        "rho_meanall",
        "rho_base0",
        "rho_disc09",
        "rho_disc07",
        "auc_iota",
        "auc_firstblock",
        "auc_meanall",
        "auc_base0",
        "auc_disc09",
        "auc_disc07",
        "auc_n",
    ]

    for field in fields:
        mu, lo, hi = bootstrap_mean_ci_percentile(arr(field), B=B, rng=rng)
        out[f"{field}_mean"] = mu
        out[f"{field}_ci_lo"] = lo
        out[f"{field}_ci_hi"] = hi

    deltas = {
        "d_auc_iota_meanall": arr("auc_iota") - arr("auc_meanall"),
        "d_auc_iota_firstblock": arr("auc_iota") - arr("auc_firstblock"),
        "d_auc_iota_disc09": arr("auc_iota") - arr("auc_disc09"),
        "d_auc_iota_disc07": arr("auc_iota") - arr("auc_disc07"),
    }

    for name, values in deltas.items():
        mu, lo, hi = bootstrap_mean_ci_percentile(values, B=B, rng=rng)
        out[f"{name}_mean"] = mu
        out[f"{name}_ci_lo"] = lo
        out[f"{name}_ci_hi"] = hi

    return out


def _set_mpl_rcparams() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "axes.labelsize": 8,
            "axes.linewidth": 0.8,
            "axes.titlesize": 8,
            "errorbar.capsize": 0.0,
            "lines.solid_capstyle": "butt",
            "lines.dash_capstyle": "butt",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8,
            "legend.borderpad": 0.35,
            "legend.edgecolor": "0.5",
            "legend.fontsize": 7,
            "legend.framealpha": 0.9,
            "legend.handletextpad": 0.4,
            "legend.labelspacing": 0.25,
            "lines.linewidth": 1.2,
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "xtick.direction": "in",
            "xtick.labelsize": 7,
            "xtick.major.size": 3.0,
            "xtick.major.width": 0.8,
            "ytick.direction": "in",
            "ytick.labelsize": 7,
            "ytick.major.size": 3.0,
            "ytick.major.width": 0.8,
        }
    )


def _save_fig(fig, out_pdf: Path, out_png: Path) -> None:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.009)
    fig.savefig(out_png, bbox_inches="tight", pad_inches=0.009)


def make_fig_rho_auc_vs_mu_tau_extremes_1col(
    agg_rows: Sequence[Dict[str, Any]],
    *,
    out_dir: Path,
    sigma_left: Optional[float] = None,
    sigma_right: Optional[float] = None,
) -> None:
    """Two columns (min/max sigma), two rows (rho/AUC)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter, FuncFormatter

    _set_mpl_rcparams()
    out_dir.mkdir(parents=True, exist_ok=True)

    groups: Dict[float, List[Dict[str, Any]]] = defaultdict(list)
    for r in agg_rows:
        sig = float(r.get("sigma_tau", float("nan")))
        if np.isfinite(sig):
            groups[sig].append(dict(r))
    if not groups:
        raise ValueError("No valid sigma_tau entries found.")

    sigmas_sorted = sorted(groups.keys())
    sig_L = float(sigmas_sorted[0] if sigma_left is None else sigma_left)
    sig_R = float(sigmas_sorted[-1] if sigma_right is None else sigma_right)
    if sig_L not in groups or sig_R not in groups:
        raise ValueError(f"Requested sigmas not found. Available: {sigmas_sorted}")

    map_L = {float(d["mu_tau"]): d for d in groups[sig_L]}
    map_R = {float(d["mu_tau"]): d for d in groups[sig_R]}
    common_mu = sorted(set(map_L) & set(map_R))
    if not common_mu:
        raise ValueError("No overlapping mu_tau values between sigma groups.")

    rows_L = [map_L[m] for m in common_mu]
    rows_R = [map_R[m] for m in common_mu]
    x = np.asarray(common_mu, dtype=np.float64)

    STYLE = {
        "Iota": dict(marker=".", ls="solid", color="#000000", ms=3.0, alpha=1.0),
        "Disc07": dict(marker=".", ls="dashed", color="#555555", ms=3.0, alpha=1.0),
        "Disc09": dict(marker=".", ls="dotted", color="#696969", ms=3.0, alpha=1.0),
        "MeanAll": dict(marker=".", ls="dashed", color="#9A9A9A", ms=3.0, alpha=1.0),
        "FirstBlock": dict(marker=".", ls="dotted", color="#BBBBBB", ms=3.0, alpha=1.0),
        "Base0": dict(color="#888888"),
    }
    EB_COMMON = dict(capsize=0.0, elinewidth=0.9, barsabove=True, zorder=3)

    def _col(rows: Sequence[Dict[str, Any]], name: str) -> np.ndarray:
        return np.asarray([float(d.get(name, float("nan"))) for d in rows], dtype=np.float64)

    def _eb(ax, x_, mu, lo, hi, *, label, marker, ls, color, ms, alpha=1.0):
        yerr = np.vstack([mu - lo, hi - mu])
        ax.errorbar(
            x_,
            mu,
            yerr=yerr,
            label=label,
            marker=marker,
            linestyle=ls,
            color=color,
            alpha=alpha,
            markersize=ms,
            markerfacecolor=color,
            markeredgecolor=color,
            markeredgewidth=0.0,
            **EB_COMMON,
        )

    def _label_right(ax, y, text, *, dy_frac=0.005, fontsize="xx-small", color="0.0"):
        ymin, ymax = ax.get_ylim()
        dy = dy_frac * (ymax - ymin)
        ax.text(
            0.955,
            y + dy,
            text,
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="bottom",
            fontsize=fontsize,
            color=color,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=0.05),
            zorder=5,
        )

    def _label_at_x_point(
        ax,
        x_grid: np.ndarray,
        y_series: np.ndarray,
        *,
        x_target: float,
        text: str,
        dx_pts: float = -2,
        dy_pts: float = 0,
        fontsize: str = "xx-small",
        color: str = "0.0",
    ):
        m = np.isfinite(x_grid) & np.isfinite(y_series)
        if m.sum() < 2:
            return
        xg = x_grid[m]
        yg = y_series[m]
        order = np.argsort(xg)
        xg = xg[order]
        yg = yg[order]
        xt = float(np.clip(x_target, float(xg[0]), float(xg[-1])))
        y0 = float(np.interp(xt, xg, yg))
        ax.annotate(
            text,
            xy=(xt, y0),
            xytext=(dx_pts, dy_pts),
            textcoords="offset points",
            ha="right" if dx_pts < 0 else "left",
            va="bottom" if dy_pts >= 0 else "top",
            fontsize=fontsize,
            color=color,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=0.05),
            zorder=6,
            annotation_clip=False,
        )

    def _extract(rows: Sequence[Dict[str, Any]]) -> Dict[str, np.ndarray]:
        return dict(
            rho_iota=_col(rows, "rho_iota_mean"),
            rho_iota_lo=_col(rows, "rho_iota_ci_lo"),
            rho_iota_hi=_col(rows, "rho_iota_ci_hi"),
            rho_d09=_col(rows, "rho_disc09_mean"),
            rho_d09_lo=_col(rows, "rho_disc09_ci_lo"),
            rho_d09_hi=_col(rows, "rho_disc09_ci_hi"),
            rho_d07=_col(rows, "rho_disc07_mean"),
            rho_d07_lo=_col(rows, "rho_disc07_ci_lo"),
            rho_d07_hi=_col(rows, "rho_disc07_ci_hi"),
            rho_meanall=_col(rows, "rho_meanall_mean"),
            rho_meanall_lo=_col(rows, "rho_meanall_ci_lo"),
            rho_meanall_hi=_col(rows, "rho_meanall_ci_hi"),
            rho_firstblock=_col(rows, "rho_firstblock_mean"),
            rho_firstblock_lo=_col(rows, "rho_firstblock_ci_lo"),
            rho_firstblock_hi=_col(rows, "rho_firstblock_ci_hi"),
            auc_iota=_col(rows, "auc_iota_mean"),
            auc_iota_lo=_col(rows, "auc_iota_ci_lo"),
            auc_iota_hi=_col(rows, "auc_iota_ci_hi"),
            auc_d09=_col(rows, "auc_disc09_mean"),
            auc_d09_lo=_col(rows, "auc_disc09_ci_lo"),
            auc_d09_hi=_col(rows, "auc_disc09_ci_hi"),
            auc_d07=_col(rows, "auc_disc07_mean"),
            auc_d07_lo=_col(rows, "auc_disc07_ci_lo"),
            auc_d07_hi=_col(rows, "auc_disc07_ci_hi"),
            auc_meanall=_col(rows, "auc_meanall_mean"),
            auc_meanall_lo=_col(rows, "auc_meanall_ci_lo"),
            auc_meanall_hi=_col(rows, "auc_meanall_ci_hi"),
            auc_firstblock=_col(rows, "auc_firstblock_mean"),
            auc_firstblock_lo=_col(rows, "auc_firstblock_ci_lo"),
            auc_firstblock_hi=_col(rows, "auc_firstblock_ci_hi"),
        )

    S_L = _extract(rows_L)
    S_R = _extract(rows_R)

    width_in, height_in = (3.55, 3.10)
    fig, ax = plt.subplots(2, 2, sharex="col", sharey="row", figsize=(width_in, height_in))
    ax_rho_L, ax_rho_R = ax[0, 0], ax[0, 1]
    ax_auc_L, ax_auc_R = ax[1, 0], ax[1, 1]

    for a, S in [(ax_rho_L, S_L), (ax_rho_R, S_R)]:
        _eb(a, x, S["rho_iota"], S["rho_iota_lo"], S["rho_iota_hi"], label="_nolegend_", **STYLE["Iota"])
        _eb(a, x, S["rho_d07"], S["rho_d07_lo"], S["rho_d07_hi"], label=r"$\mathrm{DiscMean}0.7$", **STYLE["Disc07"])
        _eb(a, x, S["rho_d09"], S["rho_d09_lo"], S["rho_d09_hi"], label=r"$\mathrm{DiscMean}0.9$", **STYLE["Disc09"])
        _eb(a, x, S["rho_meanall"], S["rho_meanall_lo"], S["rho_meanall_hi"], label=r"$\mathrm{MeanAll}$", **STYLE["MeanAll"])
        _eb(a, x, S["rho_firstblock"], S["rho_firstblock_lo"], S["rho_firstblock_hi"], label=r"$\mathrm{FirstBlock}$", **STYLE["FirstBlock"])
        a.set_axisbelow(True)
        a.grid(False)
        a.tick_params(top=True, right=True, labelbottom=False)

    ax_rho_L.set_ylabel(r"Spearman $\rho(\theta,\ \mathrm{score})$")
    ax_rho_R.tick_params(labelleft=False)

    def _signed_tick_2dp(v, _pos):
        minus = "\N{MINUS SIGN}"
        if abs(v) < 5e-7:
            return "0.00"
        return f"{minus}{abs(v):.2f}" if v < 0 else f"+{v:.2f}"

    ax_rho_L.yaxis.set_major_formatter(FuncFormatter(_signed_tick_2dp))

    rho_lo = np.nanmin(
        [
            S_L["rho_iota_lo"].min(),
            S_L["rho_d09_lo"].min(),
            S_L["rho_d07_lo"].min(),
            S_L["rho_meanall_lo"].min(),
            S_L["rho_firstblock_lo"].min(),
            S_R["rho_iota_lo"].min(),
            S_R["rho_d09_lo"].min(),
            S_R["rho_d07_lo"].min(),
            S_R["rho_meanall_lo"].min(),
            S_R["rho_firstblock_lo"].min(),
        ]
    )
    rho_hi = np.nanmax(
        [
            S_L["rho_iota_hi"].max(),
            S_L["rho_d09_hi"].max(),
            S_L["rho_d07_hi"].max(),
            S_L["rho_meanall_hi"].max(),
            S_L["rho_firstblock_hi"].max(),
            S_R["rho_iota_hi"].max(),
            S_R["rho_d09_hi"].max(),
            S_R["rho_d07_hi"].max(),
            S_R["rho_meanall_hi"].max(),
            S_R["rho_firstblock_hi"].max(),
        ]
    )

    rho_ymin = min(rho_lo, -0.01)
    rho_pad = 0.06 * (rho_hi - rho_ymin) if np.isfinite(rho_hi - rho_ymin) else 0.0
    rho_y0, rho_y1 = rho_ymin - rho_pad, rho_hi + rho_pad
    for a in (ax_rho_L, ax_rho_R):
        a.set_ylim(rho_y0, rho_y1)
        ymin, ymax = a.get_ylim()
        a.axhspan(ymin, 0.0, facecolor="#eeeeee", edgecolor="none", zorder=0)
        a.set_ylim(ymin, ymax)

    _label_right(ax_rho_L, 0.0, "Base0", color=STYLE["Base0"]["color"])
    _label_right(ax_rho_R, 0.0, "Base0", color=STYLE["Base0"]["color"])
    _label_at_x_point(ax_rho_L, x, S_L["rho_iota"], x_target=x[min(2, len(x) - 1)], text=r"this work ($\mathsf{I}$)", color=STYLE["Iota"]["color"])
    _label_at_x_point(ax_rho_R, x, S_R["rho_iota"], x_target=x[min(2, len(x) - 1)], text=r"this work ($\mathsf{I}$)", color=STYLE["Iota"]["color"])

    ax_rho_L.text(
        0.5,
        0.95,
        rf"$\sigma_\tau={sig_L:g}$",
        transform=ax_rho_L.transAxes,
        fontsize=6,
        va="top",
        ha="center",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.0),
    )
    ax_rho_R.text(
        0.5,
        0.95,
        rf"$\sigma_\tau={sig_R:g}$",
        transform=ax_rho_R.transAxes,
        fontsize=6,
        va="top",
        ha="center",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.0),
    )

    for a, S in [(ax_auc_L, S_L), (ax_auc_R, S_R)]:
        _eb(a, x, S["auc_iota"], S["auc_iota_lo"], S["auc_iota_hi"], label="_nolegend_", **STYLE["Iota"])
        _eb(a, x, S["auc_d07"], S["auc_d07_lo"], S["auc_d07_hi"], label=r"$\mathrm{DiscMean}0.7$", **STYLE["Disc07"])
        _eb(a, x, S["auc_d09"], S["auc_d09_lo"], S["auc_d09_hi"], label=r"$\mathrm{DiscMean}0.9$", **STYLE["Disc09"])
        _eb(a, x, S["auc_meanall"], S["auc_meanall_lo"], S["auc_meanall_hi"], label=r"$\mathrm{MeanAll}$", **STYLE["MeanAll"])
        _eb(a, x, S["auc_firstblock"], S["auc_firstblock_lo"], S["auc_firstblock_hi"], label=r"$\mathrm{FirstBlock}$", **STYLE["FirstBlock"])
        a.set_axisbelow(True)
        a.grid(False)
        a.tick_params(top=True, right=True)

    ax_auc_L.set_ylabel(r"ROC–AUC for $1\{\theta>0\}$")
    ax_auc_R.tick_params(labelleft=False)
    ax_auc_L.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    auc_lo = np.nanmin(
        [
            S_L["auc_iota_lo"].min(),
            S_L["auc_d09_lo"].min(),
            S_L["auc_d07_lo"].min(),
            S_L["auc_meanall_lo"].min(),
            S_L["auc_firstblock_lo"].min(),
            S_R["auc_iota_lo"].min(),
            S_R["auc_d09_lo"].min(),
            S_R["auc_d07_lo"].min(),
            S_R["auc_meanall_lo"].min(),
            S_R["auc_firstblock_lo"].min(),
        ]
    )
    auc_hi = np.nanmax(
        [
            S_L["auc_iota_hi"].max(),
            S_L["auc_d09_hi"].max(),
            S_L["auc_d07_hi"].max(),
            S_L["auc_meanall_hi"].max(),
            S_L["auc_firstblock_hi"].max(),
            S_R["auc_iota_hi"].max(),
            S_R["auc_d09_hi"].max(),
            S_R["auc_d07_hi"].max(),
            S_R["auc_meanall_hi"].max(),
            S_R["auc_firstblock_hi"].max(),
        ]
    )

    auc_ymin = min(auc_lo, 0.48)
    auc_pad = 0.06 * (auc_hi - auc_ymin) if np.isfinite(auc_hi - auc_ymin) else 0.0
    auc_y0, auc_y1 = auc_ymin - auc_pad, auc_hi + auc_pad
    for a in (ax_auc_L, ax_auc_R):
        a.set_ylim(auc_y0, auc_y1)
        ymin, ymax = a.get_ylim()
        a.axhspan(ymin, 0.5, facecolor="#eeeeee", edgecolor="none", zorder=0)
        a.set_ylim(ymin, ymax)

    _label_right(ax_auc_L, 0.5, "Base0", color=STYLE["Base0"]["color"])
    _label_right(ax_auc_R, 0.5, "Base0", color=STYLE["Base0"]["color"])
    _label_at_x_point(ax_auc_L, x, S_L["auc_iota"], x_target=x[min(2, len(x) - 1)], text=r"this work ($\mathsf{I}$)", color=STYLE["Iota"]["color"])
    _label_at_x_point(ax_auc_R, x, S_R["auc_iota"], x_target=x[min(2, len(x) - 1)], text=r"this work ($\mathsf{I}$)", color=STYLE["Iota"]["color"])

    ax_auc_L.text(
        0.5,
        0.95,
        rf"$\sigma_\tau={sig_L:g}$",
        transform=ax_auc_L.transAxes,
        fontsize=6,
        va="top",
        ha="center",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.0),
    )
    ax_auc_R.text(
        0.5,
        0.95,
        rf"$\sigma_\tau={sig_R:g}$",
        transform=ax_auc_R.transAxes,
        fontsize=6,
        va="top",
        ha="center",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.0),
    )

    ax_auc_R.legend(
        loc="lower right",
        bbox_to_anchor=(0.985, 0.034),
        frameon=True,
        fontsize="xx-small",
        ncol=2,
        columnspacing=0.8,
        handletextpad=0.4,
    )

    ax_auc_L.set_xticks(x)
    ax_auc_R.set_xticks(x)
    fig.supxlabel(r"mean change index $\mu_{\tau}$ (full-sequence time)", y=0.03, fontsize=8)

    for a in (ax_rho_L, ax_rho_R, ax_auc_L, ax_auc_R):
        a.margins(x=0.10)
        for sp in a.spines.values():
            sp.set_linewidth(0.8)

    fig.subplots_adjust(wspace=0.05, hspace=0.05, left=0.001, right=0.9999, top=0.9999, bottom=0.125)

    sig_tag_L = f"{sig_L:g}".replace(".", "p")
    sig_tag_R = f"{sig_R:g}".replace(".", "p")
    out_pdf = out_dir / f"fig_rho_auc_vs_mutau_sigma{sig_tag_L}_sigma{sig_tag_R}_1col.pdf"
    out_png = out_dir / f"fig_rho_auc_vs_mutau_sigma{sig_tag_L}_sigma{sig_tag_R}_1col.png"
    _save_fig(fig, out_pdf, out_png)
    plt.close(fig)


# -----------------------------------------------------------------------------
# Pairwise empirical experiment, CSV input_nets/pairwise_*.csv only
# -----------------------------------------------------------------------------


def run_pairwise_experiment_dir(
    *,
    input_nets_dir: Path,
    out_dir: Path,
    seed: int,
    anchor: Optional[str] = None,
) -> None:
    del seed

    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in input_nets_dir.glob("pairwise_*.csv") if p.is_file())

    if not files:
        print(f"[pairwise] No pairwise_*.csv files found in: {input_nets_dir}")
        return

    print(f"[pairwise] Found {len(files)} pairwise CSV files in: {input_nets_dir}")
    print(f"[pairwise] Output directory: {out_dir}")

    iota_by_file: Dict[str, Dict[int, float]] = {}
    outfrac_by_file: Dict[str, Dict[int, float]] = {}
    n_by_file: Dict[str, Dict[int, int]] = {}

    iota_fe_by_file: Dict[str, Dict[int, float]] = {}
    outfrac_fe_by_file: Dict[str, Dict[int, float]] = {}
    n_fe_by_file: Dict[str, Dict[int, int]] = {}

    file_summaries: List[Dict[str, Any]] = []

    for csv_path in files:
        stem = csv_path.stem
        print(f"[pairwise] Processing: {csv_path.name}")

        incidents_full, incidents_fe, meta = load_csv_build_streams(csv_path)
        file_summaries.append(meta)

        node_rows: List[Dict[str, Any]] = []

        iota_map: Dict[int, float] = {}
        outfrac_map: Dict[int, float] = {}
        n_map: Dict[int, int] = {}

        iota_fe_map: Dict[int, float] = {}
        outfrac_fe_map: Dict[int, float] = {}
        n_fe_map: Dict[int, int] = {}

        nodes = sorted(set(incidents_full.keys()) | set(incidents_fe.keys()))

        for node in nodes:
            full = compute_initiative_metrics(incidents_full.get(node, []))
            fe = compute_initiative_metrics(incidents_fe.get(node, []))

            if full is None:
                continue

            row: Dict[str, Any] = {
                "file": stem,
                "node": int(node),
                "full_n": full.n,
                "full_n_out": full.n_out,
                "full_n_blocks": full.n_blocks,
                "full_has_ties": int(full.has_ties),
                "full_iota": full.iota,
                "full_firstblock": full.firstblock,
                "full_outfrac_all": full.meanall,
                "full_disc09": full.disc09,
                "full_disc07": full.disc07,
            }

            iota_map[int(node)] = full.iota
            outfrac_map[int(node)] = full.meanall
            n_map[int(node)] = full.n

            if fe is None:
                row.update(
                    {
                        "fe_n": 0,
                        "fe_n_out": 0,
                        "fe_n_blocks": 0,
                        "fe_has_ties": 0,
                        "fe_iota": float("nan"),
                        "fe_firstblock": float("nan"),
                        "fe_outfrac_all": float("nan"),
                        "fe_disc09": float("nan"),
                        "fe_disc07": float("nan"),
                    }
                )
            else:
                row.update(
                    {
                        "fe_n": fe.n,
                        "fe_n_out": fe.n_out,
                        "fe_n_blocks": fe.n_blocks,
                        "fe_has_ties": int(fe.has_ties),
                        "fe_iota": fe.iota,
                        "fe_firstblock": fe.firstblock,
                        "fe_outfrac_all": fe.meanall,
                        "fe_disc09": fe.disc09,
                        "fe_disc07": fe.disc07,
                    }
                )

                iota_fe_map[int(node)] = fe.iota
                outfrac_fe_map[int(node)] = fe.meanall
                n_fe_map[int(node)] = fe.n

            node_rows.append(row)

        write_csv(out_dir / f"{stem}_node_metrics.csv", node_rows)

        iota_by_file[stem] = iota_map
        outfrac_by_file[stem] = outfrac_map
        n_by_file[stem] = n_map

        iota_fe_by_file[stem] = iota_fe_map
        outfrac_fe_by_file[stem] = outfrac_fe_map
        n_fe_by_file[stem] = n_fe_map

    write_csv(out_dir / "pairwise_file_summaries.csv", file_summaries)

    stems = sorted(iota_by_file.keys())

    if anchor is not None:
        if anchor not in stems:
            raise ValueError(f"Anchor '{anchor}' not found. Available stems: {stems}")
        pairs = [(anchor, b) for b in stems if b != anchor]
    else:
        pairs = list(itertools.combinations(stems, 2))

    corr_rows = _build_pairwise_corr_rows(
        iota_by_file,
        outfrac_by_file,
        n_by_file,
        pairs,
    )
    write_csv(out_dir / "pairwise_spearman_iota_and_outfrac.csv", corr_rows)

    corr_rows_fe = _build_pairwise_fe_corr_rows(
        iota_fe_by_file,
        outfrac_fe_by_file,
        n_fe_by_file,
        pairs,
    )
    write_csv(out_dir / "pairwise_spearman_iota_fe_and_outfrac_fe.csv", corr_rows_fe)

    print(f"[pairwise] Wrote pairwise outputs to: {out_dir}")


def _build_pairwise_corr_rows(
    iota_by_file: Dict[str, Dict[int, float]],
    outfrac_by_file: Dict[str, Dict[int, float]],
    n_by_file: Dict[str, Dict[int, int]],
    pairs: Sequence[Tuple[str, str]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    for a, b in pairs:
        A_iota, B_iota = iota_by_file[a], iota_by_file[b]
        A_p, B_p = outfrac_by_file[a], outfrac_by_file[b]
        A_n, B_n = n_by_file[a], n_by_file[b]

        common = sorted(set(A_iota) & set(B_iota) & set(A_p) & set(B_p) & set(A_n) & set(B_n))

        def nodes_with_min_n(min_n: int) -> List[int]:
            return [node for node in common if A_n[node] >= min_n and B_n[node] >= min_n]

        def rho_pair(
            nodes: Sequence[int],
            X: Dict[int, float],
            Y: Dict[int, float],
        ) -> Tuple[float, float]:
            if len(nodes) < 3:
                return float("nan"), float("nan")

            return _spearman_pair(
                np.asarray([X[node] for node in nodes], dtype=np.float64),
                np.asarray([Y[node] for node in nodes], dtype=np.float64),
            )

        def partial_pair(nodes: Sequence[int]) -> Tuple[float, float]:
            if len(nodes) < 3:
                return float("nan"), float("nan")

            xa = np.asarray([A_iota[node] for node in nodes], dtype=np.float64)
            xb = np.asarray([B_iota[node] for node in nodes], dtype=np.float64)

            pa = np.asarray([A_p[node] for node in nodes], dtype=np.float64)
            pb = np.asarray([B_p[node] for node in nodes], dtype=np.float64)

            na = np.asarray([A_n[node] for node in nodes], dtype=np.float64)
            nb = np.asarray([B_n[node] for node in nodes], dtype=np.float64)

            return _partial_spearman_rank_resid(
                xa,
                xb,
                np.column_stack([pa, pb, na, nb]),
            )

        row: Dict[str, Any] = {"file_a": a, "file_b": b}

        suffix_nodes = [("all", common)] + [
            (f"n_ge_{thr}", nodes_with_min_n(thr))
            for thr in N_THRESHOLDS
        ]

        for suffix, nodes in suffix_nodes:
            rho_iota, p_iota = rho_pair(nodes, A_iota, B_iota)
            rho_p, p_p = rho_pair(nodes, A_p, B_p)
            rho_part, p_part = partial_pair(nodes)

            row[f"n_common_nodes_{suffix}"] = len(nodes)
            row[f"spearman_rho_iota_{suffix}"] = rho_iota
            row[f"spearman_p_iota_{suffix}"] = p_iota
            row[f"spearman_rho_outfrac_all_{suffix}"] = rho_p
            row[f"spearman_p_outfrac_all_{suffix}"] = p_p
            row[f"partial_spearman_rho_iota_given_outfrac_n_{suffix}"] = rho_part
            row[f"partial_spearman_p_iota_given_outfrac_n_{suffix}"] = p_part

        rows.append(row)

    return rows


def _build_pairwise_fe_corr_rows(
    iota_fe_by_file: Dict[str, Dict[int, float]],
    outfrac_fe_by_file: Dict[str, Dict[int, float]],
    n_fe_by_file: Dict[str, Dict[int, int]],
    pairs: Sequence[Tuple[str, str]],
) -> List[Dict[str, Any]]:
    """
    Build FE pairwise rows.

    The FE partial Spearman uses FE-matched controls:
      - fe_outfrac_all in site A
      - fe_outfrac_all in site B
      - fe_n in site A
      - fe_n in site B
    """
    rows: List[Dict[str, Any]] = []

    for a, b in pairs:
        A_iota, B_iota = iota_fe_by_file[a], iota_fe_by_file[b]
        A_p, B_p = outfrac_fe_by_file[a], outfrac_fe_by_file[b]
        A_n, B_n = n_fe_by_file[a], n_fe_by_file[b]

        common = sorted(set(A_iota) & set(B_iota) & set(A_p) & set(B_p) & set(A_n) & set(B_n))

        def nodes_with_min_n(min_n: int) -> List[int]:
            return [node for node in common if A_n[node] >= min_n and B_n[node] >= min_n]

        def rho_pair(
            nodes: Sequence[int],
            X: Dict[int, float],
            Y: Dict[int, float],
        ) -> Tuple[float, float]:
            if len(nodes) < 3:
                return float("nan"), float("nan")

            return _spearman_pair(
                np.asarray([X[node] for node in nodes], dtype=np.float64),
                np.asarray([Y[node] for node in nodes], dtype=np.float64),
            )

        def partial_pair(nodes: Sequence[int]) -> Tuple[float, float]:
            if len(nodes) < 3:
                return float("nan"), float("nan")

            xa = np.asarray([A_iota[node] for node in nodes], dtype=np.float64)
            xb = np.asarray([B_iota[node] for node in nodes], dtype=np.float64)

            pa = np.asarray([A_p[node] for node in nodes], dtype=np.float64)
            pb = np.asarray([B_p[node] for node in nodes], dtype=np.float64)

            na = np.asarray([A_n[node] for node in nodes], dtype=np.float64)
            nb = np.asarray([B_n[node] for node in nodes], dtype=np.float64)

            return _partial_spearman_rank_resid(
                xa,
                xb,
                np.column_stack([pa, pb, na, nb]),
            )

        row: Dict[str, Any] = {"file_a": a, "file_b": b}

        suffix_nodes = [("all", common)] + [
            (f"n_ge_{thr}", nodes_with_min_n(thr))
            for thr in N_THRESHOLDS
        ]

        for suffix, nodes in suffix_nodes:
            rho_iota, p_iota = rho_pair(nodes, A_iota, B_iota)
            rho_p, p_p = rho_pair(nodes, A_p, B_p)
            rho_part, p_part = partial_pair(nodes)

            row[f"n_common_nodes_{suffix}"] = len(nodes)
            row[f"spearman_rho_iota_fe_{suffix}"] = rho_iota
            row[f"spearman_p_iota_fe_{suffix}"] = p_iota
            row[f"spearman_rho_outfrac_fe_{suffix}"] = rho_p
            row[f"spearman_p_outfrac_fe_{suffix}"] = p_p
            row[f"partial_spearman_rho_iota_fe_given_outfrac_fe_n_fe_{suffix}"] = rho_part
            row[f"partial_spearman_p_iota_fe_given_outfrac_fe_n_fe_{suffix}"] = p_part

        rows.append(row)

    return rows


# -----------------------------------------------------------------------------
# Descriptive empirical experiment, all regular files in input_nets
# -----------------------------------------------------------------------------


def _stream_summary_fields(
    incidents_by_node: Dict[int, List[Tuple[int, int]]],
    *,
    prefix: str,
) -> Tuple[Dict[str, Any], Dict[int, float], Dict[int, int]]:
    """
    Summarize one stream family.

    prefix="" gives full-sequence column names.
    prefix="fe_" gives FE-prefixed columns.
    """
    iota_all: List[float] = []
    outfrac_all: List[float] = []
    n_all: List[int] = []
    has_ties_all: List[int] = []

    iota_frac_all: List[Fraction] = []
    iota_frac_n_ge_2: List[Fraction] = []

    iota_by_node: Dict[int, float] = {}
    n_by_node: Dict[int, int] = {}

    prefix_all_frac: Dict[int, List[Fraction]] = {k: [] for k in (2, 3, 4, 5)}
    prefix_tiefree_frac: Dict[int, List[Fraction]] = {k: [] for k in (2, 3, 4, 5)}
    prefix_n_nodes: Dict[int, int] = {k: 0 for k in (2, 3, 4, 5)}
    prefix_n_nodes_tiefree: Dict[int, int] = {k: 0 for k in (2, 3, 4, 5)}

    for node, incidents in incidents_by_node.items():
        met = compute_initiative_metrics(incidents)
        exact = compute_initiative_fraction(incidents)

        if met is None or exact is None:
            continue

        iota_all.append(met.iota)
        outfrac_all.append(met.meanall)
        n_all.append(met.n)
        has_ties_all.append(int(met.has_ties))

        iota_by_node[int(node)] = met.iota
        n_by_node[int(node)] = met.n

        iota_frac_all.append(exact["iota_frac"])
        if exact["n"] >= 2:
            iota_frac_n_ge_2.append(exact["iota_frac"])

        for k in (2, 3, 4, 5):
            pref = compute_prefix_iota(incidents, h_max=k)

            if pref is None:
                continue

            prefix_n_nodes[k] += 1
            prefix_all_frac[k].append(pref["iota_frac"])

            if pref["tie_free"]:
                prefix_n_nodes_tiefree[k] += 1
                prefix_tiefree_frac[k].append(pref["iota_frac"])

    iota_arr = np.asarray(iota_all, dtype=np.float64)
    outfrac_arr = np.asarray(outfrac_all, dtype=np.float64)
    n_arr = np.asarray(n_all, dtype=np.int64)
    has_ties_arr = np.asarray(has_ties_all, dtype=np.int64)

    mask_n_ge_2 = n_arr >= 2 if n_arr.size else np.asarray([], dtype=bool)

    iota_n_ge_2 = iota_arr[mask_n_ge_2] if iota_arr.size else np.asarray([], dtype=float)
    outfrac_n_ge_2 = outfrac_arr[mask_n_ge_2] if outfrac_arr.size else np.asarray([], dtype=float)
    ties_n_ge_2 = has_ties_arr[mask_n_ge_2] if has_ties_arr.size else np.asarray([], dtype=int)

    def col(name: str) -> str:
        return f"{prefix}{name}"

    row: Dict[str, Any] = {}

    for key, value in _summary_stats(iota_arr).items():
        row[col(f"iota_{key}")] = value

    for key, value in _summary_stats(iota_n_ge_2).items():
        row[col(f"iota_n_ge_2_{key}")] = value

    for key, value in _summary_stats(outfrac_arr).items():
        row[col(f"outfrac_all_{key}")] = value

    for key, value in _summary_stats(outfrac_n_ge_2).items():
        row[col(f"outfrac_all_n_ge_2_{key}")] = value

    for key, value in _summary_stats(n_arr).items():
        row[col(f"n_{key}")] = value

    row[col("n_nodes_with_iota")] = int(iota_arr.size)
    row[col("n_nodes_with_iota_n_ge_2")] = int(iota_n_ge_2.size)

    row[col("n_nodes_with_ties")] = int(has_ties_arr.sum()) if has_ties_arr.size else 0
    row[col("n_nodes_with_ties_n_ge_2")] = int(ties_n_ge_2.sum()) if ties_n_ge_2.size else 0

    row[col("frac_nodes_with_ties")] = float(has_ties_arr.mean()) if has_ties_arr.size else float("nan")
    row[col("frac_nodes_with_ties_n_ge_2")] = float(ties_n_ge_2.mean()) if ties_n_ge_2.size else float("nan")

    n_distinct_iota = _distinct_fraction_count(iota_frac_all)
    n_distinct_iota_n_ge_2 = _distinct_fraction_count(iota_frac_n_ge_2)

    row[col("n_distinct_iota")] = n_distinct_iota
    row[col("n_distinct_iota_n_ge_2")] = n_distinct_iota_n_ge_2

    row[col("ratio_distinct_iota")] = (
        n_distinct_iota / iota_arr.size if iota_arr.size else float("nan")
    )
    row[col("ratio_distinct_iota_n_ge_2")] = (
        n_distinct_iota_n_ge_2 / iota_n_ge_2.size if iota_n_ge_2.size else float("nan")
    )

    row[col("kendall_taub_iota_outfrac_all")] = kendall_tau_b(iota_arr, outfrac_arr)
    row[col("kendall_taub_iota_outfrac_all_n_ge_2")] = kendall_tau_b(iota_n_ge_2, outfrac_n_ge_2)

    for k in (2, 3, 4, 5):
        n_distinct_all = _distinct_fraction_count(prefix_all_frac[k])
        n_distinct_tiefree = _distinct_fraction_count(prefix_tiefree_frac[k])
        max_possible_tiefree = len(achievable_tiefree_prefix_values_upto(k))

        row[col(f"n_nodes_stop_k_{k}")] = prefix_n_nodes[k]
        row[col(f"n_nodes_stop_k_{k}_tiefree")] = prefix_n_nodes_tiefree[k]
        row[col(f"frac_nodes_stop_k_{k}_tiefree")] = (
            prefix_n_nodes_tiefree[k] / prefix_n_nodes[k] if prefix_n_nodes[k] else float("nan")
        )

        row[col(f"n_distinct_iota_stop_k_{k}")] = n_distinct_all
        row[col(f"n_distinct_iota_stop_k_{k}_tiefree")] = n_distinct_tiefree
        row[col(f"max_possible_distinct_iota_stop_k_{k}_tiefree")] = max_possible_tiefree
        row[col(f"frac_distinct_iota_stop_k_{k}_tiefree")] = (
            n_distinct_tiefree / max_possible_tiefree if max_possible_tiefree else float("nan")
        )

    return row, iota_by_node, n_by_node


def summarize_network_initiative_full_and_fe(
    incidents_full_by_node: Dict[int, List[Tuple[int, int]]],
    incidents_fe_by_node: Dict[int, List[Tuple[int, int]]],
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    row: Dict[str, Any] = normalize_loader_meta(meta)

    full_fields, full_iota_by_node, full_n_by_node = _stream_summary_fields(
        incidents_full_by_node,
        prefix="",
    )
    fe_fields, fe_iota_by_node, fe_n_by_node = _stream_summary_fields(
        incidents_fe_by_node,
        prefix="fe_",
    )

    row.update(full_fields)
    row.update(fe_fields)

    common = sorted(set(full_iota_by_node) & set(fe_iota_by_node))
    common_n_ge_2 = [
        node
        for node in common
        if full_n_by_node.get(node, 0) >= 2 and fe_n_by_node.get(node, 0) >= 2
    ]

    row["n_common_nodes_iota_full_fe"] = len(common)
    row["n_common_nodes_iota_full_fe_n_ge_2"] = len(common_n_ge_2)

    row["kendall_taub_iota_full_fe"] = kendall_tau_b(
        np.asarray([full_iota_by_node[node] for node in common], dtype=np.float64),
        np.asarray([fe_iota_by_node[node] for node in common], dtype=np.float64),
    )

    row["kendall_taub_iota_full_fe_n_ge_2"] = kendall_tau_b(
        np.asarray([full_iota_by_node[node] for node in common_n_ge_2], dtype=np.float64),
        np.asarray([fe_iota_by_node[node] for node in common_n_ge_2], dtype=np.float64),
    )

    return row


def make_descriptive_iota_kde_pdf(
    incidents_by_node: Dict[int, List[Tuple[int, int]]],
    *,
    dataset_name: str,
    out_dir: Path,
    metric_tag: str,
    x_label: str,
    thresholds: Sequence[int] = KDE_N_THRESHOLDS,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    plotted = False
    x_grid = np.linspace(0.0, 1.0, 512)

    for thr in thresholds:
        vals: List[float] = []

        for incidents in incidents_by_node.values():
            met = compute_initiative_metrics(incidents)

            if met is not None and met.n >= thr and np.isfinite(met.iota):
                vals.append(met.iota)

        arr = np.asarray(vals, dtype=np.float64)
        arr = arr[np.isfinite(arr)]

        if arr.size < 2 or np.unique(arr).size < 2:
            continue

        try:
            kde = gaussian_kde(arr)
            ax.plot(x_grid, kde(x_grid), label=rf"$n_i \geq {thr}$")
            plotted = True
        except Exception:
            continue

    if not plotted:
        plt.close(fig)
        print(f"[descriptive] Skipping {metric_tag} KDE for {dataset_name}: not enough variation.")
        return

    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Density")
    ax.set_title(dataset_name)
    ax.grid(False)
    ax.legend(frameon=True)

    fig.tight_layout()

    fig.savefig(
        out_dir / f"descriptive_{dataset_name}_{metric_tag}_kde_by_n_threshold.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)


def run_descriptive_aggregate_dir(
    *,
    input_nets_dir: Path,
    out_csv: Path,
    dedup_presence_events: bool = True,
) -> None:
    files = sorted(p for p in input_nets_dir.iterdir() if p.is_file())

    if not files:
        print(f"[descriptive] No regular files found in: {input_nets_dir}")
        return

    print(f"[descriptive] Found {len(files)} regular files in: {input_nets_dir}")
    print(f"[descriptive] Output CSV: {out_csv}")

    rows: List[Dict[str, Any]] = []
    kde_dir = out_csv.parent / "iota_kde_plots"

    for path in files:
        incidents_full, incidents_fe, meta = load_empirical_file_build_streams(
            path,
            dedup_presence_events=dedup_presence_events,
        )

        if meta.get("n_used", 0) == 0:
            print(f"[descriptive] Skipping {path.name}: no parseable directed events.")
            continue

        row = summarize_network_initiative_full_and_fe(incidents_full, incidents_fe, meta)
        rows.append(row)

        make_descriptive_iota_kde_pdf(
            incidents_full,
            dataset_name=path.stem,
            out_dir=kde_dir,
            metric_tag="iota",
            x_label=r"$\mathsf{I}_i$",
        )

        make_descriptive_iota_kde_pdf(
            incidents_fe,
            dataset_name=path.stem,
            out_dir=kde_dir,
            metric_tag="iota_fe",
            x_label=r"$\mathsf{I}^{\mathrm{FE}}_i$",
        )

        print(
            f"[descriptive] Processed {path.name}: "
            f"used {meta['n_used']} events, "
            f"{row.get('n_nodes_with_iota', 0)} full active nodes, "
            f"{row.get('fe_n_nodes_with_iota', 0)} FE active nodes."
        )

    if not rows:
        print(f"[descriptive] No parseable temporal edge-list files found in: {input_nets_dir}")
        return

    write_csv(out_csv, rows)
    print(f"[descriptive] Wrote summary: {out_csv}")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def _validate_synthetic_args(args: argparse.Namespace) -> Tuple[List[float], List[float]]:
    if args.N < 2 or args.N % 2 != 0:
        raise SystemExit("ERROR: --N must be an even integer >= 2.")

    if args.T < 2:
        raise SystemExit("ERROR: --T must be >= 2.")

    if not (0.0 < args.epsilon < 0.5):
        raise SystemExit("ERROR: --epsilon must lie in (0, 0.5).")

    if args.R < 1:
        raise SystemExit("ERROR: --R must be >= 1.")

    if args.B < 0:
        raise SystemExit("ERROR: --B must be >= 0.")

    if args.mu_tau_step < 1:
        raise SystemExit("ERROR: --mu-tau-step must be >= 1.")

    sigma_list = parse_float_list(args.sigma_tau_list)

    if not sigma_list:
        raise SystemExit("ERROR: --sigma-tau-list must be non-empty.")

    if args.mu_tau_list is not None:
        mu_list = parse_float_list(args.mu_tau_list)
    else:
        if args.T < 3:
            raise SystemExit("ERROR: automatic mu_tau grid requires T >= 3. Use --mu-tau-list for T=2.")
        mu_list = [float(mu) for mu in range(2, args.T, args.mu_tau_step)]

    if not mu_list:
        raise SystemExit("ERROR: mu_tau list must be non-empty.")

    if any(mu < 1 or mu > args.T - 1 for mu in mu_list):
        raise SystemExit(f"ERROR: each mu_tau must lie in [1, {args.T - 1}].")

    return mu_list, sigma_list


def run_synthetic_from_args(
    args: argparse.Namespace,
    *,
    synthetic_agg_csv: Path,
    synthetic_reps_csv: Optional[Path],
    synthetic_fig_dir: Path,
) -> None:
    mu_list, sigma_list = _validate_synthetic_args(args)
    settings = [(mu, sig) for mu in mu_list for sig in sigma_list]

    print(
        f"[synthetic] N={args.N}, T={args.T}, epsilon={args.epsilon:.3f}, "
        f"R={args.R}, B={args.B}, seed={args.seed}"
    )
    print(f"[synthetic] mu_tau grid: {mu_list}")
    print(f"[synthetic] sigma_tau grid: {sigma_list}")
    print(f"[synthetic] Aggregate CSV: {synthetic_agg_csv}")

    all_rep_rows: List[Dict[str, Any]] = []
    agg_rows: List[Dict[str, Any]] = []
    rng_summary = np.random.default_rng(args.seed + 99_991)

    for mu_tau, sigma_tau in settings:
        reps = [
            run_one_replicate(
                rep=r,
                base_seed=args.seed,
                N=args.N,
                T=args.T,
                epsilon=args.epsilon,
                mu_tau=mu_tau,
                sigma_tau=sigma_tau,
            )
            for r in range(args.R)
        ]

        row = summarize_setting(reps, B=args.B, rng=rng_summary)
        agg_rows.append(row)

        print(
            f"[synthetic] mu_tau={mu_tau}, sigma_tau={sigma_tau}: "
            f"AUC(I)={row['auc_iota_mean']:.3f}, "
            f"rho(theta, I)={row['rho_iota_mean']:.3f}"
        )

        if synthetic_reps_csv is not None:
            all_rep_rows.extend(asdict(rep) for rep in reps)

    write_csv(synthetic_agg_csv, agg_rows)
    print(f"[synthetic] Wrote: {synthetic_agg_csv}")

    if synthetic_reps_csv is not None:
        write_csv(synthetic_reps_csv, all_rep_rows)
        print(f"[synthetic] Wrote: {synthetic_reps_csv}")

    make_fig_rho_auc_vs_mu_tau_extremes_1col(
        agg_rows,
        out_dir=synthetic_fig_dir,
    )
    print(f"[synthetic] Wrote figures to: {synthetic_fig_dir}")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Exact full-sequence initiative synthetic benchmark and empirical utilities."
    )

    # Experiment selection.
    # Default: run all experiments.
    # Use exactly one of these flags to run a single experiment.
    p.add_argument(
        "--synthetic-only",
        action="store_true",
        help="Run only the synthetic benchmark.",
    )
    p.add_argument(
        "--pairwise-only",
        action="store_true",
        help="Run only the pairwise empirical experiment.",
    )
    p.add_argument(
        "--descriptive-only",
        action="store_true",
        help="Run only the descriptive empirical experiment.",
    )

    # Synthetic benchmark.
    p.add_argument("--N", type=int, default=200, help="Number of nodes; must be even.")
    p.add_argument("--T", type=int, default=8, help="Synthetic time steps.")
    p.add_argument("--epsilon", type=float, default=0.40, help="Bias amplitude in the orientation rule.")
    p.add_argument("--R", type=int, default=2000, help="Replicates per synthetic setting.")
    p.add_argument("--B", type=int, default=5000, help="Bootstrap resamples for synthetic CIs.")
    p.add_argument("--seed", type=int, default=0, help="Base random seed.")
    p.add_argument("--sigma-tau-list", type=str, default="1,2,3", help="Comma-separated sigma_tau values.")
    p.add_argument("--mu-tau-list", type=str, default=None, help="Optional comma-separated mu_tau values.")
    p.add_argument("--mu-tau-step", type=int, default=1, help="Step for default mu_tau grid.")

    # Output layout.
    p.add_argument("--out-dir", type=str, default="out", help="Root output directory.")
    p.add_argument("--out-agg", type=str, default=None, help="Synthetic aggregate CSV path.")
    p.add_argument(
        "--out-reps",
        nargs="?",
        const="__DEFAULT__",
        default=None,
        help="Optional synthetic replicate CSV path. If supplied without value, use default path.",
    )
    p.add_argument("--fig-dir", type=str, default=None, help="Synthetic figure output directory.")

    # Empirical input.
    p.add_argument(
        "--input-nets-dir",
        type=str,
        default="input_nets",
        help="Single empirical input directory. Pairwise uses pairwise_*.csv; descriptive uses all regular files.",
    )

    # Pairwise experiment.
    p.add_argument(
        "--pairwise-outdir",
        dest="pairwise_outdir",
        type=str,
        default=None,
        help="Pairwise output directory. Default: out/pairwise.",
    )
    p.add_argument(
        "--pairwise-anchor",
        dest="pairwise_anchor",
        type=str,
        default="pairwise_stackexchange_math",
        help="Anchor file stem for pairwise comparisons. Use empty string to compare all pairs.",
    )

    # Descriptive experiment.
    p.add_argument(
        "--descriptive-outcsv",
        dest="descriptive_outcsv",
        type=str,
        default=None,
        help="Descriptive summary CSV. Default: out/descriptive/descriptive_initiative_summary.csv.",
    )

    return p


def main() -> None:
    args = build_arg_parser().parse_args()

    only_flags = [
        args.synthetic_only,
        args.pairwise_only,
        args.descriptive_only,
    ]

    if sum(bool(x) for x in only_flags) > 1:
        raise SystemExit(
            "ERROR: Use at most one of --synthetic-only, --pairwise-only, --descriptive-only."
        )

    run_all = not any(only_flags)

    run_synthetic = run_all or args.synthetic_only
    run_pairwise = run_all or args.pairwise_only
    run_descriptive = run_all or args.descriptive_only

    out_root = Path(args.out_dir)

    synthetic_outdir = out_root / "synthetic"
    synthetic_agg_csv = Path(args.out_agg) if args.out_agg else synthetic_outdir / "synthetic_aggregate.csv"

    if args.out_reps is None:
        synthetic_reps_csv = None
    elif args.out_reps == "__DEFAULT__":
        synthetic_reps_csv = synthetic_outdir / "synthetic_replicates.csv"
    else:
        synthetic_reps_csv = Path(args.out_reps)

    synthetic_fig_dir = Path(args.fig_dir) if args.fig_dir else synthetic_outdir / "figures"

    pairwise_outdir = Path(args.pairwise_outdir) if args.pairwise_outdir else out_root / "pairwise"

    descriptive_outdir = out_root / "descriptive"
    descriptive_outcsv = (
        Path(args.descriptive_outcsv)
        if args.descriptive_outcsv
        else descriptive_outdir / "descriptive_initiative_summary.csv"
    )

    input_nets_dir = Path(args.input_nets_dir)

    if run_pairwise or run_descriptive:
        if not input_nets_dir.exists():
            raise SystemExit(f"ERROR: empirical input directory does not exist: {input_nets_dir}")
        if not input_nets_dir.is_dir():
            raise SystemExit(f"ERROR: empirical input path is not a directory: {input_nets_dir}")

    if run_synthetic:
        run_synthetic_from_args(
            args,
            synthetic_agg_csv=synthetic_agg_csv,
            synthetic_reps_csv=synthetic_reps_csv,
            synthetic_fig_dir=synthetic_fig_dir,
        )

    if run_pairwise:
        anchor = args.pairwise_anchor if args.pairwise_anchor.strip() else None

        run_pairwise_experiment_dir(
            input_nets_dir=input_nets_dir,
            out_dir=pairwise_outdir,
            seed=int(args.seed),
            anchor=anchor,
        )

    if run_descriptive:
        run_descriptive_aggregate_dir(
            input_nets_dir=input_nets_dir,
            out_csv=descriptive_outcsv,
            dedup_presence_events=True,
        )


if __name__ == "__main__":
    main()