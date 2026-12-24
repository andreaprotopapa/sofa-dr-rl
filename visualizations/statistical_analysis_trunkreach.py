#!/usr/bin/env python3
"""Seed-level statistical analysis for RF-DROPO Figure 4 (TrunkReach).

Independent statistical unit: one independently trained policy seed.
Target-level evaluations from the same seed are aggregated (default: mean)
before any primary hypothesis test.

Requires numpy, pandas, scipy, statsmodels, matplotlib and seaborn (no SOFA).

Example::

    python statistical_analysis_trunkreach.py \\
        --input ./trunkreach_data \\
        --output-dir ./trunkreach_stats_out \\
        --metric final_goal_distance \\
        --aggregate mean \\
        --reference-method RF-DROPO \\
        --n-permutations 100000 \\
        --seed 123
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

METHOD_FILE_MAP: Mapping[str, str] = {
    "target": "Target",
    "udr": "UDR",
    "bayessim": "BayesSim",
    "npdr": "NPDR",
    "rfdropo": "RF-DROPO",
    "dropo": "RF-DROPO",
}

EXPECTED_N_SEEDS: Mapping[str, int] = {
    "Target": 5,
    "RF-DROPO": 5,
    "BayesSim": 5,
    "NPDR": 5,
    "UDR": 10,
}

PREFERRED_METHOD_ORDER: Sequence[str] = (
    "Target",
    "UDR",
    "BayesSim",
    "NPDR",
    "RF-DROPO",
)

# Holm multiplicity family: RF-DROPO vs transferable baselines only.
# Target (oracle) is still tested and reported, but excluded from Holm.
HOLM_FAMILY_BASELINES: frozenset = frozenset({"UDR", "BayesSim", "NPDR"})

PALETTE: Mapping[str, str] = {
    "RF-DROPO": "#1976D2",
    "Target": "#D32F2F",
    "UDR": "#F57C00",
    "NPDR": "#FBC02D",
    "BayesSim": "#388E3C",
}

# Cliff's delta magnitude thresholds (Romano et al., 2006 style labels).
CLIFF_DELTA_THRESHOLDS: Sequence[Tuple[float, str]] = (
    (0.147, "negligible"),
    (0.33, "small"),
    (0.474, "medium"),
    (float("inf"), "large"),
)

EXACT_PERM_MAX_COMBINATIONS = 50_000

SMALL_N_WARNING = (
    "With only 5 independent seeds per method, normality tests have very low "
    "power and cannot establish that the data are normally distributed."
)

PSEUDOREP_NOTE = (
    "Primary tests use exactly one aggregate observation per independently "
    "trained policy seed. Pooled target-level evaluations are never passed to "
    "the primary Welch ANOVA, pairwise Welch, permutation, Kruskal-Wallis, or "
    "Mann-Whitney procedures."
)

EPISODE_UNIT_WARNING = (
    "WARNING: unit=episode treats every target evaluation as an independent "
    "observation (same pooling as the Figure 4 boxplot). Evaluations from the "
    "same trained policy are dependent; this analysis is therefore subject to "
    "pseudoreplication and is NOT the primary reviewer-requested analysis. "
    "Prefer --unit seed for manuscript claims."
)


# ---------------------------------------------------------------------------
# Effect sizes
# ---------------------------------------------------------------------------

def hedges_g(x: np.ndarray, y: np.ndarray) -> float:
    """Hedges' g for independent samples using the pooled SD and small-sample correction.

    Cohen's d (pooled)::

        s_p = sqrt(((n_x-1)*s_x^2 + (n_y-1)*s_y^2) / (n_x + n_y - 2))
        d   = (mean(x) - mean(y)) / s_p

    Hedges' small-sample correction (Hedges & Olkin, 1985)::

        J = 1 - 3 / (4*(n_x + n_y) - 9)
        g = J * d

    The denominator is the conventional pooled SD; it does **not** remove
    heteroscedasticity. Prefer the raw mean difference when variances differ
    and interpretability in the original distance unit matters.
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    n_x, n_y = x.size, y.size
    if n_x < 2 or n_y < 2:
        raise ValueError(
            f"Hedges' g requires at least 2 observations per group; got n_x={n_x}, n_y={n_y}."
        )
    s_x = np.var(x, ddof=1)
    s_y = np.var(y, ddof=1)
    dof = n_x + n_y - 2
    s_pooled = math.sqrt(((n_x - 1) * s_x + (n_y - 1) * s_y) / dof)
    if s_pooled == 0.0:
        diff = float(np.mean(x) - np.mean(y))
        if diff == 0.0:
            return 0.0
        raise ValueError(
            "Hedges' g undefined: pooled SD is zero but group means differ "
            f"(diff={diff})."
        )
    d = (float(np.mean(x)) - float(np.mean(y))) / s_pooled
    j = 1.0 - 3.0 / (4.0 * (n_x + n_y) - 9.0)
    return float(j * d)


def bootstrap_hedges_g_ci(
    x: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 10_000,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """Percentile bootstrap CI for Hedges' g (pooled-SD definition)."""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    n_x, n_y = x.size, y.size
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        xb = x[rng.integers(0, n_x, size=n_x)]
        yb = y[rng.integers(0, n_y, size=n_y)]
        try:
            boots[i] = hedges_g(xb, yb)
        except ValueError:
            boots[i] = np.nan
    boots = boots[np.isfinite(boots)]
    if boots.size == 0:
        raise RuntimeError("Bootstrap CI for Hedges' g failed: all replicates invalid.")
    lo = float(np.quantile(boots, alpha / 2.0))
    hi = float(np.quantile(boots, 1.0 - alpha / 2.0))
    return lo, hi


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Cliff's delta: P(X > Y) - P(X < Y).

    Identical samples yield delta = 0.
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    n_x, n_y = x.size, y.size
    if n_x == 0 or n_y == 0:
        raise ValueError("Cliff's delta requires non-empty groups.")
    # Efficient dominance count
    more = 0
    less = 0
    for xi in x:
        more += int(np.sum(xi > y))
        less += int(np.sum(xi < y))
    return float((more - less) / (n_x * n_y))


def cliffs_delta_label(delta: float) -> str:
    ad = abs(delta)
    for thresh, label in CLIFF_DELTA_THRESHOLDS:
        if ad < thresh:
            return label
    return "large"


# ---------------------------------------------------------------------------
# Multiple comparisons
# ---------------------------------------------------------------------------

def holm_adjust(pvalues: Sequence[float]) -> np.ndarray:
    """Holm step-down adjusted p-values (same order as input)."""
    p = np.asarray(pvalues, dtype=float)
    if p.size == 0:
        return p
    reject, p_adj, _, _ = multipletests(p, alpha=0.05, method="holm")
    del reject
    return p_adj


# ---------------------------------------------------------------------------
# Permutation tests
# ---------------------------------------------------------------------------

def n_combinations(n: int, k: int) -> int:
    return int(math.comb(n, k))


def exact_mean_diff_permutation_pvalue(
    x: np.ndarray,
    y: np.ndarray,
) -> Tuple[float, float, int, str]:
    """Two-sided exact permutation p-value for |mean(x) - mean(y)|.

    Enumerates all unique assignments of ``len(x)`` observations to the first
    group from the pooled sample. Returns
    ``(observed_mean_diff, p_value, n_permutations, method_label)``.
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    n_x, n_y = x.size, y.size
    pooled = np.concatenate([x, y])
    n = pooled.size
    n_comb = n_combinations(n, n_x)
    if n_comb > EXACT_PERM_MAX_COMBINATIONS:
        raise ValueError(
            f"Exact enumeration of C({n},{n_x})={n_comb} exceeds "
            f"EXACT_PERM_MAX_COMBINATIONS={EXACT_PERM_MAX_COMBINATIONS}."
        )
    observed = float(np.mean(x) - np.mean(y))
    obs_abs = abs(observed)
    count = 0
    for idx in combinations(range(n), n_x):
        g1 = pooled[list(idx)]
        mask = np.ones(n, dtype=bool)
        mask[list(idx)] = False
        g2 = pooled[mask]
        if abs(float(np.mean(g1) - np.mean(g2))) >= obs_abs - 1e-15:
            count += 1
    p = count / n_comb
    return observed, float(p), n_comb, "exact"


def monte_carlo_mean_diff_permutation_pvalue(
    x: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    n_permutations: int,
) -> Tuple[float, float, int, str]:
    """Two-sided Monte Carlo permutation p-value for |mean difference|."""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    n_x = x.size
    pooled = np.concatenate([x, y])
    observed = float(np.mean(x) - np.mean(y))
    obs_abs = abs(observed)
    count = 0
    for _ in range(n_permutations):
        perm = rng.permutation(pooled)
        g1 = perm[:n_x]
        g2 = perm[n_x:]
        if abs(float(np.mean(g1) - np.mean(g2))) >= obs_abs - 1e-15:
            count += 1
    # Add-one continuity style: (count + 1) / (n + 1) is common; report raw
    # Monte Carlo proportion and label clearly.
    p = (count + 1) / (n_permutations + 1)
    return observed, float(p), n_permutations, "monte_carlo"


def pairwise_mean_diff_permutation(
    x: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    n_permutations: int,
) -> Tuple[float, float, int, str]:
    """Prefer exact enumeration when feasible; else Monte Carlo."""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    n_comb = n_combinations(x.size + y.size, x.size)
    if n_comb <= EXACT_PERM_MAX_COMBINATIONS:
        return exact_mean_diff_permutation_pvalue(x, y)
    return monte_carlo_mean_diff_permutation_pvalue(x, y, rng, n_permutations)


def omnibus_anova_f_statistic(groups: Sequence[np.ndarray]) -> float:
    """Standard one-way ANOVA F statistic (equal-variance formula)."""
    arrays = [np.asarray(g, dtype=float).ravel() for g in groups]
    if any(a.size < 1 for a in arrays):
        raise ValueError("Omnibus F requires non-empty groups.")
    all_data = np.concatenate(arrays)
    grand = float(np.mean(all_data))
    k = len(arrays)
    n = all_data.size
    ss_between = sum(a.size * (float(np.mean(a)) - grand) ** 2 for a in arrays)
    ss_within = sum(float(np.sum((a - np.mean(a)) ** 2)) for a in arrays)
    df_b = k - 1
    df_w = n - k
    if df_w <= 0 or ss_within == 0.0:
        if ss_between == 0.0:
            return 0.0
        raise ValueError("Omnibus F undefined: within-group SS is zero with nonzero between SS.")
    ms_b = ss_between / df_b
    ms_w = ss_within / df_w
    return float(ms_b / ms_w)


def omnibus_permutation_anova(
    groups: Mapping[str, np.ndarray],
    rng: np.random.Generator,
    n_permutations: int,
) -> Dict[str, Any]:
    """Omnibus permutation test using the standard ANOVA F statistic."""
    names = list(groups.keys())
    arrays = [np.asarray(groups[n], dtype=float).ravel() for n in names]
    sizes = [a.size for a in arrays]
    pooled = np.concatenate(arrays)
    observed_f = omnibus_anova_f_statistic(arrays)
    count = 0
    for _ in range(n_permutations):
        perm = rng.permutation(pooled)
        start = 0
        shuffled: List[np.ndarray] = []
        for sz in sizes:
            shuffled.append(perm[start : start + sz])
            start += sz
        if omnibus_anova_f_statistic(shuffled) >= observed_f - 1e-15:
            count += 1
    p = (count + 1) / (n_permutations + 1)
    return {
        "statistic_name": "anova_F",
        "observed_statistic": observed_f,
        "pvalue": float(p),
        "n_permutations": n_permutations,
        "methods": names,
        "n_per_method": {n: int(sz) for n, sz in zip(names, sizes)},
    }


# ---------------------------------------------------------------------------
# Data loading / aggregation
# ---------------------------------------------------------------------------

@dataclass
class MethodData:
    method: str
    target_level: np.ndarray  # shape (n_seeds, n_targets)
    source_path: Path


def method_name_from_stem(stem: str) -> str:
    """Map ``concatenated_results_<TAG>`` stem to a display method name."""
    prefix = "concatenated_results_"
    if not stem.startswith(prefix):
        raise ValueError(
            f"Expected filename stem starting with '{prefix}', got '{stem}'."
        )
    tag = stem[len(prefix) :].lower()
    if tag not in METHOD_FILE_MAP:
        raise ValueError(
            f"Unknown method tag '{tag}' in '{stem}'. "
            f"Known tags: {sorted(METHOD_FILE_MAP)}."
        )
    return METHOD_FILE_MAP[tag]


def load_method_npy(path: Path, n_targets: int) -> MethodData:
    arr = np.load(path)
    arr = np.asarray(arr, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError(f"Empty array in {path}.")
    if arr.size % n_targets != 0:
        raise ValueError(
            f"{path}: length {arr.size} is not divisible by n_targets={n_targets}. "
            "Refusing to invent seed/target axes."
        )
    n_seeds = arr.size // n_targets
    reshaped = arr.reshape(n_seeds, n_targets)
    method = method_name_from_stem(path.stem)
    return MethodData(method=method, target_level=reshaped, source_path=path)


def load_directory(input_dir: Path, n_targets: int) -> Dict[str, MethodData]:
    paths = sorted(input_dir.glob("concatenated_results_*.npy"))
    if not paths:
        raise FileNotFoundError(
            f"No concatenated_results_*.npy files found under {input_dir}."
        )
    loaded: Dict[str, MethodData] = {}
    for path in paths:
        md = load_method_npy(path, n_targets=n_targets)
        if md.method in loaded:
            raise ValueError(
                f"Duplicate method '{md.method}' from {loaded[md.method].source_path} "
                f"and {path}."
            )
        loaded[md.method] = md
    return loaded


def load_single_file(path: Path, n_targets: int) -> Dict[str, MethodData]:
    """Load a single structured file; raise if layout is ambiguous."""
    suffix = path.suffix.lower()
    if suffix == ".npy":
        md = load_method_npy(path, n_targets)
        return {md.method: md}
    if suffix == ".npz":
        data = np.load(path)
        if isinstance(data, np.lib.npyio.NpzFile):
            loaded: Dict[str, MethodData] = {}
            for key in data.files:
                arr = np.asarray(data[key], dtype=float)
                if arr.ndim == 1:
                    if arr.size % n_targets != 0:
                        raise ValueError(
                            f"NPZ key '{key}' length {arr.size} not divisible by "
                            f"n_targets={n_targets}."
                        )
                    reshaped = arr.reshape(arr.size // n_targets, n_targets)
                elif arr.ndim == 2:
                    if arr.shape[1] != n_targets and arr.shape[0] != n_targets:
                        raise ValueError(
                            f"NPZ key '{key}' shape {arr.shape} does not match "
                            f"n_targets={n_targets} on either axis."
                        )
                    reshaped = arr if arr.shape[1] == n_targets else arr.T
                else:
                    raise ValueError(
                        f"NPZ key '{key}' has ndim={arr.ndim}; expected 1 or 2."
                    )
                method = METHOD_FILE_MAP.get(key.lower(), key)
                loaded[method] = MethodData(method, reshaped, path)
            return loaded
        raise ValueError(f"Unexpected NPZ contents in {path}.")
    if suffix == ".csv":
        df = pd.read_csv(path)
        required = {"method", "seed", "distance"}
        if not required.issubset(df.columns):
            raise ValueError(
                f"CSV {path} must contain columns {sorted(required)}; "
                f"got {list(df.columns)}. Refusing to guess."
            )
        return _methods_from_long_df(df, path, n_targets)
    if suffix == ".json":
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        if not isinstance(obj, dict):
            raise ValueError(f"JSON {path} must be an object mapping method -> arrays.")
        loaded = {}
        for key, values in obj.items():
            arr = np.asarray(values, dtype=float)
            if arr.ndim == 1:
                if arr.size % n_targets != 0:
                    raise ValueError(
                        f"JSON key '{key}' length {arr.size} not divisible by "
                        f"n_targets={n_targets}."
                    )
                reshaped = arr.reshape(arr.size // n_targets, n_targets)
            elif arr.ndim == 2 and arr.shape[1] == n_targets:
                reshaped = arr
            else:
                raise ValueError(
                    f"JSON key '{key}' has unsupported shape {arr.shape}."
                )
            method = METHOD_FILE_MAP.get(str(key).lower(), str(key))
            loaded[method] = MethodData(method, reshaped, path)
        return loaded
    raise ValueError(f"Unsupported input format: {path.suffix} ({path}).")


def _methods_from_long_df(
    df: pd.DataFrame, path: Path, n_targets: int
) -> Dict[str, MethodData]:
    loaded: Dict[str, MethodData] = {}
    for method, g in df.groupby("method"):
        seeds = sorted(g["seed"].unique())
        rows = []
        for seed in seeds:
            vals = g.loc[g["seed"] == seed, "distance"].to_numpy(dtype=float)
            if vals.size != n_targets:
                raise ValueError(
                    f"{path}: method={method} seed={seed} has {vals.size} distances, "
                    f"expected n_targets={n_targets}."
                )
            rows.append(vals)
        loaded[str(method)] = MethodData(
            method=str(method),
            target_level=np.vstack(rows),
            source_path=path,
        )
    return loaded


def load_input(input_path: Path, n_targets: int) -> Dict[str, MethodData]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    if input_path.is_dir():
        return load_directory(input_path, n_targets)
    return load_single_file(input_path, n_targets)


def validate_and_report(
    methods: Mapping[str, MethodData],
    aggregate: str,
    unit: str = "seed",
) -> Dict[str, Any]:
    if unit not in {"seed", "episode"}:
        raise ValueError(f"unit must be 'seed' or 'episode'; got {unit!r}.")
    report: Dict[str, Any] = {
        "methods": [],
        "aggregation": aggregate if unit == "seed" else "none (episode-level)",
        "unit_of_analysis": unit,
        "pseudoreplication_avoided": unit == "seed",
        "notes": [],
        "warnings": [],
    }
    if unit == "seed":
        report["notes"].extend([PSEUDOREP_NOTE, SMALL_N_WARNING])
    else:
        report["notes"].append(EPISODE_UNIT_WARNING)
        report["warnings"].append(EPISODE_UNIT_WARNING)
        print(EPISODE_UNIT_WARNING, file=sys.stderr)

    for name in order_methods(list(methods.keys())):
        md = methods[name]
        n_seeds, n_targets = md.target_level.shape
        n_nan = int(np.isnan(md.target_level).sum())
        n_dup_rows = int(
            md.target_level.shape[0] - np.unique(md.target_level, axis=0).shape[0]
        )
        expected = EXPECTED_N_SEEDS.get(name)
        entry = {
            "method": name,
            "n_seeds": n_seeds,
            "n_targets_per_seed": n_targets,
            "n_observations_for_tests": (
                n_seeds if unit == "seed" else int(n_seeds * n_targets)
            ),
            "n_missing": n_nan,
            "n_duplicate_seed_rows": n_dup_rows,
            "source": str(md.source_path),
            "expected_n_seeds": expected,
        }
        if expected is not None and n_seeds != expected:
            msg = (
                f"WARNING: method '{name}' has n_seeds={n_seeds}, "
                f"expected {expected}."
            )
            print(msg, file=sys.stderr)
            report["warnings"].append(msg)
            entry["seed_count_ok"] = False
        else:
            entry["seed_count_ok"] = True if expected is not None else None
        if n_nan:
            raise ValueError(f"Missing values in method '{name}': {n_nan} NaNs.")
        report["methods"].append(entry)
        print(
            f"[data] {name}: n_seeds={n_seeds}, n_targets={n_targets}, "
            f"n_obs_tests={entry['n_observations_for_tests']}, "
            f"missing={n_nan}, duplicate_seed_rows={n_dup_rows}"
        )
    if unit == "seed":
        print(f"[data] aggregation for primary tests: {aggregate} across targets per seed")
        print(f"[data] {PSEUDOREP_NOTE}")
    else:
        print(
            "[data] unit=episode: each target evaluation is one observation "
            "(no within-seed aggregation)"
        )
    return report


def aggregate_seed_level(
    methods: Mapping[str, MethodData],
    aggregate: str,
) -> pd.DataFrame:
    if aggregate not in {"mean", "median"}:
        raise ValueError(f"Unsupported aggregate '{aggregate}'; use mean or median.")
    rows: List[Dict[str, Any]] = []
    for name in order_methods(list(methods.keys())):
        md = methods[name]
        for seed_idx in range(md.target_level.shape[0]):
            vals = md.target_level[seed_idx]
            seed_mean = float(np.mean(vals))
            seed_median = float(np.median(vals))
            primary = seed_mean if aggregate == "mean" else seed_median
            rows.append(
                {
                    "method": name,
                    "seed": seed_idx,
                    "target": -1,
                    "seed_mean_distance": seed_mean,
                    "seed_median_distance": seed_median,
                    "seed_aggregate": primary,
                    "n_targets": int(vals.size),
                    "aggregation": aggregate,
                    "unit": "seed",
                }
            )
    return pd.DataFrame(rows)


def flatten_episode_level(methods: Mapping[str, MethodData]) -> pd.DataFrame:
    """One row per target evaluation (boxplot-style pooling; optional / secondary)."""
    rows: List[Dict[str, Any]] = []
    for name in order_methods(list(methods.keys())):
        md = methods[name]
        n_seeds, n_targets = md.target_level.shape
        for seed_idx in range(n_seeds):
            for target_idx in range(n_targets):
                dist = float(md.target_level[seed_idx, target_idx])
                rows.append(
                    {
                        "method": name,
                        "seed": seed_idx,
                        "target": target_idx,
                        "seed_mean_distance": dist,
                        "seed_median_distance": dist,
                        "seed_aggregate": dist,
                        "n_targets": 1,
                        "aggregation": "none_episode",
                        "unit": "episode",
                    }
                )
    return pd.DataFrame(rows)


def build_analysis_table(
    methods: Mapping[str, MethodData],
    aggregate: str,
    unit: str,
) -> pd.DataFrame:
    if unit == "seed":
        return aggregate_seed_level(methods, aggregate=aggregate)
    if unit == "episode":
        return flatten_episode_level(methods)
    raise ValueError(f"unit must be 'seed' or 'episode'; got {unit!r}.")


def order_methods(names: Iterable[str]) -> List[str]:
    preferred = [m for m in PREFERRED_METHOD_ORDER if m in names]
    extras = sorted(set(names) - set(preferred))
    return preferred + extras


def seed_groups(
    aggregates: pd.DataFrame, value_col: str = "seed_aggregate"
) -> Dict[str, np.ndarray]:
    groups: Dict[str, np.ndarray] = {}
    for method in order_methods(aggregates["method"].unique()):
        groups[method] = aggregates.loc[
            aggregates["method"] == method, value_col
        ].to_numpy(dtype=float)
    return groups


# ---------------------------------------------------------------------------
# Statistical procedures (all operate on seed-level arrays only)
# ---------------------------------------------------------------------------

def assert_seed_level(groups: Mapping[str, np.ndarray], aggregates: pd.DataFrame) -> None:
    """Hard check against pseudoreplication in primary (seed-unit) tests."""
    for method, vals in groups.items():
        n_rows = int((aggregates["method"] == method).sum())
        if vals.size != n_rows:
            raise AssertionError(
                f"Pseudoreplication check failed for {method}: "
                f"group size {vals.size} != aggregate rows {n_rows}."
            )
        n_targets = int(
            aggregates.loc[aggregates["method"] == method, "n_targets"].iloc[0]
        )
        if vals.size == n_rows * n_targets and n_targets > 1:
            raise AssertionError(
                f"Refusing primary seed-level test on pooled targets for {method}: "
                f"len={vals.size}, n_seeds={n_rows}, n_targets={n_targets}."
            )


def assert_episode_level(
    groups: Mapping[str, np.ndarray],
    aggregates: pd.DataFrame,
    methods: Mapping[str, MethodData],
) -> None:
    """Check episode-unit tables match flattened target-level arrays."""
    for method, vals in groups.items():
        n_rows = int((aggregates["method"] == method).sum())
        if vals.size != n_rows:
            raise AssertionError(
                f"Episode-level size mismatch for {method}: "
                f"group size {vals.size} != table rows {n_rows}."
            )
        expected = int(np.prod(methods[method].target_level.shape))
        if vals.size != expected:
            raise AssertionError(
                f"Episode-level count for {method} is {vals.size}, "
                f"expected n_seeds*n_targets={expected}."
            )


def run_welch_anova(groups: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    ordered = order_methods(groups.keys())
    data = [groups[m] for m in ordered]
    res = anova_oneway(data, use_var="unequal", welch_correction=True)
    return {
        "test": "Welch one-way ANOVA",
        "statistic": float(res.statistic),
        "df_num": float(res.df_num),
        "df_denom": float(res.df_denom),
        "pvalue": float(res.pvalue),
        "n_groups": len(ordered),
        "n_per_group": {m: int(groups[m].size) for m in ordered},
        "methods": ordered,
        "use_var": "unequal",
    }


def welch_ttest_detail(x: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    res = stats.ttest_ind(x, y, equal_var=False, alternative="two-sided")
    # Welch-Satterthwaite df
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    nx, ny = x.size, y.size
    numer = (vx / nx + vy / ny) ** 2
    denom = (vx / nx) ** 2 / (nx - 1) + (vy / ny) ** 2 / (ny - 1)
    df = float(numer / denom) if denom > 0 else float("nan")
    mean_x, mean_y = float(np.mean(x)), float(np.mean(y))
    diff = mean_x - mean_y
    se = math.sqrt(vx / nx + vy / ny)
    tcrit = float(stats.t.ppf(1.0 - 0.025, df)) if np.isfinite(df) else float("nan")
    ci_lo = diff - tcrit * se
    ci_hi = diff + tcrit * se
    return {
        "mean_x": mean_x,
        "mean_y": mean_y,
        "std_x": float(np.std(x, ddof=1)),
        "std_y": float(np.std(y, ddof=1)),
        "mean_difference": diff,
        "t_statistic": float(res.statistic),
        "df": df,
        "pvalue": float(res.pvalue),
        "ci95_mean_diff_low": float(ci_lo),
        "ci95_mean_diff_high": float(ci_hi),
        "n_x": int(nx),
        "n_y": int(ny),
    }


def _holm_family_label(method_b: str) -> str:
    if method_b in HOLM_FAMILY_BASELINES:
        return "holm_baselines"
    return "outside_holm_family"


def pairwise_welch_vs_reference(
    groups: Mapping[str, np.ndarray],
    reference: str,
    rng: np.random.Generator,
    n_boot: int,
    all_pairwise: bool = False,
) -> pd.DataFrame:
    if reference not in groups:
        raise KeyError(f"Reference method '{reference}' not found in {list(groups)}.")
    comparisons: List[Tuple[str, str]] = []
    others = [m for m in order_methods(groups.keys()) if m != reference]
    for other in others:
        comparisons.append((reference, other))
    if all_pairwise:
        methods = order_methods(groups.keys())
        for i, a in enumerate(methods):
            for b in methods[i + 1 :]:
                if (a, b) not in comparisons and (b, a) not in comparisons:
                    comparisons.append((a, b))

    rows: List[Dict[str, Any]] = []
    raw_p: List[float] = []
    holm_mask: List[bool] = []
    for a, b in comparisons:
        detail = welch_ttest_detail(groups[a], groups[b])
        g = hedges_g(groups[a], groups[b])
        g_lo, g_hi = bootstrap_hedges_g_ci(groups[a], groups[b], rng, n_boot=n_boot)
        in_vs_ref = a == reference and b in others
        in_holm = in_vs_ref and b in HOLM_FAMILY_BASELINES
        if in_vs_ref and in_holm:
            family = "primary_vs_reference"
        elif in_vs_ref:
            family = "reference_vs_oracle"
        else:
            family = "all_pairwise"
        row = {
            "method_a": a,
            "method_b": b,
            "family": family,
            "holm_family": _holm_family_label(b) if in_vs_ref else "outside_holm_family",
            "mean_a": detail["mean_x"],
            "mean_b": detail["mean_y"],
            "std_a": detail["std_x"],
            "std_b": detail["std_y"],
            "mean_difference_a_minus_b": detail["mean_difference"],
            "welch_t": detail["t_statistic"],
            "welch_df": detail["df"],
            "pvalue_raw": detail["pvalue"],
            "hedges_g_pooled_sd": g,
            "hedges_g_note": (
                "Hedges' g with pooled SD and small-sample correction; "
                "does not remove heteroscedasticity."
            ),
            "hedges_g_boot_ci95_low": g_lo,
            "hedges_g_boot_ci95_high": g_hi,
            "ci95_mean_diff_low": detail["ci95_mean_diff_low"],
            "ci95_mean_diff_high": detail["ci95_mean_diff_high"],
            "n_a": detail["n_x"],
            "n_b": detail["n_y"],
        }
        rows.append(row)
        raw_p.append(detail["pvalue"])
        holm_mask.append(in_holm)

    # Holm only on RF-DROPO vs UDR / BayesSim / NPDR (m=3).
    holm_idx = [i for i, m in enumerate(holm_mask) if m]
    holm_p = [raw_p[i] for i in holm_idx]
    holm_adj = holm_adjust(holm_p)
    adj_map = {holm_idx[j]: holm_adj[j] for j in range(len(holm_idx))}

    for i, row in enumerate(rows):
        if i in adj_map:
            row["pvalue_holm"] = float(adj_map[i])
            row["reject_holm_0.05"] = bool(adj_map[i] < 0.05)
            row["holm_note"] = (
                "Holm family: RF-DROPO vs UDR, BayesSim, NPDR (m=3)."
            )
        else:
            row["pvalue_holm"] = float("nan")
            row["reject_holm_0.05"] = False
            if row["family"] == "reference_vs_oracle":
                row["holm_note"] = (
                    "Target/oracle comparison excluded from Holm family; raw p-value only."
                )
            else:
                row["holm_note"] = "Not in Holm baseline family."
    return pd.DataFrame(rows)


def pairwise_permutation_vs_reference(
    groups: Mapping[str, np.ndarray],
    reference: str,
    rng: np.random.Generator,
    n_permutations: int,
) -> pd.DataFrame:
    if reference not in groups:
        raise KeyError(f"Reference method '{reference}' not found.")
    others = [m for m in order_methods(groups.keys()) if m != reference]
    rows: List[Dict[str, Any]] = []
    raw_p: List[float] = []
    holm_mask: List[bool] = []
    for other in others:
        obs, p, n_used, method = pairwise_mean_diff_permutation(
            groups[reference], groups[other], rng, n_permutations
        )
        in_holm = other in HOLM_FAMILY_BASELINES
        rows.append(
            {
                "method_a": reference,
                "method_b": other,
                "observed_mean_difference_a_minus_b": obs,
                "pvalue_raw": p,
                "permutation_method": method,
                "n_permutations_or_combinations": n_used,
                "holm_family": _holm_family_label(other),
            }
        )
        raw_p.append(p)
        holm_mask.append(in_holm)
    holm_idx = [i for i, m in enumerate(holm_mask) if m]
    holm_adj = holm_adjust([raw_p[i] for i in holm_idx])
    adj_map = {holm_idx[j]: holm_adj[j] for j in range(len(holm_idx))}
    for i, row in enumerate(rows):
        if i in adj_map:
            row["pvalue_holm"] = float(adj_map[i])
            row["reject_holm_0.05"] = bool(adj_map[i] < 0.05)
            row["holm_note"] = "Holm family: RF-DROPO vs UDR, BayesSim, NPDR (m=3)."
        else:
            row["pvalue_holm"] = float("nan")
            row["reject_holm_0.05"] = False
            row["holm_note"] = (
                "Target/oracle comparison excluded from Holm family; raw p-value only."
            )
    return pd.DataFrame(rows)


def run_kruskal(groups: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    ordered = order_methods(groups.keys())
    data = [groups[m] for m in ordered]
    stat, p = stats.kruskal(*data)
    return {
        "test": "Kruskal-Wallis",
        "statistic": float(stat),
        "pvalue": float(p),
        "n_groups": len(ordered),
        "n_per_group": {m: int(groups[m].size) for m in ordered},
        "methods": ordered,
        "note": (
            "Non-parametric omnibus test of stochastic dominance across groups; "
            "not a direct test of equality of means."
        ),
    }


def pairwise_mannwhitney_vs_reference(
    groups: Mapping[str, np.ndarray],
    reference: str,
) -> pd.DataFrame:
    if reference not in groups:
        raise KeyError(f"Reference method '{reference}' not found.")
    others = [m for m in order_methods(groups.keys()) if m != reference]
    rows: List[Dict[str, Any]] = []
    raw_p: List[float] = []
    holm_mask: List[bool] = []
    # Exact MW enumeration is infeasible for large episode-level samples.
    exact_mw_max_n = 25
    for other in others:
        x = groups[reference]
        y = groups[other]
        if x.size <= exact_mw_max_n and y.size <= exact_mw_max_n:
            method_used = "exact"
            try:
                res = stats.mannwhitneyu(
                    x, y, alternative="two-sided", method="exact"
                )
            except ValueError as exc:
                warnings.warn(
                    f"Exact Mann-Whitney unavailable for {reference} vs {other} "
                    f"({exc}); using asymptotic method."
                )
                res = stats.mannwhitneyu(
                    x, y, alternative="two-sided", method="asymptotic"
                )
                method_used = "asymptotic"
        else:
            method_used = "asymptotic"
            print(
                f"[mannwhitney] {reference} vs {other}: n=({x.size},{y.size}) > "
                f"{exact_mw_max_n}; using asymptotic p-value (exact enumeration "
                "not feasible).",
                file=sys.stderr,
            )
            res = stats.mannwhitneyu(
                x, y, alternative="two-sided", method="asymptotic"
            )
        delta = cliffs_delta(x, y)
        in_holm = other in HOLM_FAMILY_BASELINES
        rows.append(
            {
                "method_a": reference,
                "method_b": other,
                "U_statistic": float(res.statistic),
                "pvalue_raw": float(res.pvalue),
                "mannwhitney_method": method_used,
                "cliffs_delta": delta,
                "cliffs_delta_magnitude": cliffs_delta_label(delta),
                "holm_family": _holm_family_label(other),
                "interpretation_note": (
                    "Mann-Whitney U assesses relative stochastic ordering "
                    "(P(A>B) vs P(A<B)), not equality of means or medians."
                ),
            }
        )
        raw_p.append(float(res.pvalue))
        holm_mask.append(in_holm)
    holm_idx = [i for i, m in enumerate(holm_mask) if m]
    holm_adj = holm_adjust([raw_p[i] for i in holm_idx])
    adj_map = {holm_idx[j]: holm_adj[j] for j in range(len(holm_idx))}
    for i, row in enumerate(rows):
        if i in adj_map:
            row["pvalue_holm"] = float(adj_map[i])
            row["reject_holm_0.05"] = bool(adj_map[i] < 0.05)
            row["holm_note"] = "Holm family: RF-DROPO vs UDR, BayesSim, NPDR (m=3)."
        else:
            row["pvalue_holm"] = float("nan")
            row["reject_holm_0.05"] = False
            row["holm_note"] = (
                "Target/oracle comparison excluded from Holm family; raw p-value only."
            )
    return pd.DataFrame(rows)


def descriptive_statistics(groups: Mapping[str, np.ndarray]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for method in order_methods(groups.keys()):
        vals = groups[method]
        if vals.size >= 3:
            shapiro_stat, shapiro_p = stats.shapiro(vals)
        else:
            shapiro_stat, shapiro_p = float("nan"), float("nan")
        rows.append(
            {
                "method": method,
                "n": int(vals.size),
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if vals.size > 1 else float("nan"),
                "median": float(np.median(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "skewness": float(stats.skew(vals, bias=False)) if vals.size > 2 else float("nan"),
                "shapiro_wilk_statistic": float(shapiro_stat),
                "shapiro_wilk_pvalue": float(shapiro_p),
            }
        )
    return pd.DataFrame(rows)


def variance_diagnostics(groups: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    ordered = order_methods(groups.keys())
    data = [groups[m] for m in ordered]
    lev_stat, lev_p = stats.levene(*data, center="median")  # Brown-Forsythe
    lev_mean_stat, lev_mean_p = stats.levene(*data, center="mean")
    return {
        "brown_forsythe": {
            "statistic": float(lev_stat),
            "pvalue": float(lev_p),
            "center": "median",
            "methods": ordered,
        },
        "levene_mean": {
            "statistic": float(lev_mean_stat),
            "pvalue": float(lev_mean_p),
            "center": "mean",
            "methods": ordered,
        },
        "note": (
            "Variance diagnostics are reported for transparency only. "
            "They are not used to switch from Welch to Student's t-test."
        ),
    }


# ---------------------------------------------------------------------------
# Plotting / reporting
# ---------------------------------------------------------------------------

# Match boxplot_trunkreach.py typography.
PLOT_FONTSIZE_LABEL = 55
PLOT_FONTSIZE_TICKS = 45
PLOT_FONTSIZE_LEGEND = 30
PLOT_FIGSIZE = (19, 7.5)


def holm_welch_stars(p_holm: float) -> str:
    """Significance stars from a Holm-adjusted p-value (primary Welch family)."""
    if not np.isfinite(p_holm):
        raise ValueError(f"Holm p-value must be finite; got {p_holm}.")
    if p_holm < 0.001:
        return "***"
    if p_holm < 0.01:
        return "**"
    if p_holm < 0.05:
        return "*"
    return ""


def _annotate_holm_stars(
    ax: plt.Axes,
    order: Sequence[str],
    means: Mapping[str, float],
    sds: Mapping[str, float],
    y_vals: np.ndarray,
    log_y: bool,
    pairwise_welch: pd.DataFrame,
    reference: str,
) -> None:
    """Draw Holm-Welch significance brackets (baselines only; never Target)."""
    if reference not in order:
        raise KeyError(
            f"Reference '{reference}' not in plot order {list(order)}; "
            "cannot place Holm-Welch stars."
        )
    primary = pairwise_welch[
        (pairwise_welch["family"] == "primary_vs_reference")
        & (pairwise_welch["method_a"] == reference)
        & (pairwise_welch["method_b"].isin(HOLM_FAMILY_BASELINES))
    ].copy()
    primary["_order"] = primary["method_b"].map({m: i for i, m in enumerate(order)})
    primary = primary.sort_values("_order")

    y_span = float(np.ptp(y_vals)) if y_vals.size else 1.0
    if y_span == 0.0:
        y_span = 1.0
    y_top = max(means[m] + sds[m] for m in order)
    ref_i = list(order).index(reference)
    level = 0
    for _, row in primary.iterrows():
        other = str(row["method_b"])
        if other not in order:
            raise KeyError(
                f"Holm baseline '{other}' missing from plot methods {list(order)}."
            )
        stars = holm_welch_stars(float(row["pvalue_holm"]))
        if not stars:
            continue
        other_i = list(order).index(other)
        x1, x2 = sorted((ref_i, other_i))
        if log_y:
            y = y_top * (1.25 ** (level + 1))
            ax.plot([x1, x1, x2, x2], [y, y * 1.08, y * 1.08, y], lw=1.2, c="black")
            ax.text(
                (x1 + x2) / 2.0,
                y * 1.08,
                stars,
                ha="center",
                va="bottom",
                fontsize=PLOT_FONTSIZE_LEGEND,
                color="black",
            )
        else:
            y = y_top + y_span * (0.14 + 0.14 * level)
            h = 0.02 * y_span
            ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.2, c="black")
            ax.text(
                (x1 + x2) / 2.0,
                y + h,
                stars,
                ha="center",
                va="bottom",
                fontsize=PLOT_FONTSIZE_LEGEND,
                color="black",
            )
        level += 1


def plot_seed_level(
    aggregates: pd.DataFrame,
    output_path: Path,
    ylabel: str = "Goal Distance (mm)",
    log_y: bool = False,
    pairwise_welch: Optional[pd.DataFrame] = None,
    reference: str = "RF-DROPO",
    figsize: Optional[Tuple[float, float]] = None,
) -> None:
    """Seed-level strip plot: one point per policy, black diamond = mean ± SD.

    Optional stars annotate only primary Holm-corrected Welch comparisons
    (RF-DROPO vs UDR / BayesSim / NPDR). Target is never bracketed.
    Typography matches ``boxplot_trunkreach.py``.
    """
    df = aggregates.copy()
    order = order_methods(df["method"].unique())
    palette = {m: PALETTE.get(m, "#333333") for m in order}

    sns.set(font_scale=1.0)
    fig, ax = plt.subplots(figsize=figsize or PLOT_FIGSIZE)
    sns.stripplot(
        data=df,
        x="method",
        y="seed_aggregate",
        order=order,
        hue="method",
        palette=palette,
        legend=False,
        size=14,
        jitter=0.15,
        ax=ax,
        linewidth=0.8,
        edgecolor="black",
    )
    y_vals = df["seed_aggregate"].to_numpy(dtype=float)
    if log_y:
        label_factor = 1.22
    else:
        y_span = float(np.ptp(y_vals)) if y_vals.size else 1.0
        if y_span == 0.0:
            y_span = 1.0
        label_offset = 0.10 * y_span

    means: Dict[str, float] = {}
    sds: Dict[str, float] = {}
    for i, method in enumerate(order):
        vals = df.loc[df["method"] == method, "seed_aggregate"].to_numpy()
        mean = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
        means[method] = mean
        sds[method] = sd
        ax.errorbar(
            i,
            mean,
            yerr=sd,
            fmt="D",
            color="black",
            markersize=12,
            capsize=8,
            elinewidth=2.0,
            zorder=5,
        )
        if log_y:
            y_above = mean * label_factor
            y_below = mean / label_factor
            if np.any(vals >= mean * (label_factor / 1.05)):
                y_text = y_below
                va = "top"
            else:
                y_text = y_above
                va = "bottom"
        else:
            y_above = mean + sd + label_offset
            y_below = mean - sd - label_offset
            collide = np.any(vals >= y_above - 0.5 * label_offset)
            if collide:
                y_text = y_below
                va = "top"
            else:
                y_text = y_above
                va = "bottom"
        ax.text(
            i,
            y_text,
            f"{mean:.2f}",
            ha="center",
            va=va,
            fontsize=PLOT_FONTSIZE_LEGEND,
            color="black",
            zorder=6,
        )

    if pairwise_welch is not None:
        _annotate_holm_stars(
            ax, order, means, sds, y_vals, log_y, pairwise_welch, reference
        )

    ax.set_xlabel("")
    ylabel_kwargs = {"fontsize": PLOT_FONTSIZE_LABEL - 10}
    if "\n" in ylabel:
        ylabel_kwargs["multialignment"] = "center"
    ax.set_ylabel(ylabel, **ylabel_kwargs)
    ax.set_title("")
    ax.tick_params(axis="y", labelsize=PLOT_FONTSIZE_TICKS)
    ax.tick_params(axis="x", labelsize=PLOT_FONTSIZE_LABEL)
    if log_y:
        ax.set_yscale("log")
    fig.tight_layout()
    if "\n" in ylabel:
        fig.subplots_adjust(left=0.20)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_seed_level_boxplot(
    aggregates: pd.DataFrame,
    output_path: Path,
    ylabel: str = "Goal Distance (mm)",
    log_y: bool = False,
    pairwise_welch: Optional[pd.DataFrame] = None,
    reference: str = "RF-DROPO",
    annotate_median: bool = True,
    show_fliers: bool = False,
    figsize: Optional[Tuple[float, float]] = None,
) -> None:
    """Boxplot of analysis-unit values (seed aggregates or episodes).

    Same Material palette / typography as ``boxplot_trunkreach.py``. The box
    horizontal line is the median of the analysis-unit observations.
    """
    df = aggregates.copy()
    order = order_methods(df["method"].unique())
    palette = {m: PALETTE.get(m, "#333333") for m in order}

    sns.set(font_scale=1.0)
    fig, ax = plt.subplots(figsize=figsize or PLOT_FIGSIZE)
    sns.boxplot(
        data=df,
        x="method",
        y="seed_aggregate",
        order=order,
        palette=palette,
        fliersize=8 if show_fliers else 0,
        width=0.6,
        ax=ax,
    )

    y_vals = df["seed_aggregate"].to_numpy(dtype=float)
    y_span = float(np.ptp(y_vals)) if y_vals.size else 1.0
    if y_span == 0.0:
        y_span = 1.0
    means: Dict[str, float] = {}
    sds: Dict[str, float] = {}
    medians: Dict[str, float] = {}
    label_tops: List[float] = []
    for i, method in enumerate(order):
        vals = df.loc[df["method"] == method, "seed_aggregate"].to_numpy()
        means[method] = float(np.mean(vals))
        sds[method] = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
        med = float(np.median(vals))
        medians[method] = med
        if annotate_median:
            q1 = float(np.percentile(vals, 25))
            q3 = float(np.percentile(vals, 75))
            iqr = q3 - q1
            # Seaborn/matplotlib default whisker: last point within Q3 + 1.5*IQR.
            upper_fence = q3 + 1.5 * iqr
            upper_whisker = float(np.max(vals[vals <= upper_fence])) if np.any(
                vals <= upper_fence
            ) else float(np.max(vals))
            if log_y:
                y_text = upper_whisker * 1.22
            else:
                y_text = upper_whisker + 0.10 * y_span
            label_tops.append(y_text)
            ax.text(
                i,
                y_text,
                f"{med:.2f}",
                ha="center",
                va="bottom",
                fontsize=PLOT_FONTSIZE_LEGEND,
                color="black",
                zorder=6,
            )

    if pairwise_welch is not None:
        _annotate_holm_stars(
            ax, order, means, sds, y_vals, log_y, pairwise_welch, reference
        )

    ax.set_xlabel("")
    ylabel_kwargs = {"fontsize": PLOT_FONTSIZE_LABEL - 10}
    if "\n" in ylabel:
        ylabel_kwargs["multialignment"] = "center"
    ax.set_ylabel(ylabel, **ylabel_kwargs)
    ax.set_title("")
    ax.tick_params(axis="y", labelsize=PLOT_FONTSIZE_TICKS)
    ax.tick_params(axis="x", labelsize=PLOT_FONTSIZE_LABEL)
    if log_y:
        ax.set_yscale("log")
    # Expand top of axes so median labels stay inside the plot background.
    y0, y1 = ax.get_ylim()
    if label_tops:
        top_needed = max(label_tops)
        if log_y:
            y1 = max(y1, top_needed * 1.55)
        else:
            y1 = max(y1, top_needed + 0.18 * y_span)
        ax.set_ylim(y0, y1)
    fig.tight_layout()
    if "\n" in ylabel:
        fig.subplots_adjust(left=0.20)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def write_analysis_plots(
    aggregates: pd.DataFrame,
    output_dir: Path,
    plot_style: str,
    unit: str,
    ylabel: str,
    log_y: bool,
    pairwise_welch: Optional[pd.DataFrame],
    reference: str,
    plot_name_stem: Optional[str] = None,
    show_fliers: bool = False,
    figsize: Optional[Tuple[float, float]] = None,
) -> List[Path]:
    """Write strip and/or boxplot PDFs. ``plot_style`` in {strip, boxplot, both}."""
    if plot_style not in {"strip", "boxplot", "both"}:
        raise ValueError(
            f"plot_style must be strip|boxplot|both; got {plot_style!r}."
        )
    if plot_name_stem is None:
        plot_name_stem = (
            "trunkreach_episode_level"
            if unit == "episode"
            else "trunkreach_seed_level"
        )
    written: List[Path] = []
    stars = pairwise_welch
    if plot_style in {"strip", "both"}:
        path = output_dir / f"{plot_name_stem}_statistics.pdf"
        plot_seed_level(
            aggregates=aggregates,
            output_path=path,
            ylabel=ylabel,
            log_y=log_y,
            pairwise_welch=stars,
            reference=reference,
            figsize=figsize,
        )
        written.append(path)
    if plot_style in {"boxplot", "both"}:
        path = output_dir / f"{plot_name_stem}_boxplot.pdf"
        plot_seed_level_boxplot(
            aggregates=aggregates,
            output_path=path,
            ylabel=ylabel,
            log_y=log_y,
            pairwise_welch=stars,
            reference=reference,
            show_fliers=show_fliers,
            figsize=figsize,
        )
        written.append(path)
    return written


def _sig_phrase(significant: bool) -> str:
    return "revealed a significant" if significant else "did not reveal a significant"


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def build_summaries(
    data_report: Dict[str, Any],
    welch_anova: Dict[str, Any],
    pairwise_welch: pd.DataFrame,
    pairwise_perm: pd.DataFrame,
    kruskal: Dict[str, Any],
    pairwise_mw: pd.DataFrame,
    descriptives: pd.DataFrame,
    var_diag: Dict[str, Any],
    omnibus_perm: Dict[str, Any],
    reference: str,
    aggregate: str,
    metric: str,
    task_name: str = "TrunkReach",
    observation_note: Optional[str] = None,
) -> Tuple[str, str]:
    if observation_note is None:
        observation_note = (
            "For each method and seed, performance was averaged across the evaluation "
            f"targets ({aggregate}), resulting in five independent observations per method "
            "for Target, RF-DROPO, BayesSim, and NPDR, and ten for UDR."
        )
    anova_sig = welch_anova["pvalue"] < 0.05
    primary = pairwise_welch[pairwise_welch["family"] == "primary_vs_reference"].copy()
    oracle = pairwise_welch[pairwise_welch["family"] == "reference_vs_oracle"].copy()
    any_pair_sig = bool(primary["reject_holm_0.05"].any())
    any_perm_sig = bool(
        pairwise_perm.loc[
            pairwise_perm["method_b"].isin(HOLM_FAMILY_BASELINES), "reject_holm_0.05"
        ].any()
    )
    any_mw_sig = bool(
        pairwise_mw.loc[
            pairwise_mw["method_b"].isin(HOLM_FAMILY_BASELINES), "reject_holm_0.05"
        ].any()
    )

    # Descriptive ordering by mean
    desc_sorted = descriptives.sort_values("mean")
    mean_lines = ", ".join(
        f"{r.method}={r['mean']:.3f} (SD={r['std']:.3f}, n={int(r.n)})"
        for _, r in desc_sorted.iterrows()
    )

    pair_sentences = []
    for _, row in primary.iterrows():
        other = row["method_b"]
        rej = bool(row["reject_holm_0.05"])
        verb = "differed significantly from" if rej else "did not differ significantly from"
        pair_sentences.append(
            f"{reference} {verb} {other} "
            f"(mean diff={row['mean_difference_a_minus_b']:.3f} mm, "
            f"t({row['welch_df']:.2f})={row['welch_t']:.3f}, "
            f"p_raw={_fmt_p(row['pvalue_raw'])}, "
            f"p_Holm={_fmt_p(row['pvalue_holm'])}, "
            f"Hedges g={row['hedges_g_pooled_sd']:.3f})."
        )

    oracle_sentences = []
    for _, row in oracle.iterrows():
        oracle_sentences.append(
            f"{reference} vs {row['method_b']} (oracle; excluded from Holm family): "
            f"mean diff={row['mean_difference_a_minus_b']:.3f} mm, "
            f"t({row['welch_df']:.2f})={row['welch_t']:.3f}, "
            f"p_raw={_fmt_p(row['pvalue_raw'])}, "
            f"Hedges g={row['hedges_g_pooled_sd']:.3f}."
        )

    cons_block = ""
    if not any_pair_sig:
        ref_mean = float(descriptives.loc[descriptives["method"] == reference, "mean"].iloc[0])
        min_mean = float(descriptives["mean"].min())
        if abs(ref_mean - min_mean) <= 1e-9 or ref_mean <= min_mean + 1e-9:
            cons_block = (
                f"Although {reference} exhibits the lowest observed mean distance "
                "among the compared methods, the available five-seed evaluation does "
                "not provide evidence of a statistically significant difference after "
                "multiple-comparison correction. Failure to reject the null hypothesis "
                "should not be interpreted as evidence that the methods are equivalent, "
                "particularly given the limited sample size."
            )
        else:
            cons_block = (
                "Holm-corrected pairwise Welch tests did not identify a statistically "
                f"significant difference between {reference} and the compared methods "
                "at alpha=0.05. Failure to reject the null hypothesis should not be "
                "interpreted as evidence that the methods are equivalent, particularly "
                "given the limited sample size."
            )
    else:
        nonsig = primary.loc[~primary["reject_holm_0.05"], "method_b"].tolist()
        if nonsig:
            cons_block = (
                f"After Holm correction, {reference} differed significantly from some "
                f"but not all methods. Non-significant Welch comparisons remained for: "
                f"{', '.join(nonsig)}. Failure to reject the null for those comparisons "
                "should not be interpreted as evidence of equivalence, particularly "
                "given the limited sample size."
            )
        else:
            cons_block = (
                f"After Holm correction, {reference} differed significantly from every "
                "compared method in the primary Welch family."
            )

    power_caveat = (
        "Power and sample-size caveat: n=5 independent seeds per method "
        "(n=10 for UDR) provides limited statistical power; confidence intervals "
        "may be wide; non-significant results do not demonstrate equivalence; "
        "effect sizes and raw seed-level values should be interpreted alongside "
        "p-values."
    )

    txt = "\n".join(
        [
            f"{task_name} seed-level statistical analysis summary",
            "=====================================================",
            f"Metric label: {metric}",
            f"Aggregation: {aggregate} across evaluation targets within each policy seed",
            f"Reference method: {reference}",
            observation_note,
            PSEUDOREP_NOTE,
            SMALL_N_WARNING,
            "",
            "Data validation",
            "---------------",
            json.dumps(data_report, indent=2),
            "",
            "Descriptive statistics (seed aggregates)",
            "----------------------------------------",
            mean_lines,
            "",
            (
                f"Brown-Forsythe (Levene center=median): "
                f"F={var_diag['brown_forsythe']['statistic']:.4f}, "
                f"p={_fmt_p(var_diag['brown_forsythe']['pvalue'])}"
            ),
            var_diag["note"],
            "",
            "Welch one-way ANOVA",
            "-------------------",
            (
                f"F_W({welch_anova['df_num']:.3f}, {welch_anova['df_denom']:.3f}) = "
                f"{welch_anova['statistic']:.4f}, p = {_fmt_p(welch_anova['pvalue'])}"
            ),
            f"Groups (n): {welch_anova['n_per_group']}",
            f"Omnibus {'significant' if anova_sig else 'not significant'} at alpha=0.05.",
            "",
            (
                f"Pairwise Welch tests ({reference} vs UDR/BayesSim/NPDR), "
                "Holm-adjusted (m=3)"
            ),
            "----------------------------------------------------------------------",
            "\n".join(pair_sentences),
            "",
            "Oracle comparison (excluded from Holm family)",
            "---------------------------------------------",
            "\n".join(oracle_sentences) if oracle_sentences else "(none)",
            "",
            "Omnibus permutation ANOVA (secondary)",
            "-------------------------------------",
            (
                f"Observed F={omnibus_perm['observed_statistic']:.4f}, "
                f"p={_fmt_p(omnibus_perm['pvalue'])} "
                f"(Monte Carlo, n_permutations={omnibus_perm['n_permutations']})."
            ),
            "",
            "Pairwise exact/MC permutation tests (Holm on baselines m=3)",
            "----------------------------------------------------------",
            pairwise_perm.to_string(index=False),
            "",
            "Kruskal-Wallis",
            "--------------",
            f"H={kruskal['statistic']:.4f}, p={_fmt_p(kruskal['pvalue'])}",
            kruskal["note"],
            "",
            "Pairwise Mann-Whitney U + Cliff's delta (Holm on baselines m=3)",
            "--------------------------------------------------------------",
            pairwise_mw.to_string(index=False),
            "",
            "Conservative interpretation",
            "---------------------------",
            cons_block,
            "",
            power_caveat,
            "",
            "Qualitative agreement across analyses",
            "-------------------------------------",
            f"Welch omnibus significant: {anova_sig}",
            f"Any Holm-Welch pairwise significant (baselines m=3): {any_pair_sig}",
            f"Any Holm-permutation pairwise significant (baselines m=3): {any_perm_sig}",
            f"Kruskal-Wallis significant: {kruskal['pvalue'] < 0.05}",
            f"Any Holm-Mann-Whitney pairwise significant (baselines m=3): {any_mw_sig}",
            "",
        ]
    )

    pair_tex = " ".join(pair_sentences)
    oracle_tex = " ".join(oracle_sentences)
    tex = (
        r"Statistical comparisons were performed using the independently trained "
        r"policy seed as the unit of analysis. "
        + observation_note
        + " "
        f"Welch's one-way ANOVA {_sig_phrase(anova_sig)} method effect, "
        f"$F_W({welch_anova['df_num']:.2f},{welch_anova['df_denom']:.2f})="
        f"{welch_anova['statistic']:.3f}$, $p={_fmt_p(welch_anova['pvalue'])}$. "
        r"Holm correction was applied to the family of three baseline comparisons "
        r"(RF-DROPO vs UDR, BayesSim, and NPDR). "
        f"Holm-corrected pairwise Welch tests showed that {pair_tex} "
        + (oracle_tex + " " if oracle_tex else "")
        + f"A Kruskal--Wallis test yielded $H={kruskal['statistic']:.3f}$, "
        f"$p={_fmt_p(kruskal['pvalue'])}$. "
        + (cons_block + " " if cons_block else "")
        + power_caveat
        + " "
        + SMALL_N_WARNING
    )
    return txt, tex


def save_outputs(
    output_dir: Path,
    aggregates: pd.DataFrame,
    descriptives: pd.DataFrame,
    welch_anova: Dict[str, Any],
    pairwise_welch: pd.DataFrame,
    pairwise_perm: pd.DataFrame,
    kruskal: Dict[str, Any],
    pairwise_mw: pd.DataFrame,
    data_report: Dict[str, Any],
    var_diag: Dict[str, Any],
    omnibus_perm: Dict[str, Any],
    summary_txt: str,
    summary_tex: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    aggregates.drop(columns=["seed_aggregate"], errors="ignore").to_csv(
        output_dir / "seed_level_aggregates.csv", index=False
    )
    # Keep seed_aggregate in file actually — user asked for mean/median columns
    cols = [
        "method",
        "seed",
        "seed_mean_distance",
        "seed_median_distance",
        "n_targets",
        "aggregation",
    ]
    if "target" in aggregates.columns:
        cols.insert(2, "target")
    if "unit" in aggregates.columns:
        cols.append("unit")
    out_agg = aggregates[cols]
    out_agg.to_csv(output_dir / "seed_level_aggregates.csv", index=False)
    descriptives.to_csv(output_dir / "descriptive_statistics.csv", index=False)
    with (output_dir / "welch_anova.json").open("w", encoding="utf-8") as f:
        json.dump(
            {"anova": welch_anova, "variance_diagnostics": var_diag, "data_validation": data_report},
            f,
            indent=2,
        )
    pairwise_welch.to_csv(output_dir / "pairwise_welch_holm.csv", index=False)
    pairwise_perm.to_csv(output_dir / "pairwise_permutation_holm.csv", index=False)
    with (output_dir / "kruskal_wallis.json").open("w", encoding="utf-8") as f:
        json.dump({"kruskal_wallis": kruskal, "omnibus_permutation_anova": omnibus_perm}, f, indent=2)
    pairwise_mw.to_csv(output_dir / "pairwise_mannwhitney_holm.csv", index=False)
    (output_dir / "statistical_analysis_summary.txt").write_text(summary_txt, encoding="utf-8")
    (output_dir / "statistical_analysis_summary.tex").write_text(summary_tex, encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    default_input = Path(__file__).resolve().parent / "trunkreach_data"
    parser = argparse.ArgumentParser(
        description=(
            "Seed-level statistical analysis for TrunkReach (Figure 4)."
        )
    )
    parser.add_argument("--input", type=Path, default=default_input, help="Result path (dir or file).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "trunkreach_stats_out",
        help="Directory for CSV/JSON/PDF/TXT/TEX outputs.",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="final_goal_distance",
        help="Metric label for reports (data are tip-goal distances in mm).",
    )
    parser.add_argument(
        "--aggregate",
        type=str,
        choices=("mean", "median"),
        default="mean",
        help="Within-seed aggregation across targets for primary tests.",
    )
    parser.add_argument(
        "--reference-method",
        type=str,
        default="RF-DROPO",
        help="Reference method for pairwise comparisons.",
    )
    parser.add_argument("--n-targets", type=int, default=27, help="Targets/evaluations per seed.")
    parser.add_argument(
        "--n-permutations",
        type=int,
        default=100_000,
        help="Monte Carlo permutations when exact enumeration is infeasible.",
    )
    parser.add_argument("--n-bootstrap", type=int, default=10_000, help="Bootstrap replicates for Hedges' g CI.")
    parser.add_argument("--seed", type=int, default=123, help="RNG seed for bootstrap/MC permutation.")
    parser.add_argument(
        "--unit",
        type=str,
        choices=("seed", "episode"),
        default="seed",
        help=(
            "Unit of analysis for primary tests. "
            "'seed' (default): one aggregate per independently trained policy. "
            "'episode': pool every target evaluation (boxplot-style; "
            "pseudoreplication — secondary only)."
        ),
    )
    parser.add_argument(
        "--no-seed-aggregation",
        action="store_true",
        help="Alias for --unit episode.",
    )
    parser.add_argument(
        "--all-pairwise",
        action="store_true",
        help="Also write all pairwise Welch comparisons (Holm only on vs-baseline family).",
    )
    parser.add_argument(
        "--annotate-holm-stars",
        action="store_true",
        help=(
            "Optionally annotate plots with Holm-Welch significance stars "
            "(* p_Holm<0.05, ** <0.01, *** <0.001) for RF-DROPO vs UDR/BayesSim/NPDR only."
        ),
    )
    parser.add_argument(
        "--plot-style",
        type=str,
        choices=("strip", "boxplot", "both"),
        default="strip",
        help=(
            "Figure type for analysis-unit values. "
            "'strip' (default): points + mean±SD diamonds. "
            "'boxplot': seaborn boxplot (median/IQR/whiskers) of the same unit. "
            "'both': write strip and boxplot PDFs."
        ),
    )
    args = parser.parse_args(argv)
    if args.no_seed_aggregation:
        args.unit = "episode"
    return args


def run_analysis(args: argparse.Namespace) -> Dict[str, Any]:
    unit = getattr(args, "unit", "seed")
    methods = load_input(args.input, n_targets=args.n_targets)
    data_report = validate_and_report(
        methods, aggregate=args.aggregate, unit=unit
    )
    aggregates = build_analysis_table(
        methods, aggregate=args.aggregate, unit=unit
    )
    groups = seed_groups(aggregates)
    if unit == "seed":
        assert_seed_level(groups, aggregates)
    else:
        assert_episode_level(groups, aggregates, methods)

    if args.reference_method not in groups:
        raise KeyError(
            f"Reference method '{args.reference_method}' not in loaded methods "
            f"{list(groups)}."
        )

    obs_note = getattr(args, "observation_note", None)
    if obs_note is None:
        if unit == "seed":
            obs_note = (
                "For each method and seed, performance was averaged across the evaluation "
                f"targets ({args.aggregate}), resulting in five independent observations "
                "per method for Target, RF-DROPO, BayesSim, and NPDR, and ten for UDR."
            )
        else:
            obs_note = (
                "OPTIONAL SECONDARY ANALYSIS: each target evaluation was treated as an "
                "independent observation (no within-seed aggregation; same pooling as the "
                "boxplot). This induces pseudoreplication and must not replace the "
                "seed-level primary analysis."
            )

    rng = np.random.default_rng(args.seed)
    welch_anova = run_welch_anova(groups)
    pairwise_welch = pairwise_welch_vs_reference(
        groups,
        reference=args.reference_method,
        rng=rng,
        n_boot=args.n_bootstrap,
        all_pairwise=args.all_pairwise,
    )
    rng_perm = np.random.default_rng(args.seed + 1)
    pairwise_perm = pairwise_permutation_vs_reference(
        groups,
        reference=args.reference_method,
        rng=rng_perm,
        n_permutations=args.n_permutations,
    )
    rng_omni = np.random.default_rng(args.seed + 2)
    omnibus_perm = omnibus_permutation_anova(
        groups, rng=rng_omni, n_permutations=min(args.n_permutations, 20_000)
    )
    kruskal = run_kruskal(groups)
    pairwise_mw = pairwise_mannwhitney_vs_reference(groups, args.reference_method)
    descriptives = descriptive_statistics(groups)
    var_diag = variance_diagnostics(groups)

    task_name = getattr(args, "task_name", "TrunkReach")
    if unit == "episode":
        task_name = f"{task_name} (episode-level / secondary)"

    summary_txt, summary_tex = build_summaries(
        data_report=data_report,
        welch_anova=welch_anova,
        pairwise_welch=pairwise_welch,
        pairwise_perm=pairwise_perm,
        kruskal=kruskal,
        pairwise_mw=pairwise_mw,
        descriptives=descriptives,
        var_diag=var_diag,
        omnibus_perm=omnibus_perm,
        reference=args.reference_method,
        aggregate=args.aggregate if unit == "seed" else "none_episode",
        metric=args.metric,
        task_name=task_name,
        observation_note=obs_note,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_outputs(
        output_dir=args.output_dir,
        aggregates=aggregates,
        descriptives=descriptives,
        welch_anova=welch_anova,
        pairwise_welch=pairwise_welch,
        pairwise_perm=pairwise_perm,
        kruskal=kruskal,
        pairwise_mw=pairwise_mw,
        data_report=data_report,
        var_diag=var_diag,
        omnibus_perm=omnibus_perm,
        summary_txt=summary_txt,
        summary_tex=summary_tex,
    )
    plot_name = getattr(args, "plot_name", None)
    annotate_stars = bool(getattr(args, "annotate_holm_stars", False))
    plot_style = getattr(args, "plot_style", "strip")
    stem = None
    if plot_name is not None:
        # Backward-compatible single stem override (strip path naming).
        stem = Path(plot_name).stem.replace("_statistics", "").replace("_boxplot", "")
    elif getattr(args, "task_name", "TrunkReach").startswith("TrunkPush"):
        stem = "trunkpush_episode_level" if unit == "episode" else "trunkpush_seed_level"
    written = write_analysis_plots(
        aggregates=aggregates,
        output_dir=args.output_dir,
        plot_style=plot_style,
        unit=unit,
        ylabel=getattr(args, "ylabel", "Goal Distance (mm)"),
        log_y=getattr(args, "log_y", False),
        pairwise_welch=pairwise_welch if annotate_stars else None,
        reference=args.reference_method,
        plot_name_stem=stem,
        show_fliers=bool(getattr(args, "show_fliers", False)),
        figsize=getattr(args, "figsize", None),
    )
    print(f"[done] outputs written to {args.output_dir}")
    print(f"[done] plots: {', '.join(str(p.name) for p in written)}")
    print(summary_txt)
    return {
        "aggregates": aggregates,
        "welch_anova": welch_anova,
        "pairwise_welch": pairwise_welch,
        "pairwise_perm": pairwise_perm,
        "kruskal": kruskal,
        "pairwise_mw": pairwise_mw,
        "descriptives": descriptives,
        "unit": unit,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    run_analysis(args)


if __name__ == "__main__":
    main()
