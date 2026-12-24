"""
Run multiple test.py evaluations from a YAML or JSON config and aggregate distance stats.

Example:
  python test_batch.py --config test_batch.example.yaml
  python test_batch.py --config test_batch.example.json

YAML requires PyYAML (pip install pyyaml). JSON uses the standard library only.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
from typing import Any

import numpy as np

# Args that map to argparse store_true / store_false in test.py — only add flag when True.
STORE_TRUE = frozenset(
    {
        "test_render",
        "save_video",
        "offline",
        "test_eval",
        "save_dataset",
        "test_rand_dynamics",
        "reduced_sensing",
        "filtering_data",
        "repeat_action",
        "noisy_data",
        "noisy_setting",
    }
)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _build_argv(merged: dict[str, Any]) -> list[str]:
    argv = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "test.py")]
    skip_keys = frozenset({"name"})
    for key, value in merged.items():
        if key in skip_keys:
            continue
        if value is None:
            continue
        if key in STORE_TRUE:
            if value:
                argv.append(f"--{key}")
            continue
        argv.append(f"--{key}")
        if isinstance(value, bool):
            argv.append("1" if value else "0")
        else:
            argv.append(str(value))
    return argv


def find_latest_dist_npy(load_path: str, seed: int) -> str | None:
    root = os.path.join(os.path.expanduser(load_path), "test")
    if not os.path.isdir(root):
        return None
    pattern = os.path.join(root, "**", f"{seed}_final_dist_per_episode.npy")
    matches = glob.glob(pattern, recursive=True)
    if not matches:
        return None
    return max(matches, key=os.path.getmtime)


def load_config(path: str) -> dict[str, Any]:
    lower = path.lower()
    with open(path, encoding="utf-8") as f:
        if lower.endswith(".json"):
            data = json.load(f)
        elif lower.endswith((".yaml", ".yml")):
            try:
                import yaml
            except ImportError as e:
                raise ImportError(
                    "YAML configs need PyYAML: pip install pyyaml. "
                    "Or use a .json config (no extra dependency)."
                ) from e
            data = yaml.safe_load(f)
        else:
            raise ValueError(
                f"Config {path!r} must use extension .json, .yaml, or .yml"
            )
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch test.py from YAML or JSON config")
    parser.add_argument(
        "--config",
        "-c",
        required=True,
        type=str,
        help="Path to config (.yaml / .yml / .json; see test_batch.example.yaml)",
    )
    args_ns = parser.parse_args()
    config_path = os.path.abspath(os.path.expanduser(args_ns.config))

    data = load_config(config_path)
    if not isinstance(data, dict):
        raise ValueError("Config root must be a mapping")
    defaults = data.get("defaults") or {}
    runs = data.get("runs")
    if not isinstance(runs, list) or len(runs) == 0:
        raise ValueError("Config must contain a non-empty 'runs' list")

    per_run_means: list[float] = []
    rows: list[tuple[str, str, float, float, str]] = []

    for i, run_spec in enumerate(runs):
        if not isinstance(run_spec, dict):
            raise ValueError(f"runs[{i}] must be a mapping")
        merged = _deep_merge(defaults, run_spec)
        if "load_path" not in merged or not merged["load_path"]:
            raise ValueError(f"runs[{i}] must set load_path")
        seed = int(merged.get("seed", 0))
        label = str(run_spec.get("name", f"run_{i}"))
        load_path = os.path.expanduser(str(merged["load_path"]))

        argv = _build_argv(merged)
        print("\n" + "=" * 72)
        print(f"[test_batch] ({i + 1}/{len(runs)}) {label}")
        print(f"[test_batch] load_path={load_path}")
        print("[test_batch] command:", " ".join(argv))
        print("=" * 72 + "\n", flush=True)

        proc = subprocess.run(argv, cwd=os.path.dirname(os.path.abspath(__file__)))
        if proc.returncode != 0:
            raise RuntimeError(
                f"test.py failed for runs[{i}] (exit {proc.returncode}). "
                f"Not aggregating further."
            )

        npy_path = find_latest_dist_npy(load_path, seed)
        if npy_path is None:
            raise FileNotFoundError(
                f"No file matching {seed}_final_dist_per_episode.npy under "
                f"{os.path.join(load_path, 'test')!r}. "
                f"Ensure the env reports 'distance' in info and testing completed."
            )

        dist = np.load(npy_path)
        if dist.size == 0:
            raise ValueError(f"Empty distance array in {npy_path!r}")

        run_mean = float(np.mean(dist))
        run_std_episodes = float(np.std(dist, ddof=1)) if dist.size > 1 else 0.0
        per_run_means.append(run_mean)
        rows.append((label, load_path, run_mean, run_std_episodes, npy_path))

    n = len(per_run_means)
    overall_mean = float(np.mean(per_run_means))
    overall_std = float(np.std(per_run_means, ddof=1)) if n > 1 else 0.0

    print("\n" + "=" * 72)
    print("DISTANCE SUMMARY (mean over test episodes per checkpoint, then across runs)")
    print("=" * 72)
    for label, load_path, run_mean, run_std_episodes, npy_path in rows:
        print(f"  {label}")
        print(f"    load_path: {load_path}")
        print(
            f"    mean distance (this checkpoint's episodes): {run_mean:.6g}  "
            f"(std across episodes: {run_std_episodes:.6g})"
        )
        print(f"    saved array: {npy_path}")
    print("-" * 72)
    print(
        f"Across {n} checkpoints (mean/std of per-checkpoint mean distances): "
        f"mean = {overall_mean:.6g}  std = {overall_std:.6g}"
    )
    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()
