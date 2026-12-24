import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from filterpy.kalman import MerweScaledSigmaPoints
from filterpy.kalman import UnscentedKalmanFilter as UKF


GOAL_POSITION = [80.0, -100.0, 65.0]
CONTROL_POLICY_HZ = 10
DT = 1.0 / CONTROL_POLICY_HZ


def fx(x, dt):
    F = np.array(
        [
            [1, 0, 0, dt, 0, 0],
            [0, 1, 0, 0, dt, 0],
            [0, 0, 1, 0, 0, dt],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1],
        ]
    )
    return np.dot(F, x)


def hx(x):
    return x[:3]


def initialize_ukf():
    points = MerweScaledSigmaPoints(n=6, alpha=0.1, beta=2.0, kappa=0)
    ukf = UKF(dim_x=6, dim_z=3, fx=fx, hx=hx, dt=DT, points=points)
    ukf.Q *= 0.001
    ukf.R *= 0.1
    return ukf


def apply_ukf(data):
    data = pd.DataFrame(data).ffill().bfill().values
    ukf = initialize_ukf()
    smoothed_data = []
    ukf.x = np.hstack((data[0], [0, 0, 0]))
    ukf.P *= 10
    for measurement in data:
        ukf.predict()
        ukf.update(measurement)
        smoothed_data.append(ukf.x[:3])
    return np.array(smoothed_data)


def build_dataset_from_csv(csv_file_path, filtering):
    data = pd.read_csv(csv_file_path)
    if data.shape[0] < 2:
        raise ValueError(f"CSV '{csv_file_path}' must contain at least 2 rows.")

    initial_observation = data.iloc[0]
    data = data.iloc[1:].reset_index(drop=True)

    rigidbody_positions_raw = [data[[f"x{i}", f"y{i}", f"z{i}"]].values for i in range(1, 5)]
    goal_array = np.tile(GOAL_POSITION, (len(data), 1))
    rigidbody_05_position_raw = data[["x5", "y5", "z5"]].values
    rigidbody_05_rotation = data[["rot_x5", "rot_y5", "rot_z5", "rot_w5"]].values
    actions = data["action"].values

    if filtering:
        rigidbody_positions = [apply_ukf(raw) for raw in rigidbody_positions_raw]
        rigidbody_05_position = apply_ukf(rigidbody_05_position_raw)
    else:
        rigidbody_positions = rigidbody_positions_raw
        rigidbody_05_position = rigidbody_05_position_raw

    observations = np.hstack(
        [
            *rigidbody_positions,
            goal_array,
            rigidbody_05_position,
            rigidbody_05_rotation,
        ]
    )

    initial_observation_values = np.hstack(
        [initial_observation[[f"x{i}", f"y{i}", f"z{i}"]].values for i in range(1, 5)]
        + [GOAL_POSITION]
        + initial_observation[["x5", "y5", "z5"]].values.tolist()
        + initial_observation[["rot_x5", "rot_y5", "rot_z5", "rot_w5"]].values.tolist()
    )

    observations = np.vstack([initial_observation_values, observations])
    next_observations = np.roll(observations, shift=-1, axis=0)[:-1]
    terminals = np.zeros(len(actions), dtype=bool)
    terminals[-1] = True

    return {
        "observations": observations[:-1],
        "actions": actions,
        "next_observations": next_observations,
        "terminals": terminals,
    }


def load_dataset_npy(path):
    loaded = np.load(path, allow_pickle=True)
    if not isinstance(loaded, np.ndarray) or loaded.dtype != object:
        raise ValueError(f"Dataset file '{path}' does not contain a pickled dataset dictionary.")
    dataset = loaded.item()
    if not isinstance(dataset, dict):
        raise ValueError(f"Dataset file '{path}' did not load into a dictionary.")
    required_keys = {"observations", "actions", "next_observations", "terminals"}
    if not required_keys.issubset(dataset.keys()):
        raise ValueError(f"Dataset file '{path}' is missing required keys: {required_keys - set(dataset.keys())}.")
    observations = np.asarray(dataset["observations"], dtype=float)
    if observations.ndim != 2 or observations.shape[0] < 1:
        raise ValueError(f"Dataset '{path}' has invalid observations shape: {observations.shape}.")
    return dataset


def expand_input_paths(patterns, expected_extension=None):
    paths = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if len(matches) == 0:
            raise ValueError(f"No files matched pattern: {pattern}")
        for match in matches:
            if not os.path.isfile(match):
                raise ValueError(f"Matched path is not a file: {match}")
            if expected_extension is not None and not match.lower().endswith(expected_extension):
                raise ValueError(f"Expected *{expected_extension} file, got: {match}")
            paths.append(match)
    return paths


def main():
    parser = argparse.ArgumentParser(
        description="Compute per-dimension variance vector across observations[0] from multiple trajectories."
    )
    parser.add_argument(
        "--dataset-glob",
        action="append",
        default=[],
        help="Glob for .npy dataset files (repeatable). Example: --dataset-glob 'optitrack_data/*_filtered.npy'",
    )
    parser.add_argument(
        "--csv-glob",
        action="append",
        default=[],
        help="Glob for raw OptiTrack CSV files (repeatable). Example: --csv-glob 'optitrack_data/*.csv'",
    )
    parser.add_argument(
        "-f",
        "--filtering",
        default=False,
        action="store_true",
        help="Apply UKF filtering when loading CSV files (same preprocessing intent as create_dataset.py).",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default="optitrack_data/initial_obs_variance",
        help="Output prefix path without extension (writes <prefix>.npy and <prefix>.json).",
    )
    parser.add_argument(
        "--first-n-dims",
        type=int,
        default=None,
        help="If set, keep only the first N observation dimensions in the exported variance vector.",
    )
    args = parser.parse_args()

    if len(args.dataset_glob) == 0 and len(args.csv_glob) == 0:
        raise ValueError("Provide at least one input source with --dataset-glob and/or --csv-glob.")

    dataset_files = expand_input_paths(args.dataset_glob, expected_extension=".npy") if args.dataset_glob else []
    csv_files = expand_input_paths(args.csv_glob, expected_extension=".csv") if args.csv_glob else []

    first_observations = []
    source_files = []

    for dataset_path in dataset_files:
        dataset = load_dataset_npy(dataset_path)
        obs0 = np.asarray(dataset["observations"], dtype=float)[0]
        first_observations.append(obs0)
        source_files.append(dataset_path)

    for csv_path in csv_files:
        dataset = build_dataset_from_csv(csv_path, filtering=args.filtering)
        obs0 = np.asarray(dataset["observations"], dtype=float)[0]
        first_observations.append(obs0)
        source_files.append(csv_path)

    if len(first_observations) < 2:
        raise ValueError(f"Need at least 2 trajectories to estimate variance. Got {len(first_observations)}.")

    obs_stack = np.vstack(first_observations)
    expected_dim = obs_stack.shape[1]
    if any(obs.shape[0] != expected_dim for obs in first_observations):
        raise ValueError("Inconsistent observation dimensions across trajectories.")

    variance_vector = np.var(obs_stack, axis=0, ddof=1)
    if np.any(~np.isfinite(variance_vector)):
        raise ValueError("Computed variance contains non-finite values.")
    if np.any(variance_vector < 0.0):
        raise ValueError("Computed variance contains negative values.")
    original_observation_dim = obs_stack.shape[1]

    if args.first_n_dims is not None:
        if args.first_n_dims <= 0:
            raise ValueError(f"--first-n-dims must be > 0. Got {args.first_n_dims}.")
        if args.first_n_dims > original_observation_dim:
            raise ValueError(
                f"--first-n-dims ({args.first_n_dims}) exceeds observation dimension ({original_observation_dim})."
            )
        variance_vector = variance_vector[: args.first_n_dims]

    output_prefix = args.output_prefix
    output_dir = os.path.dirname(output_prefix)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    npy_path = output_prefix + ".npy"
    json_path = output_prefix + ".json"
    np.save(npy_path, variance_vector)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "variance_vector": variance_vector.tolist(),
                "num_trajectories": int(obs_stack.shape[0]),
                "observation_dim": int(variance_vector.shape[0]),
                "original_observation_dim": int(original_observation_dim),
                "first_n_dims": (int(args.first_n_dims) if args.first_n_dims is not None else None),
                "filtering": bool(args.filtering),
                "source_files": source_files,
            },
            f,
            indent=2,
        )

    print(f"Saved variance vector to: {npy_path}")
    print(f"Saved metadata to: {json_path}")
    print(f"Trajectories used: {obs_stack.shape[0]}")
    print(f"Observation dimension (exported): {variance_vector.shape[0]}")
    print(f"Observation dimension (original): {original_observation_dim}")
    print(f"Mean variance (scalar summary): {float(np.mean(variance_vector))}")


if __name__ == "__main__":
    main()
