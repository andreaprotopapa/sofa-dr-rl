#!/usr/bin/env python3
"""
Micro-benchmarks for SofaGym (TrunkPush / trunk+cube) + RF-DROPO + PPO (one outer iteration).

Aligned with bench_worm_compute.py metrics naming and breakdowns:

- Simulation step: one VecEnv.step (all parallel envs). Reports median_sec_per_env_step,
  control_steps_per_call (= now), action_repeat (= config scale_factor).

- RF-DROPO: one objective eval; prints MC Sampling / Likelihood / Total with mean±stddev
  for time [ms] and fraction of wall time [%] over --repeats.

- Policy: one SB3 PPO cycle; see bench_sb3_on_policy_learn for collection vs learn split.

Requires stable-baselines3 1.x or 2.x for the PPO timing patch (see bench_sb3_on_policy_learn.py).

  cd sb3-gym-soro
  python bench_sofa_compute.py --only sim ppo --now 4
  python bench_sofa_compute.py --dropo-dataset /path/to/transitions.pkl --now 4 --rf-clip-transitions 32
"""

from __future__ import annotations

import argparse
import os
import statistics
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from sofagym import *

from rfdropo import RFDROPO
from envs.RandomVecEnv import RandomSubprocVecEnv
from utils.utils import load_data_from_dir, load_data_from_file, set_seed

TRUNKCUBE_LIKE_ENVS = frozenset({"trunkcube-v0", "trunkcubeobstacle-v0"})


def _cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _median_ms(samples: list[float]) -> float:
    return statistics.median(samples) * 1000.0


def _mean(xs: list[float]) -> float:
    return statistics.mean(xs) if xs else float("nan")


def _stdev(xs: list[float]) -> float:
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def _rf_repeat_summary_stats(
    times_s: list[float],
    sampling_s: list[float],
    likelihood_s: list[float],
) -> dict:
    """Per-repeat mean/std for times [ms] and fraction of wall clock [%]."""
    n = len(times_s)
    if n == 0 or len(sampling_s) != n or len(likelihood_s) != n:
        raise ValueError("times, sampling_s, likelihood_s must be non-empty and equal length.")

    sampling_ms = [sampling_s[i] * 1000.0 for i in range(n)]
    likelihood_ms = [likelihood_s[i] * 1000.0 for i in range(n)]
    total_ms = [times_s[i] * 1000.0 for i in range(n)]

    def _frac_pct(num_s: float, den_s: float) -> float:
        if den_s <= 0.0:
            raise ValueError("Total wall time for an RF objective repeat is zero; cannot compute fractions.")
        return (num_s / den_s) * 100.0

    frac_samp_pct = [_frac_pct(sampling_s[i], times_s[i]) for i in range(n)]
    frac_like_pct = [_frac_pct(likelihood_s[i], times_s[i]) for i in range(n)]
    frac_total_pct = [100.0] * n

    return {
        "rf_mc_sampling_ms_mean": _mean(sampling_ms),
        "rf_mc_sampling_ms_std": _stdev(sampling_ms),
        "rf_mc_sampling_frac_mean_pct": _mean(frac_samp_pct),
        "rf_mc_sampling_frac_std_pct": _stdev(frac_samp_pct),
        "rf_likelihood_ms_mean": _mean(likelihood_ms),
        "rf_likelihood_ms_std": _stdev(likelihood_ms),
        "rf_likelihood_frac_mean_pct": _mean(frac_like_pct),
        "rf_likelihood_frac_std_pct": _stdev(frac_like_pct),
        "rf_total_obj_eval_ms_mean": _mean(total_ms),
        "rf_total_obj_eval_ms_std": _stdev(total_ms),
        "rf_total_obj_eval_frac_mean_pct": _mean(frac_total_pct),
        "rf_total_obj_eval_frac_std_pct": _stdev(frac_total_pct),
    }


def _print_rf_objective_summary(stats: dict) -> None:
    """Human-readable block: MC Sampling, Likelihood, Total (mean ± stddev over repeats)."""
    print("  MC Sampling:")
    print(
        f"    Time [ms]    mean={stats['rf_mc_sampling_ms_mean']:.4f}  "
        f"stddev={stats['rf_mc_sampling_ms_std']:.4f}"
    )
    print(
        f"    Frac. [%]    mean={stats['rf_mc_sampling_frac_mean_pct']:.4f}  "
        f"stddev={stats['rf_mc_sampling_frac_std_pct']:.4f}"
    )
    print("  Likelihood:")
    print(
        f"    Time [ms]    mean={stats['rf_likelihood_ms_mean']:.4f}  "
        f"stddev={stats['rf_likelihood_ms_std']:.4f}"
    )
    print(
        f"    Frac. [%]    mean={stats['rf_likelihood_frac_mean_pct']:.4f}  "
        f"stddev={stats['rf_likelihood_frac_std_pct']:.4f}"
    )
    print("  Total Obj. Eval.:")
    print(
        f"    Time [ms]    mean={stats['rf_total_obj_eval_ms_mean']:.4f}  "
        f"stddev={stats['rf_total_obj_eval_ms_std']:.4f}"
    )
    print(
        f"    Frac. [%]    mean={stats['rf_total_obj_eval_frac_mean_pct']:.4f}  "
        f"stddev={stats['rf_total_obj_eval_frac_std_pct']:.4f}"
    )


def _sofa_scale_factor(env) -> int:
    """Physics substeps per gym control step (SofaGym config scale_factor)."""
    if not hasattr(env, "get_attr"):
        raise ValueError("Expected a VecEnv with get_attr for SofaGym config.")
    cfgs = env.get_attr("config")
    if not cfgs:
        raise ValueError("get_attr('config') returned empty.")
    sf = cfgs[0].get("scale_factor")
    if sf is None:
        raise ValueError("env.config missing 'scale_factor'.")
    return int(sf)


def _load_dropo_dataset(path: str) -> tuple[dict, str]:
    path = os.path.abspath(os.path.expanduser(path))
    if os.path.isfile(path):
        return load_data_from_file(path), path
    if os.path.isdir(path):
        return load_data_from_dir(path), path
    raise ValueError(f"dropo dataset path is not a file or directory: {path}")


def _make_vec_env_for_bench(
    env_id: str,
    now: int,
    seed: int,
    unmodeled: str | None,
    reduced_sensing: bool,
    noisy_setting: bool,
):
    if now > 1:
        if env_id in TRUNKCUBE_LIKE_ENVS:
            return make_vec_env(
                env_id,
                n_envs=now,
                seed=seed,
                vec_env_cls=RandomSubprocVecEnv,
                env_kwargs={
                    "unmodeled": unmodeled,
                    "reduced_sensing": reduced_sensing,
                    "noisy_setting": noisy_setting,
                },
            )
        return make_vec_env(env_id, n_envs=now, seed=seed, vec_env_cls=RandomSubprocVecEnv)
    if env_id in TRUNKCUBE_LIKE_ENVS:
        raise ValueError(
            "now must be >= 2 for this benchmark when using SubprocVecEnv; "
            "train_dropo uses RandomSubprocVecEnv with now>1. Pass --now 2 (or higher)."
        )
    raise ValueError("Single-env Sofa bench is not implemented; use --now >= 2.")


def _bench_sim_step(env, warmup: int, repeats: int) -> dict:
    obs = env.reset()
    action_space = env.action_space
    # Do not cast Discrete actions to float32: per-env indices become np.float32 scalars
    # and break SofaGym XML-RPC unless AbstractEnv._formataction strips them.
    actions = np.stack([action_space.sample() for _ in range(env.num_envs)], axis=0)
    action_repeat = _sofa_scale_factor(env)
    n_envs = int(env.num_envs)

    for _ in range(warmup):
        obs, _, _, _ = env.step(actions)

    times: list[float] = []
    for _ in range(repeats):
        _cuda_sync()
        t0 = time.perf_counter()
        obs, _, _, _ = env.step(actions)
        _cuda_sync()
        times.append(time.perf_counter() - t0)

    med_s = statistics.median(times)
    return {
        "unit": "one VecEnv.step (all parallel envs)",
        "repeats": repeats,
        "median_ms": med_s * 1000.0,
        "mean_ms": statistics.mean(times) * 1000.0,
        "stdev_ms": statistics.stdev(times) * 1000.0 if len(times) > 1 else 0.0,
        "median_sec_per_env_step": med_s / float(n_envs),
        "control_steps_per_call": n_envs,
        "num_envs": n_envs,
        "action_repeat": action_repeat,
    }


def _apply_rf_clip(dropo: RFDROPO, clip: int | None) -> None:
    if clip is None:
        return
    if clip <= 0:
        raise ValueError("--rf-clip-transitions must be > 0 when set.")
    trans = dropo.transitions
    if len(trans) <= clip:
        return
    dropo.transitions = trans[:clip]
    dropo.T["terminals"][dropo.transitions[-1]] = True


def _phi_mid_truncnorm(min_task: np.ndarray, max_task: np.ndarray) -> list[float]:
    phi: list[float] = []
    for i in range(len(min_task)):
        width = float(max_task[i] - min_task[i])
        mean = float(min_task[i] + width / 2.0)
        std = max(float(width / 8.0), 1e-5)
        phi.extend([mean, std])
    return phi


def _bench_rf_dropo_objective(
    env_id: str,
    now: int,
    seed: int,
    dataset_path: str,
    n_trajectories: int,
    dropo_sample_size: int,
    dropo_epsilon: float,
    additive_variance: bool,
    rf_clip_transitions: int | None,
    unmodeled: str | None,
    reduced_sensing: bool,
    noisy_setting: bool,
    clip_state: int | None,
    warmup: int,
    repeats: int,
) -> dict:
    if dropo_sample_size % now != 0:
        raise ValueError(
            f"dropo_sample_size ({dropo_sample_size}) must be divisible by now ({now}) for RF-DROPO."
        )

    dataset, resolved_path = _load_dropo_dataset(dataset_path)
    if dataset["actions"].ndim == 1:
        dataset["actions"] = dataset["actions"].reshape((len(dataset["actions"]), 1))

    act = np.asarray(dataset["actions"])
    obs = np.asarray(dataset["observations"])
    if act.ndim != 2 or obs.ndim != 2:
        raise ValueError(
            f"Expected 2D actions and observations in dataset; got act={act.shape}, obs={obs.shape}."
        )
    align_info = {
        "dataset_action_dim": int(act.shape[1]),
        "dataset_obs_dim": int(obs.shape[1]),
    }
    print(
        "[bench] RF-DROPO offline dataset: "
        f"obs_dim={align_info['dataset_obs_dim']}, action_dim={align_info['dataset_action_dim']}"
    )

    env = _make_vec_env_for_bench(
        env_id, now, seed, unmodeled, reduced_sensing, noisy_setting
    )
    times: list[float] = []
    sampling_s: list[float] = []
    likelihood_s: list[float] = []
    episode_transitions = 0
    n_cycles = 0
    action_repeat = 0
    try:
        dropo = RFDROPO(
            sim_env=env,
            t_length=None,
            seed=seed,
            scaling=False,
            clip_state=clip_state,
            alpha=1.0,
        )
        dropo.set_offline_dataset(dataset, n=n_trajectories)
        _apply_rf_clip(dropo, rf_clip_transitions)

        min_task, max_task = env.get_task_search_bounds()
        phi = _phi_mid_truncnorm(min_task, max_task)

        kwargs = dict(
            phi=phi,
            sample_size=dropo_sample_size,
            epsilon=dropo_epsilon,
            rf_initial_obs_noise=None,
            additive_variance=additive_variance,
            normalize=False,
            horizon=len(dropo.transitions),
            it=0,
        )

        for _ in range(warmup):
            dropo._L_target_given_phi_resetfree(**kwargs)

        for _ in range(repeats):
            _cuda_sync()
            t0 = time.perf_counter()
            dropo._L_target_given_phi_resetfree(**kwargs)
            _cuda_sync()
            times.append(time.perf_counter() - t0)
            ph = getattr(dropo, "_last_phase_seconds", None)
            if ph is None or ph.get("likelihood") is None:
                raise RuntimeError(
                    "RFDROPO did not set _last_phase_seconds after the objective evaluation."
                )
            sampling_s.append(float(ph["sampling"]))
            likelihood_s.append(float(ph["likelihood"]))
    finally:
        env.close()

    med_wall = statistics.median(times)
    summary = _rf_repeat_summary_stats(times, sampling_s, likelihood_s)

    return {
        "unit": "one RF-DROPO objective eval (_L_target_given_phi_resetfree)",
        "dataset": resolved_path,
        "repeats": repeats,
        "rf_summary_only": True,
        "median_ms": med_wall * 1000.0,
        **summary,
    }


def _bench_ppo_iteration(
    env_id: str,
    now: int,
    seed: int,
    num_steps_per_env: int,
    batch_size: int,
    lr: float,
    n_layers: int,
    n_neurons: int,
    device: str,
    unmodeled: str | None,
    reduced_sensing: bool,
    noisy_setting: bool,
    warmup: int,
    repeats: int,
) -> dict:
    from bench_sb3_on_policy_learn import install_sb3_on_policy_learn_timing_patch

    install_sb3_on_policy_learn_timing_patch()

    env = _make_vec_env_for_bench(
        env_id, now, seed, unmodeled, reduced_sensing, noisy_setting
    )
    try:
        min_task, max_task = env.get_task_search_bounds()
        phi = _phi_mid_truncnorm(min_task, max_task)
        env.set_dr_distribution(dr_type="truncnorm", distr=phi)
        env.set_dr_training(True)

        action_repeat = _sofa_scale_factor(env)

        size_layer = [n_neurons] * n_layers
        policy_kwargs = dict(
            activation_fn=torch.nn.Tanh,
            net_arch=[dict(pi=size_layer, vf=size_layer)],
        )
        total_ts = now * num_steps_per_env
        model = PPO(
            "MlpPolicy",
            env,
            policy_kwargs=policy_kwargs,
            learning_rate=lr,
            n_steps=num_steps_per_env,
            batch_size=batch_size,
            verbose=0,
            seed=seed,
            device=device,
        )

        for _ in range(warmup):
            model.learn(
                total_timesteps=total_ts,
                reset_num_timesteps=True,
                progress_bar=False,
            )

        times: list[float] = []
        coll_s: list[float] = []
        learn_s: list[float] = []
        for _ in range(repeats):
            _cuda_sync()
            t0 = time.perf_counter()
            model.learn(
                total_timesteps=total_ts,
                reset_num_timesteps=False,
                progress_bar=False,
            )
            _cuda_sync()
            times.append(time.perf_counter() - t0)
            if not hasattr(model, "_last_collection_time") or not hasattr(model, "_last_learn_time"):
                raise RuntimeError(
                    "SB3 timing patch did not set _last_collection_time / _last_learn_time; "
                    "check bench_sb3_on_policy_learn vs stable-baselines3 version."
                )
            coll_s.append(float(model._last_collection_time))
            learn_s.append(float(model._last_learn_time))
    finally:
        env.close()

    med_wall = statistics.median(times)
    med_c = statistics.median(coll_s)
    med_l = statistics.median(learn_s)
    rollout_steps = num_steps_per_env * now

    return {
        "unit": "one PPO outer iteration (learn: rollout + update; SB3 OnPolicyAlgorithm)",
        "num_envs": now,
        "num_steps_per_env": num_steps_per_env,
        "rollout_control_steps_per_iter": rollout_steps,
        "action_repeat": action_repeat,
        "batch_size": batch_size,
        "repeats": repeats,
        "median_ms": med_wall * 1000.0,
        "mean_ms": _mean(times) * 1000.0,
        "stdev_ms": _stdev(times) * 1000.0,
        "ppo_median_collection_sec": med_c,
        "ppo_median_learn_sec": med_l,
        "ppo_mean_collection_sec": _mean(coll_s),
        "ppo_mean_learn_sec": _mean(learn_s),
        "ppo_median_collection_fraction": (med_c / (med_c + med_l)) if (med_c + med_l) > 0 else float("nan"),
        "sec_per_rollout_control_step_median_collection": med_c / float(rollout_steps),
        "sec_per_physics_substep_median_collection": med_c / float(rollout_steps * action_repeat),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--only",
        nargs="+",
        choices=["sim", "rf_dropo", "ppo"],
        default=["sim", "rf_dropo", "ppo"],
        help="Which benchmarks to run (default: all).",
    )
    p.add_argument(
        "--env",
        type=str,
        default="trunkcube-v0",
        help="Gym id (default: trunkcube-v0 = TrunkPush-style SOFA task).",
    )
    p.add_argument(
        "--now",
        type=int,
        default=12,
        help="Parallel envs (SubprocVecEnv); must be >= 2. Also used as torch intra-op threads.",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--device", type=str, default="cpu", help="PPO device (cpu or cuda).")

    p.add_argument(
        "--dropo-dataset",
        type=str,
        default=None,
        help="Offline transitions (.npz pickle or directory of *_observations.npy etc.); required if rf_dropo is selected.",
    )
    p.add_argument(
        "--n-trajectories",
        type=int,
        default=1,
        help="Number of trajectories from the dataset for DROPO (set_offline_dataset n=).",
    )
    p.add_argument("--dropo-sample-size", type=int, default=100)
    p.add_argument("--dropo-epsilon", type=float, default=1e-4)
    p.add_argument(
        "--no-dropo-additive-variance",
        action="store_true",
        help="Disable additive_variance in the RF-DROPO objective (default: on).",
    )
    p.add_argument(
        "--rf-clip-transitions",
        type=int,
        default=None,
        help="Truncate offline episode to this many transitions for faster RF timing.",
    )
    p.add_argument(
        "--clip-state",
        type=int,
        default=None,
        help="Optional RFDROPO clip_state (Trunk / TrunkCube obs subsampling).",
    )

    p.add_argument(
        "--num-steps-per-env",
        "--ppo-n-steps",
        type=int,
        default=128,
        dest="num_steps_per_env",
        help="SB3 PPO n_steps per env per update (same flag as bench_worm_compute).",
    )
    p.add_argument("--batch-size", type=int, default=144)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--n-layers", type=int, default=3)
    p.add_argument("--n-neurons", type=int, default=512)

    p.add_argument("--unmodeled", type=str, default=None)
    p.add_argument("--reduced-sensing", action="store_true")
    p.add_argument("--noisy-setting", action="store_true")

    args = p.parse_args()
    only = set(args.only)

    if args.now < 2:
        p.error("--now must be >= 2 (SubprocVecEnv benchmark; matches typical train_dropo parallelism).")

    if "rf_dropo" in only and not args.dropo_dataset:
        p.error("--dropo-dataset is required when benchmarking rf_dropo.")

    if "rf_dropo" in only and args.dropo_sample_size % args.now != 0:
        p.error(
            f"--dropo-sample-size ({args.dropo_sample_size}) must be divisible by --now ({args.now})."
        )

    if (args.unmodeled or args.reduced_sensing or args.noisy_setting) and args.env not in TRUNKCUBE_LIKE_ENVS:
        raise ValueError(
            f"--unmodeled / --reduced-sensing / --noisy-setting are only defined for {sorted(TRUNKCUBE_LIKE_ENVS)}; got env={args.env!r}."
        )

    torch.set_num_threads(args.now)
    if args.seed > 0:
        set_seed(args.seed)

    rows: list[tuple[str, dict]] = []

    if "sim" in only:
        env = _make_vec_env_for_bench(
            args.env,
            args.now,
            args.seed,
            args.unmodeled,
            args.reduced_sensing,
            args.noisy_setting,
        )
        try:
            rows.append(("simulation step", _bench_sim_step(env, args.warmup, args.repeats)))
        finally:
            env.close()

    if "rf_dropo" in only:
        rows.append(
            (
                "RF-DROPO objective (1 eval)",
                _bench_rf_dropo_objective(
                    args.env,
                    args.now,
                    args.seed,
                    args.dropo_dataset,
                    args.n_trajectories,
                    args.dropo_sample_size,
                    args.dropo_epsilon,
                    additive_variance=not args.no_dropo_additive_variance,
                    rf_clip_transitions=args.rf_clip_transitions,
                    unmodeled=args.unmodeled,
                    reduced_sensing=args.reduced_sensing,
                    noisy_setting=args.noisy_setting,
                    clip_state=args.clip_state,
                    warmup=args.warmup,
                    repeats=args.repeats,
                ),
            )
        )

    if "ppo" in only:
        if args.batch_size > args.now * args.num_steps_per_env:
            p.error(
                f"--batch-size ({args.batch_size}) must be <= now * num_steps_per_env "
                f"({args.now * args.num_steps_per_env}) for SB3 PPO."
            )
        rows.append(
            (
                "PPO iteration learn(1)",
                _bench_ppo_iteration(
                    args.env,
                    args.now,
                    args.seed,
                    args.num_steps_per_env,
                    args.batch_size,
                    args.lr,
                    args.n_layers,
                    args.n_neurons,
                    args.device,
                    args.unmodeled,
                    args.reduced_sensing,
                    args.noisy_setting,
                    args.warmup,
                    args.repeats,
                ),
            )
        )

    _print_keys = (
        "median_ms",
        "mean_ms",
        "stdev_ms",
        "repeats",
        "num_envs",
        "control_steps_per_call",
        "rollout_control_steps_per_iter",
        "action_repeat",
        "median_sec_per_env_step",
        "dataset_action_dim",
        "dataset_obs_dim",
        "dataset",
        "num_steps_per_env",
        "batch_size",
        "ppo_median_collection_sec",
        "ppo_median_learn_sec",
        "ppo_median_collection_fraction",
        "sec_per_rollout_control_step_median_collection",
        "sec_per_physics_substep_median_collection",
    )

    print("\n=== SofaGym compute benchmark ===\n")
    print(f"env={args.env!r}  now={args.now}  seed={args.seed}\n")
    for name, stats in rows:
        print(f"{name}")
        print(f"  {stats['unit']}")
        if stats.get("rf_summary_only"):
            print(f"  dataset: {stats['dataset']}")
            print(f"  repeats: {stats['repeats']}")
            _print_rf_objective_summary(stats)
        else:
            for k in _print_keys:
                if k in stats:
                    print(f"  {k}: {stats[k]}")
        print()

    sim_row = next((s for n, s in rows if n == "simulation step"), None)
    med_sim = sim_row["median_ms"] if sim_row is not None else None
    if med_sim is not None and len(rows) > 1:
        print("Ratios vs median simulation step (rough):")
        for name, stats in rows:
            if name == "simulation step":
                continue
            r = stats["median_ms"] / med_sim
            print(f"  {name}: {r:.1f}x")
        print()


if __name__ == "__main__":
    main()
