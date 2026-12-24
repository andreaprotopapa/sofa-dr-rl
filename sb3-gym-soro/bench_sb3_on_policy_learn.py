"""
Patched OnPolicyAlgorithm.learn (stable-baselines3) to record per-iteration timings.

After each learn loop iteration, sets on the algorithm instance:
  _last_collection_time  — time for collect_rollouts(...), seconds
  _last_learn_time       — time for train(), seconds

Note vs rsl-rl (bench_rsl_on_policy_learn.py): SB3 runs rollout_buffer.compute_returns_and_advantage
inside collect_rollouts, so "collection" here includes GAE/advantage prep; rsl attributes compute_returns
to "learn". Compare PPO fractions across stacks only qualitatively unless you normalize for that.

Supports stable-baselines3 1.x (patched against 1.6.2 learn layout) and 2.x (uses dump_logs).
If your 1.x minor version changed learn(), update on_policy_algorithm_learn_with_timing_v1 accordingly.
"""

from __future__ import annotations

import sys
import time
from importlib import metadata
from typing import Any

from stable_baselines3.common.utils import safe_mean


def on_policy_algorithm_learn_with_timing_v2(  # noqa: ANN001
    self,
    total_timesteps,
    callback=None,
    log_interval=1,
    tb_log_name="OnPolicyAlgorithm",
    reset_num_timesteps=True,
    progress_bar=False,
):
    """SB3 2.x OnPolicyAlgorithm.learn (see upstream stable_baselines3)."""
    iteration = 0

    total_timesteps, callback = self._setup_learn(
        total_timesteps,
        callback,
        reset_num_timesteps,
        tb_log_name,
        progress_bar,
    )

    callback.on_training_start(locals(), globals())

    assert self.env is not None

    while self.num_timesteps < total_timesteps:
        t_coll0 = time.perf_counter()
        continue_training = self.collect_rollouts(
            self.env, callback, self.rollout_buffer, n_rollout_steps=self.n_steps
        )
        t_coll1 = time.perf_counter()
        if not continue_training:
            break

        iteration += 1
        self._update_current_progress_remaining(self.num_timesteps, total_timesteps)

        if log_interval is not None and iteration % log_interval == 0:
            assert self.ep_info_buffer is not None
            self.dump_logs(iteration)

        t_learn0 = time.perf_counter()
        self.train()
        t_learn1 = time.perf_counter()

        self._last_collection_time = float(t_coll1 - t_coll0)
        self._last_learn_time = float(t_learn1 - t_learn0)

    callback.on_training_end()

    return self


def on_policy_algorithm_learn_with_timing_v1(  # noqa: ANN001
    self,
    total_timesteps,
    callback=None,
    log_interval=1,
    eval_env=None,
    eval_freq=-1,
    n_eval_episodes=5,
    tb_log_name="OnPolicyAlgorithm",
    eval_log_path=None,
    reset_num_timesteps=True,
    progress_bar=False,
):
    """SB3 1.x OnPolicyAlgorithm.learn (patched from v1.6.2 upstream)."""
    iteration = 0

    total_timesteps, callback = self._setup_learn(
        total_timesteps,
        eval_env,
        callback,
        eval_freq,
        n_eval_episodes,
        eval_log_path,
        reset_num_timesteps,
        tb_log_name,
        progress_bar,
    )

    callback.on_training_start(locals(), globals())

    while self.num_timesteps < total_timesteps:
        t_coll0 = time.perf_counter()
        continue_training = self.collect_rollouts(
            self.env, callback, self.rollout_buffer, n_rollout_steps=self.n_steps
        )
        t_coll1 = time.perf_counter()
        if continue_training is False:
            break

        iteration += 1
        self._update_current_progress_remaining(self.num_timesteps, total_timesteps)

        if log_interval is not None and iteration % log_interval == 0:
            time_elapsed = max((time.time_ns() - self.start_time) / 1e9, sys.float_info.epsilon)
            fps = int((self.num_timesteps - self._num_timesteps_at_start) / time_elapsed)
            self.logger.record("time/iterations", iteration, exclude="tensorboard")
            if len(self.ep_info_buffer) > 0 and len(self.ep_info_buffer[0]) > 0:
                self.logger.record("rollout/ep_rew_mean", safe_mean([ep_info["r"] for ep_info in self.ep_info_buffer]))
                self.logger.record("rollout/ep_len_mean", safe_mean([ep_info["l"] for ep_info in self.ep_info_buffer]))
            self.logger.record("time/fps", fps)
            self.logger.record("time/time_elapsed", int(time_elapsed), exclude="tensorboard")
            self.logger.record("time/total_timesteps", self.num_timesteps, exclude="tensorboard")
            self.logger.dump(step=self.num_timesteps)

        t_learn0 = time.perf_counter()
        self.train()
        t_learn1 = time.perf_counter()

        self._last_collection_time = float(t_coll1 - t_coll0)
        self._last_learn_time = float(t_learn1 - t_learn0)

    callback.on_training_end()

    return self


def install_sb3_on_policy_learn_timing_patch() -> None:
    ver = metadata.version("stable-baselines3")
    major = int(ver.split(".", 1)[0])
    if major not in (1, 2):
        raise RuntimeError(
            f"bench_sb3_on_policy_learn supports stable-baselines3 1.x and 2.x; found {ver!r}."
        )

    import stable_baselines3.common.on_policy_algorithm as opa

    want: Any
    if major == 2:
        want = on_policy_algorithm_learn_with_timing_v2
    else:
        want = on_policy_algorithm_learn_with_timing_v1

    if getattr(opa.OnPolicyAlgorithm, "_bench_timing_sb3_major", None) == major:
        return

    opa.OnPolicyAlgorithm.learn = want
    opa.OnPolicyAlgorithm._bench_timing_sb3_major = major  # type: ignore[attr-defined]
