"""RF-DROPO inference and DR policy training on the SOFA soft-robot tasks.

RF-DROPO (Protopapa et al., IJRR 2026) infers a Domain Randomization
distribution from a single offline trajectory; a PPO policy is then trained
with that distribution. See ../configs/README.md for the commands that
reproduce each experiment of the paper.

  Examples:

    # TrunkPush: inference only
    python train_dropo.py --env trunkcube-v0 --data custom --data_path Dataset/TrunkCube/20230208-091408_1episodes.npy \
        -n 1 --budget 5000 --now 10 --inference_only --wandb_mode disabled

    # TrunkPush: policy training from inferred bounds
    python train_dropo.py --env trunkcube-v0 --training_only --bounds_path <run>/best_phi.npy --now 10 --wandb_mode disabled
"""

from pprint import pprint
import argparse
import pdb
import sys
import socket
import os
import warnings
from dataclasses import dataclass, asdict

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import gym
import torch
import wandb
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
import re
import json

from rfdropo import RFDROPO, denormalize_phi
from envs.RandomVecEnv import RandomSubprocVecEnv
from utils.utils import *
from policy.policy import Policy

from sofagym import *


RF_INITIAL_OBS_NOISE_DIMS = 12
TRUNKCUBE_LIKE_ENVS = {"trunkcube-v0", "trunkcubeobstacle-v0"}
RF_INITIAL_CABLE_COUNT = 8


@dataclass
class InitialStatePerturbation:
    cable_offsets: np.ndarray
    seed: int
    settle_steps: int
    nominal_obs: np.ndarray
    perturbed_obs: np.ndarray
    mean_marker_displacement_mm: float
    rms_marker_displacement_mm: float
    max_marker_displacement_mm: float

    def to_serializable_dict(self):
        result = asdict(self)
        result["cable_offsets"] = self.cable_offsets.tolist()
        result["nominal_obs"] = self.nominal_obs.tolist()
        result["perturbed_obs"] = self.perturbed_obs.tolist()
        return result


def _load_rf_initial_obs_noise_var(path):
    if path is None:
        return None
    if not os.path.isfile(path):
        raise ValueError(f"rf_initial_obs_noise_var path does not exist: {path}")

    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        loaded = np.load(path, allow_pickle=False)
    elif ext == ".json":
        with open(path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        if isinstance(loaded, dict):
            if "variance_vector" not in loaded:
                raise ValueError("rf_initial_obs_noise_var .json must contain key 'variance_vector'.")
            loaded = loaded["variance_vector"]
    else:
        raise ValueError(f"Unsupported rf_initial_obs_noise_var file extension '{ext}'. Use .npy or .json.")

    var = np.asarray(loaded, dtype=float)
    if var.ndim != 1:
        raise ValueError(f"rf_initial_obs_noise_var must be a 1D vector. Got shape={var.shape}.")
    if var.shape[0] == 0:
        raise ValueError("rf_initial_obs_noise_var cannot be empty.")
    if np.any(~np.isfinite(var)):
        raise ValueError("rf_initial_obs_noise_var contains non-finite values.")
    if np.any(var < 0.0):
        raise ValueError("rf_initial_obs_noise_var must contain non-negative values only.")
    return var


def _expand_rf_initial_obs_noise_var(var, obs_dim, reduced_sensing):
    if var.shape[0] == obs_dim:
        return var

    if var.shape[0] != RF_INITIAL_OBS_NOISE_DIMS:
        raise ValueError(
            f"rf_initial_obs_noise_var dimension mismatch: expected {RF_INITIAL_OBS_NOISE_DIMS} or {obs_dim}, got {var.shape[0]}."
        )

    if obs_dim < RF_INITIAL_OBS_NOISE_DIMS:
        raise ValueError(
            f"Observation dimension ({obs_dim}) is smaller than RF_INITIAL_OBS_NOISE_DIMS ({RF_INITIAL_OBS_NOISE_DIMS})."
        )

    expanded = np.zeros(obs_dim, dtype=float)
    if reduced_sensing:
        expanded[:RF_INITIAL_OBS_NOISE_DIMS] = var
        return expanded

    # Full TrunkCube sensing: spread the 4x3 variances over 21 trunk points.
    # Mapping requested:
    # points 0..4 -> variance_0, 5..9 -> variance_1, 10..14 -> variance_2, 15..20 -> variance_3.
    trunk_points = 21
    trunk_dim = trunk_points * 3
    if obs_dim < trunk_dim:
        raise ValueError(
            f"Cannot apply non-reduced section mapping with observation dimension {obs_dim}; expected at least {trunk_dim}."
        )

    for point_idx in range(trunk_points):
        if point_idx <= 4:
            section_idx = 0
        elif point_idx <= 9:
            section_idx = 1
        elif point_idx <= 14:
            section_idx = 2
        else:
            section_idx = 3
        expanded[3 * point_idx : 3 * point_idx + 3] = var[3 * section_idx : 3 * section_idx + 3]

    return expanded


def _first_observation(obs):
    obs = np.asarray(obs, dtype=float)
    if obs.ndim == 1:
        return obs.copy()
    if obs.ndim == 2:
        return obs[0].copy()
    raise ValueError(f"Unexpected reset observation shape: {obs.shape}")


def _assert_vectorized_initial_observations_match(obs):
    obs = np.asarray(obs, dtype=float)
    if obs.ndim != 2:
        return
    for i in range(1, obs.shape[0]):
        if not np.allclose(obs[0], obs[i], atol=1e-9, rtol=0.0):
            raise ValueError(
                "Physical initial-state mismatch produced different initial observations "
                f"across vectorized envs: env 0 vs env {i}."
            )


def _marker_displacement_metrics(nominal_obs, perturbed_obs, reduced_sensing):
    nominal_obs = np.asarray(nominal_obs, dtype=float)
    perturbed_obs = np.asarray(perturbed_obs, dtype=float)
    if nominal_obs.shape != perturbed_obs.shape:
        raise ValueError(
            f"Initial observation shapes must match, got {nominal_obs.shape} and {perturbed_obs.shape}."
        )

    marker_dim = 12 if reduced_sensing else 63
    if nominal_obs.shape[0] < marker_dim:
        raise ValueError(
            f"Observation dimension {nominal_obs.shape[0]} is smaller than marker dimension {marker_dim}."
        )

    marker_delta = (perturbed_obs[:marker_dim] - nominal_obs[:marker_dim]).reshape(-1, 3)
    marker_displacements_mm = np.linalg.norm(marker_delta, axis=1)
    return {
        "mean_marker_displacement_mm": float(np.mean(marker_displacements_mm)),
        "rms_marker_displacement_mm": float(np.sqrt(np.mean(marker_displacements_mm ** 2))),
        "max_marker_displacement_mm": float(np.max(marker_displacements_mm)),
    }


def _set_physical_initial_state_mismatch(env, cable_offsets, settle_steps):
    if not hasattr(env, "set_physical_initial_state_mismatch"):
        raise ValueError(
            "The selected environment does not support physical initial-state mismatch. "
            "Expected set_physical_initial_state_mismatch()."
        )
    env.set_physical_initial_state_mismatch(cable_offsets, settle_steps)


def _clear_physical_initial_state_mismatch(env):
    if not hasattr(env, "clear_physical_initial_state_mismatch"):
        raise ValueError(
            "The selected environment does not support clearing physical initial-state mismatch. "
            "Expected clear_physical_initial_state_mismatch()."
        )
    env.clear_physical_initial_state_mismatch()


def _build_initial_state_perturbation(args, env, run_path):
    if args.rf_initial_cable_offset_std is None:
        return None
    if args.env not in TRUNKCUBE_LIKE_ENVS:
        raise ValueError(
            "--rf_initial_cable_offset_std is implemented only for TrunkCube-like SOFA envs. "
            f"Got env={args.env}."
        )

    sigma = float(args.rf_initial_cable_offset_std)
    if sigma < 0.0:
        raise ValueError(f"--rf_initial_cable_offset_std must be >= 0, got {sigma}.")

    settle_steps = int(args.rf_initial_settle_steps)
    if settle_steps < 0:
        raise ValueError(f"--rf_initial_settle_steps must be >= 0, got {settle_steps}.")

    perturbation_seed = args.rf_initial_state_perturbation_seed
    if perturbation_seed is None:
        perturbation_seed = args.seed
    rng = np.random.default_rng(perturbation_seed)
    cable_offsets = rng.normal(loc=0.0, scale=sigma, size=RF_INITIAL_CABLE_COUNT)

    # Compare against the same settled pipeline with zero cable offsets, so the
    # metric isolates cable-offset mismatch instead of passive settling.
    _set_physical_initial_state_mismatch(env, np.zeros(RF_INITIAL_CABLE_COUNT), settle_steps)
    nominal_obs_all = env.reset()
    nominal_obs = _first_observation(nominal_obs_all)

    _set_physical_initial_state_mismatch(env, cable_offsets, settle_steps)
    perturbed_obs_all = env.reset()
    _assert_vectorized_initial_observations_match(perturbed_obs_all)
    perturbed_obs = _first_observation(perturbed_obs_all)

    metrics = _marker_displacement_metrics(
        nominal_obs=nominal_obs,
        perturbed_obs=perturbed_obs,
        reduced_sensing=args.reduced_sensing,
    )
    if sigma == 0.0 and not np.allclose(nominal_obs, perturbed_obs, atol=1e-9, rtol=0.0):
        raise ValueError("Zero physical initial-state perturbation changed the initial observation.")
    if sigma > 0.0 and np.allclose(nominal_obs, perturbed_obs, atol=1e-9, rtol=0.0):
        print(
            "WARNING: Nonzero physical initial-state perturbation did not change the rounded initial observation. "
            "The sampled cable offsets may be below the SOFA/observation sensitivity threshold; "
            "increase --rf_initial_cable_offset_std or --rf_initial_settle_steps."
        )
        print(f"\tsampled cable_offsets: {cable_offsets.tolist()}")

    perturbation = InitialStatePerturbation(
        cable_offsets=cable_offsets,
        seed=int(perturbation_seed),
        settle_steps=settle_steps,
        nominal_obs=nominal_obs,
        perturbed_obs=perturbed_obs,
        **metrics,
    )

    os.makedirs(run_path, exist_ok=True)
    np.save(os.path.join(run_path, "initial_state_perturbation.npy"), perturbation.cable_offsets)
    np.save(os.path.join(run_path, "nominal_initial_observation.npy"), perturbation.nominal_obs)
    np.save(os.path.join(run_path, "perturbed_initial_observation.npy"), perturbation.perturbed_obs)
    with open(os.path.join(run_path, "initial_state_perturbation_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(perturbation.to_serializable_dict(), f, indent=2)

    print("Physical initial-state mismatch:")
    print(f"\tcable_offsets: {perturbation.cable_offsets.tolist()}")
    print(f"\tmean_marker_displacement_mm: {perturbation.mean_marker_displacement_mm}")
    print(f"\trms_marker_displacement_mm: {perturbation.rms_marker_displacement_mm}")
    print(f"\tmax_marker_displacement_mm: {perturbation.max_marker_displacement_mm}")

    return perturbation



def main():

    assert args.env is not None
    assert not(args.resume ^ (args.resume_path is not None and args.resume_wandb is not None))
    if args.rf_initial_cable_offset_std is None and (
        args.rf_initial_state_perturbation_seed is not None
        or args.rf_initial_settle_steps != 0
        or args.debug_initial_state_mismatch
    ):
        raise ValueError(
            "--rf_initial_state_perturbation_seed, --rf_initial_settle_steps, and "
            "--debug_initial_state_mismatch require --rf_initial_cable_offset_std."
        )
    if args.test_env is None:
        args.test_env = args.env
    if (args.unmodeled or args.reduced_sensing or args.noisy_setting) and (
        args.env not in TRUNKCUBE_LIKE_ENVS or args.test_env not in TRUNKCUBE_LIKE_ENVS
    ):
        raise ValueError(
            f"Unmodeled, reduced_sensing and noisy_setting are implemented only for {sorted(TRUNKCUBE_LIKE_ENVS)}. "
            f"Got env={args.env}, test_env={args.test_env}"
        )
    
    torch.set_num_threads(args.now)   

    pprint(vars(args))
    set_seed(args.seed)
    resume_string = re.findall("_([^_]+)?$", args.resume_path)[0] if args.resume_path is not None else None #take the random string of the resume_path
    random_string = get_random_string(5) if not args.resume else resume_string 
    run_id = args.resume_wandb if (args.resume and args.wandb_mode == "online") else wandb.util.generate_id()


    if args.run_path is not None:
        run_path = args.run_path+"/runs/"+str(args.env)+"/"+get_run_name(args)+"_"+random_string+"/"
    else:
        run_path = "runs/"+str(args.env)+"/"+get_run_name(args)+"_"+random_string+"/"
    
    if not args.no_output:
        create_dirs(run_path)
    
    print('\n ===== RUN NAME:', random_string, f' ({run_path}) ===== \n')


    infonly = 'InfOnly_' if args.inference_only else ''
    unmodeled = 'Unmodeled_' if args.unmodeled else ''

    if args.resume and not args.training_only:
        with open(os.path.join(args.resume_path,'wandb_config.json'), 'r') as file:
            wandb_config = json.load(file)
        wandb_config.update(vars(args))

        wandb.init(config=wandb_config,
             id = run_id,
             dir = run_path,
             project="SoRo-RL",
             group=('DROPO_'+unmodeled+args.env+'_train' if args.group is None else args.group),
             name= infonly+args.algo+'_seed'+str(args.seed)+'_'+random_string,
             save_code=True,
             tags=None,
             notes=args.notes,
             mode=(args.wandb_mode),
             resume="allow"
             )
    else:
        wandb.init(config=vars(args),
             id = run_id,
             dir = run_path,
             project="SoRo-RL",
             group=('DROPO_'+unmodeled+args.env+'_train' if args.group is None else args.group),
             name= infonly+args.algo+'_seed'+str(args.seed)+'_'+random_string,
             save_code=True,
             tags=None,
             notes=args.notes,
             mode=(args.wandb_mode),
             resume="allow"
             )
    if args.now > 1:
        if args.env in TRUNKCUBE_LIKE_ENVS:
            env = make_vec_env(args.env, n_envs=args.now, seed=args.seed, vec_env_cls=RandomSubprocVecEnv,
                                env_kwargs={'unmodeled': args.unmodeled, 'reduced_sensing': args.reduced_sensing, 'noisy_setting': args.noisy_setting})
            test_env = gym.make(args.test_env, reduced_sensing=args.reduced_sensing, noisy_setting=args.noisy_setting)
        else:
            env = make_vec_env(args.env, n_envs=args.now, seed=args.seed, vec_env_cls=RandomSubprocVecEnv)
            test_env = gym.make(args.test_env)
    else:
        if args.env in TRUNKCUBE_LIKE_ENVS:
            env = gym.make(args.env, unmodeled=args.unmodeled, reduced_sensing=args.reduced_sensing, noisy_setting=args.noisy_setting)
        else:
            env = gym.make(args.env)

        if args.test_env in TRUNKCUBE_LIKE_ENVS:
            test_env = gym.make(args.test_env, reduced_sensing=args.reduced_sensing, noisy_setting=args.noisy_setting)
        else:
            test_env = gym.make(args.test_env)


    unmodeled_str=""

    if unmodeled:
        env_config = env.get_attr('config')[0] if hasattr(env, "get_attr") else env.config
        for p in env_config["unmodeled_param"]:
            unmodeled_str += f'{p}: {env_config[p+"_init"]}\n'
        wandb.config.unmodeled_param = unmodeled_str
        print("Unmodeled params:")
        print("\t"+unmodeled_str)
    if args.reduced_sensing:
        print("Reduced sensing setting")

    target_task = env.get_task()
    print('Action space:', env.action_space)
    print('State space:', env.observation_space)
    print('Target dynamics:', target_task)

    if not args.resume:
        wandb.config.path = run_path
        wandb.config.hostname = socket.gethostname()
        wandb.config.target_task = target_task

    if not args.training_only:

        if args.data == 'random': # Collect data randomly
            # T = collect_offline_data(env=test_env, n=args.n_trajectories)
            T = collect_offline_data_clipping(env=test_env, n=args.n_trajectories, clipping=args.clipping, env_name=args.test_env, save_dataset=True)

        elif args.data == 'off_policy': # Collect data with external policy
            # policy = Policy(algo=args.algo, env=test_env, load_from_pathname=args.off_policy, device=args.device, seed=args.seed)
            policy = Policy(algo=args.algo, env=test_env, device=args.device, seed=args.seed)
            policy.load_state_dict(args.off_policy)
            # T = collect_offline_data(env=test_env, n=args.n_trajectories, policy=policy)
            T = collect_offline_data_clipping(env=test_env, n=args.n_trajectories, policy=policy, clipping=args.clipping, env_name=args.test_env)

        elif args.data == 'custom': # Custom offline dataset
            if os.path.isfile(args.data_path):
                T = load_data_from_file(args.data_path)
            elif os.path.isdir(args.data_path):
                T = load_data_from_dir(args.data_path)
            else:
                raise ValueError(f"{args.data_path}: data path is not correct")

        else:
            raise ValueError(f"Unsupported args.data parameter: {args.data}")
        if T['actions'].ndim == 1:
            T['actions'] = T['actions'].reshape((len(T['actions']),1))
        wandb.config.n_transitions = T['observations'].shape[0]
        rf_initial_obs_noise_var = _load_rf_initial_obs_noise_var(args.rf_initial_obs_noise_var_path)
        if rf_initial_obs_noise_var is not None:
            obs_dim = T['observations'].shape[1]
            rf_initial_obs_noise_var = _expand_rf_initial_obs_noise_var(
                var=rf_initial_obs_noise_var,
                obs_dim=obs_dim,
                reduced_sensing=args.reduced_sensing,
            )
        if rf_initial_obs_noise_var is not None:
            wandb.config.update({"rf_initial_obs_noise_var_path": args.rf_initial_obs_noise_var_path}, allow_val_change=True)
            wandb.config.update({"rf_initial_obs_noise_dims_input": RF_INITIAL_OBS_NOISE_DIMS}, allow_val_change=True)
            wandb.config.update({"rf_initial_obs_noise_var_expanded_dim": int(rf_initial_obs_noise_var.shape[0])}, allow_val_change=True)
            wandb.config.update({"rf_initial_obs_noise_var": rf_initial_obs_noise_var.tolist()}, allow_val_change=True)

        target_observations_before_mismatch = np.copy(T['observations'])
        initial_state_perturbation = _build_initial_state_perturbation(args=args, env=env, run_path=run_path)
        if not np.array_equal(target_observations_before_mismatch, T['observations']):
            raise ValueError("Physical initial-state mismatch modified the target offline observations.")
        if initial_state_perturbation is not None:
            perturbation_config = initial_state_perturbation.to_serializable_dict()
            wandb.config.update({"physical_initial_state_mismatch": perturbation_config}, allow_val_change=True)
            wandb.run.summary["physical_initial_state_mismatch"] = perturbation_config

        rfdropo = RFDROPO(sim_env=env,
                          t_length=None,
                          scaling=args.scaling,
                          seed=args.seed,
                          clip_state=args.clip_state,
                          schedule=args.schedule,
                          alpha=args.alpha,
                          gamma_min=args.gamma_min,
                          gamma_alpha=args.gamma_alpha,
                          normalize_discount_weights=args.normalize_discount_weights)

        # Load target offline dataset
        rfdropo.set_offline_dataset(T, n=args.n_trajectories)

        # Run RF-DROPO
        (best_phi,
         best_score,
         mse,
         elapsed_min) = rfdropo.optimize_dynamics_distribution_resetfree(opt='cma',
                                                                       budget=args.budget,
                                                                       additive_variance=args.additive_variance,
                                                                       epsilon=args.epsilon,
                                                                       rf_initial_obs_noise_var=rf_initial_obs_noise_var,
                                                                       initial_state_perturbation=initial_state_perturbation,
                                                                       sample_size=args.sample_size,
                                                                       now=args.now,
                                                                       normalize=args.normalize,
                                                                       logstdevs=args.logstdevs,
                                                                       clip_episode_length=args.clip_episode_length,
                                                                       wandb=wandb,
                                                                       run_path=run_path,
                                                                       output_prefix=unmodeled,
                                                                       resume=args.resume,
                                                                       resume_path=args.resume_path,
                                                                       debug_initial_state_mismatch=args.debug_initial_state_mismatch)
        elapsed = elapsed_min * 60

        """
            OUTPUT RESULTS
        """

        output_results(rfdropo, args, best_phi, target_task, best_score, mse, elapsed)

        if not args.no_output:  # Output results to file
            # make_dir(args.output_dir)

            filename = 'RF-DROPO_'+str(args.env)+'_n'+str(args.n_trajectories)+'_'+datetime.now().strftime("%Y%m%d_%H-%M-%S")+'.txt'
            with open(os.path.join(run_path, filename), 'a', encoding='utf-8') as file:
                output_results(rfdropo, args, best_phi, target_task, best_score, mse, elapsed, file=file)

        np.save(run_path+unmodeled+"best_phi.npy", best_phi)
    else:
        assert args.bounds_path is not None
        print("\nLoading best bounds from ", args.bounds_path)
        best_phi = list(np.load(args.bounds_path))
        if args.normalized_phi:
            print('Normalized means and st.devs:\n---------------')
            print(pretty_print_bounds(env, best_phi),'\n')
            min_task, max_task = env.get_task_search_bounds()
            best_phi = denormalize_phi(best_phi, min_task, max_task, logstdevs=args.logstdevs)
        print('Means and st.devs:\n---------------')
        print(pretty_print_bounds(env, best_phi),'\n')
    wandb.run.summary["best_phi"] = best_phi

    if not args.inference_only:
        if args.env in TRUNKCUBE_LIKE_ENVS:
            env = make_vec_env(args.env, n_envs=args.now, seed=args.seed, vec_env_cls=RandomSubprocVecEnv, env_kwargs={'unmodeled': args.unmodeled, 'reduced_sensing': args.reduced_sensing, 'noisy_setting': args.noisy_setting})
        else:
            env = make_vec_env(args.env, n_envs=args.now, seed=args.seed, vec_env_cls=RandomSubprocVecEnv)

        env.set_dr_distribution(dr_type='truncnorm', distr=best_phi)
        env.set_dr_training(True)
        size_layer=[]
        for _ in range(args.n_layers):
            size_layer.append(args.n_neurons)

        if args.resume:
            ckpt = os.listdir(os.path.join(args.resume_path, "logs"))[0]
            load_path  = os.path.join(args.resume_path, "logs", ckpt)
            assert os.path.exists(load_path), "model_ckpt_*_steps.zip hasn't been found"
            policy = Policy(algo=args.algo, 
                            env=env, 
                            lr=args.lr, 
                            batch_size=args.batch_size,
                            size_layer=size_layer,
                            device=args.device, 
                            seed=args.seed, 
                            load_from_pathname=load_path,
                            reset_num_timesteps=False)
            n_previous_steps = policy.model.num_timesteps
            policy.model.num_timesteps = n_previous_steps - args.eval_freq
            print(f"Checkpoint model loaded.\nResume training from step {n_previous_steps}.")
        else:

            policy = Policy(algo=args.algo,
                        env=env,
                        lr=args.lr,
                        batch_size=args.batch_size,
                        size_layer=size_layer,
                        device=args.device,
                        seed=args.seed)

        print('--- Policy training start ---')
        mean_reward, std_reward, best_policy, which_one = policy.train(timesteps=args.timesteps,
                                                                       stopAtRewardThreshold=args.reward_threshold,
                                                                       n_eval_episodes=args.eval_episodes,
                                                                       eval_freq=args.eval_freq,
                                                                       best_model_save_path=run_path,
                                                                       return_best_model=True)

        env.set_dr_training(False)

        policy.save_state_dict(run_path+"final_model.pth")
        policy.save_full_state(run_path+"final_full_state.zip")
        print('--- Policy training done ----')

        print('\n\nMean reward and stdev:', mean_reward, std_reward)

        wandb.run.summary["train_mean_reward"] = mean_reward
        wandb.run.summary["train_std_reward"] = std_reward
        wandb.run.summary["which_best_model"] = which_one

        torch.save(best_policy, run_path+"overall_best.pth")
        wandb.save(run_path+"overall_best.pth")


        """Evaluation on target domain"""
        print('\n\n--- TARGET DOMAIN EVALUATION ---')
                
        if args.test_env in TRUNKCUBE_LIKE_ENVS:
            test_env = make_vec_env(args.test_env, n_envs=args.now, seed=args.seed, vec_env_cls=RandomSubprocVecEnv, env_kwargs={'reduced_sensing': args.reduced_sensing, 'noisy_setting': args.noisy_setting})
        else:
            test_env = make_vec_env(args.test_env, n_envs=args.now, seed=args.seed, vec_env_cls=RandomSubprocVecEnv)

        policy = Policy(algo=args.algo,
                    env=test_env,
                    device=args.device,
                    seed=args.seed,
                    lr=args.lr,
                    batch_size=args.batch_size,
                    size_layer=size_layer
                    )
        policy.load_state_dict(best_policy)

        mean_reward, std_reward = policy.eval(n_eval_episodes=args.test_episodes)
        print('Target reward and stdev:', mean_reward, std_reward)

        wandb.run.summary["target_mean_reward"] = mean_reward
        wandb.run.summary["target_std_reward"] = std_reward


    wandb.finish()

def pretty_print_bounds(env, phi):
    names = env.get_attr('dyn_ind_to_name')[0] if hasattr(env, 'get_attr') else env.dyn_ind_to_name
    return '\n'.join(f'{names[i]}:\t{round(phi[2*i], 5)}, {round(phi[2*i+1], 5)}' for i in range(len(phi)//2))


def output_results(dropo, args, best_phi, gt, best_score, mse, elapsed, file=None):
    print('\n-----------', file=file)
    print('RESULTS\n', file=file)
    print('ARGS:', vars(args), '\n\n', file=file)

    print('GROUND TRUTH dynamics parameters:', gt, '\n', file=file)

    print('Best means and st.devs:\n---------------', file=file)
    print(dropo.pretty_print_bounds(best_phi),'\n', file=file)
    print('Best score (log likelihood):', best_score, file=file)

    # print('MSE:', dropo.MSE_trajectories(dropo.get_means(best_phi)), file=file)
    print('Elapsed:', round(elapsed/60, 4), 'min', file=file)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--env', default='trunkcube-v0', type=str, help='Train gym env')
    parser.add_argument('--test_env', default=None, type=str, help='Test gym env')
    parser.add_argument('--group', default=None, type=str, help='Wandb run group')
    parser.add_argument('--algo', default='ppo', type=str, help='RL Algo (ppo, sac)')
    parser.add_argument('--lr', default=1e-4, type=float, help='Learning rate')
    parser.add_argument('--batch_size', default=144, type=int, help='Batch size')
    parser.add_argument('--n_layers', default=3, type=int, help='Network number of layers')
    parser.add_argument('--n_neurons', default=512, type=int, help='Network neurons in each layer')
    parser.add_argument('--now', default=1, type=int, help='Number of cpus for parallelization (Default: 1 => no parallelization)')
    parser.add_argument('--timesteps', '-t', default=2000000, type=int, help='Training timesteps')
    parser.add_argument('--reward_threshold', default=False, action='store_true', help='Stop at reward threshold')
    parser.add_argument('--eval_freq', default=10000, type=int, help='timesteps frequency for training evaluations')
    parser.add_argument('--eval_episodes', default=50, type=int, help='# episodes for training evaluations')
    parser.add_argument('--test_episodes', default=100, type=int, help='# episodes for test evaluations')
    parser.add_argument('--test_render', default=False, action='store_true', help='Render test episodes')
    parser.add_argument('--seed', default=0, type=int, help='Random seed')
    parser.add_argument('--device', default='cpu', type=str, help='<cpu,cuda>')
    parser.add_argument('--verbose', default=0, type=int, help='0,1,2')
    parser.add_argument('--notes', default=None, type=str, help='Wandb notes')
    parser.add_argument('--wandb_mode', default='online', type=str, help='Wandb mode: online (default), offline, disabled')
    parser.add_argument('--resume', default=False, action='store_true', help='Resume from previous training ckpt')
    parser.add_argument('--resume_path', default=None, type=str, help='Path for the ckpt training')
    parser.add_argument('--resume_wandb', default=None, type=str, help='Run ID of wandb previous run (e.g., \'wandb/run-date_time-ID\')')
    parser.add_argument('--run_path', default=None, type=str, help='Path for saving run results')

    parser.add_argument("--n_trajectories", "-n", type=int, default=None, help="Number of target trajectories in the target dataset to consider")
    parser.add_argument('--data', default='custom', type=str, help='Offline data collection method [random, off_policy, custom]')
    parser.add_argument('--data_path', default=None, type=str, help='Path to custom offline dataset')
    parser.add_argument('--off_policy', default=None, type=str, help='Path to model for data collection off-policy')
    parser.add_argument("--budget", type=int, default=5000, help="Number of CMA-ES evaluations (Default: 5000)")
    parser.add_argument('--inference_only', default=False, action='store_true', help='Avoid policy training')
    parser.add_argument('--clipping', default=None, type=int, help='Clipping the real-world rollout at <clipping> state-transitions')
    parser.add_argument('--initial_info_only', default=True, action='store_true', help='Reset state only once while computing obj. function. - Always set to TRUE')
    parser.add_argument('--training_only', default=False, action='store_true', help='Avoid dynamics inference')
    parser.add_argument('--bounds_path', default=None, type=str, help='Path for best bounds to be loaded')

    parser.add_argument('--unmodeled', default=None, type=str, help='Unmodeled setting (implemented only for trunkcube env): <PARAMETER>-<VALUE>, e.g. YM-3600 or PR-0.449')

    parser.add_argument('--reduced_sensing', default=False, action='store_true', help='Reduced sensing setting (implemented only for trunkcube env)')
    parser.add_argument('--noisy_setting', default=False, action='store_true', help='Obs and actions are noised')
    parser.add_argument('--no_output', default=False, action='store_true', help='DO NOT save output results of the optimization')

    parser.add_argument('--additive_variance', default=True, action='store_true', help='RECOMMENDED. Add value --epsilon to the diagonal of the cov_matrix to regularize the next-state distribution inference')
    parser.add_argument('--normalize', default=True, action='store_true', help='RECOMMENDED. Normalize dynamics search space to [0,4] as a regularization for CMA-ES.')
    parser.add_argument('--normalized_phi', default=False, action='store_true', help='Loaded best phi is still normalized (and must be denormalized for training)')
    parser.add_argument('--logstdevs', default=True, action='store_true', help='RECOMMENDED. Optimize stdevs in log space')
    parser.add_argument("--epsilon", "-eps", type=float, default=1.0e-4, help="Additive variance epsilon of the next-state distribution (Eq. 3). Paper: 1e-4")
    parser.add_argument('--scaling', default=False, action='store_true', help='Scaling each state dimension')
    parser.add_argument("--sample_size", "-ss", type=int, default=100, help="Monte Carlo samples K per likelihood estimate (Default: 100)")
    parser.add_argument("--clip_episode_length", type=int, default=None, help="If set, clip episode length to this value.")
    parser.add_argument('--rf_initial_obs_noise_var_path', default=None, type=str, help='Optional .npy/.json variance vector: Gaussian noise added to the recorded initial observation (Sim2Real, Sec. 5.4). Does not modify the simulator state.')
    parser.add_argument('--rf_initial_cable_offset_std', default=None, type=float, help='Initial-state mismatch (Sec. 5.3.6): std of one fixed Gaussian offset per TrunkCube cable, sampled once per inference seed.')
    parser.add_argument('--rf_initial_state_perturbation_seed', default=None, type=int, help='Seed for the initial-state mismatch. Defaults to --seed.')
    parser.add_argument('--rf_initial_settle_steps', default=0, type=int, help='Number of SOFA dt steps to settle after applying the initial cable offsets.')
    parser.add_argument('--debug_initial_state_mismatch', default=False, action='store_true', help='Evaluate one fixed phi with and without the initial-state mismatch to check its effect on the likelihood.')
    parser.add_argument('--schedule', type=str, choices=['horizon', 'none', 'discount', 'horizon_discount'], default='horizon',
                        help="Horizon scheduling (Sec. 4.3): 'horizon' (paper default) grows the likelihood horizon from 1 to T; "
                             "'none' uses the whole trajectory from the first iteration ('No scheduling', Sec. 5.3.4). "
                             "'discount' and 'horizon_discount' are experimental and not used in the paper.")
    parser.add_argument('--alpha', type=float, default=1.0, help='Horizon growth rate alpha (Eq. 4). Default: 1.0. With alpha=1, the horizon reaches 90%% of T at half of the iterations.')
    parser.add_argument('--gamma_min', type=float, default=0.98, help='Experimental discount schedule: initial discount factor.')
    parser.add_argument('--gamma_alpha', type=float, default=1.0, help='Experimental discount schedule: growth rate.')
    parser.add_argument('--normalize_discount_weights', action='store_true', help='Experimental discount schedule: normalize weights to mean 1.')
    parser.add_argument('--clip_state', default=None, type=int, help='Clipping the dimensionality of the observation space (for Trunk and TrunkCube envs)')


    args = parser.parse_args()

    if not 0.0 < args.gamma_min <= 1.0:
        raise ValueError("--gamma_min must satisfy 0 < gamma_min <= 1.")
    if args.gamma_alpha <= 0.0:
        raise ValueError("--gamma_alpha must be positive.")
    if args.alpha <= 0.0:
        raise ValueError("--alpha must be positive.")

    return args


args = parse_args()

if __name__ == '__main__':
    main()
