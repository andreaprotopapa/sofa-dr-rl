"""Evaluate a trained policy

  Examples:
  python test.py --test_env trunkcube-v0 --test_episodes 1 --seed 0 --offline --load_path <run_dir> --test_render
  python test.py --test_env multigaitrobot-v0 --test_episodes 10 --seed 1 --load_path <run_dir> --test_rand_dynamics --distribution_type truncnorm --bounds_path ./BestBounds/MultiGait/gauss_bounds.npy

"""
from pprint import pprint
import argparse
import pdb
import sys
import socket
import os

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import gym
import torch
import wandb
from stable_baselines3.common.env_util import make_vec_env

# import random_envs
from envs.RandomVecEnv import RandomSubprocVecEnv
from stable_baselines3.common.vec_env import SubprocVecEnv
from utils.utils import *
from policy.policy import Policy

from sofagym import *

TRUNKCUBE_LIKE_ENVS = {"trunkcube-v0", "trunkcubeobstacle-v0"}

# SofaGym envs whose constructor accepts config_ext_dict (used to override timer_limit, etc.)
ENVS_SUPPORT_CONFIG_EXT_DICT = frozenset(
    {"trunkcube-v0", "trunkcubeobstacle-v0", "trunkwall-v0"}
)


def shutdown_after_test(policy):
    """Close SB3 / SofaGym envs so the process exits (needed for test_batch sequential runs)."""
    model = getattr(policy, "model", None)
    if model is None:
        return
    env = getattr(model, "env", None)
    if env is not None:
        try:
            env.close()
        except Exception as e:
            print(f"[WARN] model.env.close() failed: {e}", file=sys.stderr)
    plt.close("all")


def main():

    assert args.test_env is not None and args.load_path is not None
    render_enabled = args.test_render or args.save_video
    if render_enabled:
        assert args.now == 1 # rendering/video is meaningful only with one worker
    if args.reduced_sensing and args.test_env not in TRUNKCUBE_LIKE_ENVS:
        raise ValueError(f"Reduced sensing setting implemented only for {sorted(TRUNKCUBE_LIKE_ENVS)}. Got test_env={args.test_env}")
    if args.noisy_setting and args.test_env not in TRUNKCUBE_LIKE_ENVS:
        raise ValueError(f"Noisy setting implemented only for {sorted(TRUNKCUBE_LIKE_ENVS)}. Got test_env={args.test_env}")
    if args.timer_limit is not None:
        if args.timer_limit < 1:
            raise ValueError("--timer_limit must be >= 1")
        if args.test_env not in ENVS_SUPPORT_CONFIG_EXT_DICT:
            raise ValueError(
                f"--timer_limit is only supported for envs that accept config_ext_dict: "
                f"{sorted(ENVS_SUPPORT_CONFIG_EXT_DICT)}. Got test_env={args.test_env!r}."
            )

    pprint(vars(args))
    set_seed(args.seed)

    random_string = get_random_string(5)

    wandb.init(config=vars(args),
             project="SoRo-RL",
             group=(args.test_env+'_test' if args.group is None else args.group),
             #name='SoRo'+('InfOnly' if args.inference_only else '')+'_'+args.algo+'_seed'+str(args.seed)+'_'+random_string,
             name=args.algo+'_seed'+str(args.seed)+'_'+random_string,
             save_code=True,
             tags=None,
             notes=args.notes,
             # mode=('online' if not args.offline else 'disabled'))
             mode='disabled')

    if args.test_env in TRUNKCUBE_LIKE_ENVS:
        _mk = dict(reduced_sensing=args.reduced_sensing, noisy_setting=args.noisy_setting)
        if args.timer_limit is not None:
            _mk["config_ext_dict"] = {"timer_limit": int(args.timer_limit)}
        test_env = gym.make(args.test_env, **_mk)
    else:
        if args.timer_limit is not None:
            test_env = gym.make(
                args.test_env,
                config_ext_dict={"timer_limit": int(args.timer_limit)},
            )
        else:
            test_env = gym.make(args.test_env)

    if args.test_rand_dynamics:
        assert args.bounds_path is not None and args.distribution_type is not None
        print("\nLoading bounds from ", args.bounds_path)
        bounds = list(np.load(args.bounds_path))
        print(pretty_print_bounds(test_env, bounds),'\n')

        if args.test_env in TRUNKCUBE_LIKE_ENVS:
            _ekw = {
                "reduced_sensing": args.reduced_sensing,
                "noisy_setting": args.noisy_setting,
            }
            if args.timer_limit is not None:
                _ekw["config_ext_dict"] = {"timer_limit": int(args.timer_limit)}
            test_env = make_vec_env(
                args.test_env,
                n_envs=args.now,
                seed=args.seed,
                vec_env_cls=RandomSubprocVecEnv,
                env_kwargs=_ekw,
            )
        else:
            _ekw = None
            if args.timer_limit is not None:
                _ekw = {"config_ext_dict": {"timer_limit": int(args.timer_limit)}}
            test_env = make_vec_env(
                args.test_env,
                n_envs=args.now,
                seed=args.seed,
                vec_env_cls=RandomSubprocVecEnv,
                env_kwargs=_ekw,
            )

        if args.distribution_type == "truncnorm":
            wandb.run.summary["gaussian_dr"] = bounds
            test_env.set_dr_distribution(dr_type='truncnorm', distr=bounds)
        elif args.distribution_type == "uniform":
            wandb.run.summary["uniform_dr"] = bounds
            test_env.set_dr_distribution(dr_type='uniform', distr=bounds)
        else:
            raise ValueError('Not implemented distribution')

        test_env.set_dr_training(True)

    """Evaluation on target domain"""
    print('\n\n--- TARGET DOMAIN EVALUATION ---')

    
    size_layer=[]
    for _ in range(args.n_layers):
        size_layer.append(args.n_neurons)

    if args.test_env == "trunkcube-pyrado-v0":
        test_env.evaluation = True
        test_env.env.evaluation = True
    
    #test_env = make_vec_env(args.test_env, n_envs=args.now, seed=args.seed, vec_env_cls=SubprocVecEnv) # , vec_env_cls=RandomSubprocVecEnv
    if os.path.isfile(args.load_path):
        run_path = "."+"/test/"
        create_dirs(run_path)
        load_path=args.load_path
        policy = Policy(algo=args.algo,
                env=test_env,
                device=args.device,
                seed=args.seed,
                lr=args.lr, 
                batch_size=args.batch_size,
                size_layer=size_layer)
        policy.load_state_dict(load_path)
    elif os.path.isdir(args.load_path):
        run_path = args.load_path+"/test/"+get_current_date()+"_"+socket.gethostname()+"_"+random_string+"/"
        create_dirs(run_path)
        load_path  = os.path.join(args.load_path, "best_model.zip")
        assert os.path.exists(load_path), "best_model.zip hasn't been saved because too few evaluations have been performed. Check --eval_freq and -t in train.py"
        policy = Policy(algo=args.algo,
                env=test_env,
                device=args.device,
                seed=args.seed,
                lr=args.lr, 
                batch_size=args.batch_size,
                size_layer=size_layer,
                load_from_pathname=load_path)
    else:
        raise ValueError(f"{args.load_path}: data path is not correct")
    
    print("Best model loaded.\nStart testing.")

    if hasattr(test_env, 'config'):
        test_env.config["save_path"] = run_path
        if args.save_video:
            # Redirect SofaGym video/images to this evaluation run.
            test_env.config["save_path_video"] = os.path.join(run_path, "video")
            test_env.config["save_path_image"] = os.path.join(run_path, "img")
            test_env.config["save_path_results"] = os.path.join(run_path, "data")
            os.makedirs(test_env.config["save_path_video"], exist_ok=True)

    wandb.config.path = run_path
    wandb.config.hostname = socket.gethostname()

    try:
        if args.test_eval:
            mean_reward, std_reward = policy.eval(
                n_eval_episodes=args.test_episodes,
                render=args.test_render,
                save_video=args.save_video,
                save_video_episodes=args.video_episodes,
                video_dir=run_path,
            )
            print('Target reward and stdev:', mean_reward, std_reward)
        else:
            policy.test(
                n_test_episodes=args.test_episodes,
                render=args.test_render,
                save_video=args.save_video,
                save_video_episodes=args.video_episodes,
                video_dir=run_path,
                save_dataset=args.save_dataset,
                save_results=run_path,
                random_dynamics=args.test_rand_dynamics,
                seed=args.seed,
                dropout_prob_3=args.dropout_prob,
                dropout_prob_4=args.dropout_prob,
                filtering_data=args.filtering_data,
                repeat_action=args.repeat_action,
                noisy_data=args.noisy_data,
            )
    finally:
        print("[test.py] Closing environment and releasing resources...", flush=True)
        try:
            shutdown_after_test(policy)
        except Exception as e:
            print(f"[WARN] shutdown_after_test failed: {e}", file=sys.stderr)
        try:
            wandb.finish()
        except Exception as e:
            print(f"[WARN] wandb.finish() failed: {e}", file=sys.stderr)

def pretty_print_bounds(sim_env, phi):
		assert (
				sim_env is not None
				and isinstance(sim_env.dyn_ind_to_name, dict)
			   )

		return '\n'.join([str(sim_env.dyn_ind_to_name[i])+':\t'+str(round(phi[i*2],5))+', '+str(round(phi[i*2+1],5)) for i in range(len(phi)//2)])




def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_env', default=None, type=str, help='Test gym env')
    parser.add_argument('--group', default=None, type=str, help='Wandb run group')
    parser.add_argument('--algo', default='ppo', type=str, help='RL Algo (ppo, sac)')
    parser.add_argument('--lr', default=1e-3, type=float, help='Learning rate')
    parser.add_argument('--batch_size', default=64, type=int, help='Batch size')
    parser.add_argument('--n_layers', default=2, type=int, help='Network number of layers')
    parser.add_argument('--n_neurons', default=128, type=int, help='Network neurons in each layer')
    parser.add_argument('--now', default=1, type=int, help='Number of cpus for parallelization')
    parser.add_argument('--test_episodes', default=1, type=int, help='# episodes for test evaluations')
    parser.add_argument('--test_render', default=False, action='store_true', help='Render test episodes')
    parser.add_argument('--save_video', default=False, action='store_true', help='Save mp4 videos during evaluation (requires rendering)')
    parser.add_argument('--video_episodes', default=1, type=int, help='Number of evaluation episodes to save as video')
    parser.add_argument('--seed', default=0, type=int, help='Random seed')
    parser.add_argument('--device', default='cpu', type=str, help='<cpu,cuda>')
    parser.add_argument('--verbose', default=0, type=int, help='0,1,2')
    parser.add_argument('--notes', default=None, type=str, help='Wandb notes')
    parser.add_argument('--offline', default=True, action='store_true', help='Offline run without wandb')
    parser.add_argument('--load_path', default=None, type=str, help='Path of the model to load')
    parser.add_argument('--test_eval', default=False, action='store_true', help='Use of evaluate_policy')
    parser.add_argument('--save_dataset', default=False, action='store_true', help='Save dataset of observations, actions during each test episode')
    parser.add_argument('--test_rand_dynamics', default=False, action='store_true', help='Test on randomized dynamics')
    parser.add_argument('--distribution_type', default=None, type=str, help='Type of distribution: uniform, truncnorm')
    parser.add_argument('--bounds_path', default=None, type=str, help='Path for bounds to be loaded')
    parser.add_argument('--reduced_sensing', default=False, action='store_true', help='Reduced sensing setting (implemented only for trunkcube env)')
    parser.add_argument('--dropout_prob', default=0.0, type=float, help='Dropout probability of losing a trunk\'s section observation')
    parser.add_argument('--filtering_data', default=False, action='store_true', help='Filtering data of trunk\'s sections')
    parser.add_argument('--repeat_action', default=False, action='store_true', help='Repeat the same action in case of section\'s lost')
    parser.add_argument('--noisy_data', default=False, action='store_true', help='Add gaussian noise to the trunk observations')
    parser.add_argument('--noisy_setting', default=False, action='store_true', help='Obs and actions are noised')
    parser.add_argument(
        '--timer_limit',
        default=None,
        type=int,
        help='Override SofaGym config timer_limit (max env steps per episode). '
        'Only for envs that support config_ext_dict, e.g. trunkcube-v0, trunkcubeobstacle-v0, trunkwall-v0.',
    )
    return parser.parse_args()

args = parse_args()

if __name__ == '__main__':
    main()
