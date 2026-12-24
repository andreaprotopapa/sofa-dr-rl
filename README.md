# SOFA-DR-RL: Domain Randomization for Soft Robots in SOFA

This repository contains the SOFA soft-robot tasks, Domain Randomization (DR) tools and RL training code of two papers:

- **RF-DROPO: Data-Efficient Adaptive Domain Randomization for Zero-Shot Sim-to-Real Transfer of Soft Robot Control Policies**
  Andrea Protopapa, Gabriele Tiboni, Julien Vandaele, Tatiana Tommasi, Raffaello Camoriano, Christian Duriez, Giuseppe Averta. *The International Journal of Robotics Research (IJRR)*, 2026.
  [Project page](https://andreaprotopapa.github.io/rfdropo/) / [arXiv](https://arxiv.org/abs/2612.34831). See [RF-DROPO (IJRR 2026)](#rf-dropo-ijrr-2026) below.
- **Domain Randomization for Robust, Affordable and Effective Closed-loop Control of Soft Robots**
  Gabriele Tiboni, Andrea Protopapa, Tatiana Tommasi, Giuseppe Averta. IROS 2023.
  [Preprint](https://arxiv.org/abs/2303.04136) / [Website](https://andreaprotopapa.github.io/dr-soro/). The exact code of that paper is tagged [`iros2023`](https://github.com/andreaprotopapa/sofa-dr-rl/tree/iros2023).

Related repositories:
- [rf-dropo](https://github.com/andreaprotopapa/rf-dropo): the RF-DROPO algorithm, as a standalone Python package used by this repository.
- [genesis-worm](https://github.com/andreaprotopapa/genesis-worm): the Worm locomotion task of the IJRR paper (Genesis MPM).

## Abstract (IROS 2023)
Soft robots are gaining popularity due to their safety and adaptability, and the SOFA Framework plays a crucial role in this field by enhancing soft robot modeling and simulation. However, modeling complexity, often approximated, challenges the efficacy of reinforcement learning (RL) in real-world scenarios due to a significant domain gap between simulations and physical platforms.

In this work, we leverage the [SOFA simulation platform](https://github.com/sofa-framework/sofa) to demonstrate how Domain Randomization (DR) enhances RL policies for soft robots. Our approach improves robustness against unknown dynamics parameters and drastically reduces training time by using simplified dynamic models. We introduce an algorithmic extension for offline adaptive domain randomization (RF-DROPO) to facilitate sim-to-real transfer of soft-robot policies. Our method accurately infers complex dynamics parameters and trains robust policies that transfer to the target domain, especially for contact-reach tasks like cube manipulation. 

All DR-compatible benchmark tasks and our method's implementation are accessible as a user-friendly extension of the [SofaGym](https://github.com/SofaDefrost/SofaGym) framework. This software toolkit includes essential elements for applying Domain Randomization to any SOFA scene within a [Gym](https://github.com/openai/gym) environment, using the [Stable Baselines3](https://github.com/DLR-RM/stable-baselines3) (SB3) library for Reinforcement Learning training, allowing for the creation of multiparametric SOFA scenes and training control policies capable of achieving Sim2Real transfer. Example scenes are provided to guide users in effectively incorporating SOFA simulations and training learning algorithms.

<p align="center">
  <img src=https://github.com/andreaprotopapa/sofa-dr-rl/assets/44071949/670be649-b3fa-4b34-b715-41d4ad8688b4 alt="Offline Adaptive DR paradigm for soft robots." width="700"/>
</p>

## Table of Contents
1. [Installation](#installation)
2. [Quick Start](#quick-start)
3. [RF-DROPO (IJRR 2026)](#rf-dropo-ijrr-2026)
4. [Details](#details)
5. [Examples (IROS 2023)](#examples)
6. [Troubleshooting](#troubleshooting)
7. [Citing](#citing)

## Installation
### Requirements
- [Python 3.8](https://www.python.org/downloads/release/python-3810/) +
- Tested on:
	- Ubuntu 20.04 with Python 3.8.10
	- gcc-9, g++-9
	- SOFA v22.06
- For installing **SOFA v22.06**, you can choose between:
  - [SOFA v22.06 binaries installation](https://github.com/sofa-framework/sofa/releases/tag/v22.06.00) (faster option)
  - [Build and compile SOFA v22.06](https://www.sofa-framework.org/community/doc/getting-started/build/linux/)
- Mandatory plugins:
    * [SofaPython3](https://github.com/sofa-framework/SofaPython3)
    * [BeamAdapter](https://github.com/sofa-framework/BeamAdapter)
    * [STLIB](https://github.com/SofaDefrost/STLIB)
    * [SoftRobots](https://github.com/SofaDefrost/SoftRobots)
    * [ModelOrderReduction](https://github.com/SofaDefrost/ModelOrderReduction)
    * [Cosserat](https://github.com/SofaDefrost/plugin.Cosserat)
    * Note: [Plugins installation](https://www.sofa-framework.org/community/doc/plugins/build-a-plugin-from-sources/#in-tree-build) with a in-tree build is preferred.

### Install modules and requirements
Our toolkit currently works with `gym` v0.21.0 and `stable-baselines3` v1.6.2.

**Mandatory** - You need to install python packages and the `sofagym` module for using and testing our framework:
```
pip install setuptools==65.5.0 "wheel<0.40.0"
pip install torch --extra-index-url https://download.pytorch.org/whl/cpu
pip install -r ./required_python_libs.txt
pip install -e ./sofagym
```
**RF-DROPO** is installed as a package from [rf-dropo](https://github.com/andreaprotopapa/rf-dropo) by `required_python_libs.txt` (or `pip install git+https://github.com/andreaprotopapa/rf-dropo.git`).

**Optional** - **BayesSim** (IROS 2023 baseline, internally deployed in `./sb3-gym-soro/methods`)
```
pip install -r ./sb3-gym-soro/methods/bayessim-replay/delfi/required_python_libs.txt
pip install -e ./sb3-gym-soro/methods/bayessim-replay/delfi
pip install -r ./sb3-gym-soro/methods/bayessim-replay/required_python_libs.txt
pip install -e ./sb3-gym-soro/methods/bayessim-replay
```

## Quick Start
To make SofaGym able to run SOFA, you need to set some enviromental variables:
```python
export PYTHONPATH=<path>/<to>/<python3>/<site-packages>:$PYTHONPATH
export PYTHONPATH=<path>/<to>/<sofa-dr-rl>/sofagym/stlib3:$PYTHONPATH
export SOFA_ROOT=<path>/<to>/<sofa>/<build>
```
For example, if you have installed SOFA binaries, you should launch something similar to:
```python
export PYTHONPATH=~/SOFA/v22.06.00/plugins/SofaPython3/lib/python3/site-packages:$PYTHONPATH
export PYTHONPATH=~/code/sofa-dr-rl/sofagym/stlib3:$PYTHONPATH
export SOFA_ROOT=~/SOFA/v22.06.00
```
This software toolkit is organized in two main parts, described as follows:
- **sb3-gym-soro** contains all the code for RL training algorithms, with the use of Domain Randomization techinques. 
Work inside this directory for any experiment and test.
- **sofagym** contains the API provided by [SofaGym](https://github.com/SofaDefrost/SofaGym) for creating standard Gym enviroments for Soft Robots interfaced with the SOFA simulator. This toolkit has been extended for integrating Domain Randomization techinques.

Test this implementation on the *TrunkCube* Gym environment with `sb3-gym-soro/test.py`. This script shows the result of a trained policy using RF-DROPO as DR method for the *TrunkPush* task.
```
cd sb3-gym-soro
python test.py --test_env trunkcube-v0 --offline --test_render
```
See below for more examples on testing the toolkit, in the [Examples section](https://github.com/andreaprotopapa/sofa-dr-rl/tree/main#examples).

### Features
- Gym environments for Soft Robots with Domain Randomization support: *TrunkReach*, *TrunkPush*, *TrunkPushObstacle*, *TrunkLift*, and *Multigait*
  - Unmodeled variant for the *TrunkPush* environment
- DR parametric distributions: uniform, normal, truncnormal
- Automatic sampling of new dynamics when `env.reset()` is called
- DR inference methods: *RF-DROPO* ([rf-dropo](https://github.com/andreaprotopapa/rf-dropo) package), *BayesSim*
  
### Environments
| Gym name          | task                                                             | dim $\xi$ | $\xi$                                                                                                    | unmodeled variant |
|-------------------|------------------------------------------------------------------|-----------|----------------------------------------------------------------------------------------------------------|-------------------|
|`trunk-v0`         | *TrunkReach*: reach a target goal position                       | 3         | Trunk Mass, Poisson Ratio, Young's Modulus                                                               | -                 |
|`trunkcube-v0`     | *TrunkPush*: push a cube to a target goal position               | 5         | Cube Mass, Friction Coefficient, Trunk Mass, Poisson Ratio, Young's Modulus                              | yes               |
|`trunkcubeobstacle-v0`| *TrunkPushObstacle*: push a cube to a target goal position around an obstacle | 5 | Cube Mass, Friction Coefficient, Trunk Mass, Poisson Ratio, Young's Modulus | yes |
|`trunkwall-v0`     | *TrunkLift*: lift a flat object in the presence of a nearby wall | 1         | Wall Position                                                                                            | -                 |
|`multigaitrobot-v0`| *Multigait*: walking forward with the highest speed              | 3         | Multigait mass, PDMS Poisson Ratio, PDMS Young's Modulus, EcoFlex Poisson Ratio, EcoFlex Young's Modulus | -                 |


where $\xi \in \mathbb{R}^{dim \ \xi}$ is the dynamics parameter vector. The unmodeled variants represent under-modeled parameterizations of the environments where dynamics parameters not included are misidentified by 20% (read more in Sec. V-B of our [work](https://arxiv.org/abs/2303.04136)).

### Getting Started
Inside  **sb3-gym-soro**, the workflow of each training pipeline follows this skeleton:
```
import gym
from sofagym import *

env = gym.make('trunkcube-v0')

env.set_dr_distribution(dr_type='truncnorm', distr=[0.06, 0.004, 0.30, 0.0015, 0.52, 0.003, 0.45, 0.0004, 5557.07, 2.44])  # Randomize dynamics parameters following a truncated normal distribution
env.set_dr_training(True)

# ... train a policy

env.set_dr_training(False)

# ... evaluate policy in non-randomized env
```

## RF-DROPO (IJRR 2026)

RF-DROPO infers a DR distribution over the simulator's dynamics parameters from as little as a single real-world trajectory, by replaying the recorded actions open-loop from the known initial state (no intermediate resets). The algorithm lives in the [rf-dropo](https://github.com/andreaprotopapa/rf-dropo) package; this repository provides the SOFA tasks and the experiment scripts.

All commands run from `sb3-gym-soro/`. Every experiment has two stages: inference (`train_dropo.py --inference_only`, writes `best_phi.npy` in the run folder) and policy training with the inferred distribution (`train_dropo.py --training_only --bounds_path <run>/best_phi.npy`). Omitting both flags runs them one after the other. Evaluate a trained policy with `test.py --load_path <run>`.

### Settings used in the paper
- RF-DROPO: CMA-ES with `--budget 5000`, `--sample_size 100` (K), `-eps 1e-4` (ϵ), horizon scheduling with `--alpha 1`, a single target trajectory of T = 100 transitions (`-n 1`), normalized search space. These are the script defaults; the paper's runs used `--now 25` parallel environments.
- PPO: 2M timesteps (`-t 2000000`), learning rate `1e-4`, mini-batches of 144, 3 hidden layers of 512 units (script defaults).
- 5 seeds per method (`--seed 0..4`).

### Tasks
| Gym name | Task | Inferred parameters ξ |
|---|---|---|
| `trunk-v0` | *TrunkReach* | Trunk mass, Poisson's ratio, Young's modulus |
| `trunkcube-v0` | *TrunkPush* | Cube mass, friction coefficient, Trunk mass, Poisson's ratio, Young's modulus |
| `trunkcubeobstacle-v0` | *TrunkPushObstacle* | as TrunkPush; the obstacle is not modeled during inference |

Nominal values and search ranges (Table 2 of the paper) are in each environment's `*_random_config.json`.

### Experiments
| Paper | Experiment | Command (from `sb3-gym-soro/`) |
|---|---|---|
| Table 3, Fig. 4 | TrunkReach | `python train_dropo.py --env trunk-v0 --data custom --data_path Dataset/Trunk/20230226-224134_1trajectories.npy -n 1 --seed 0 --now 25 --run_path runs/trunkreach --wandb_mode disabled` |
| Table 3, Fig. 5, 6 | TrunkPush | `python train_dropo.py --env trunkcube-v0 --data custom --data_path Dataset/TrunkCube/20230208-091408_1episodes.npy -n 1 --seed 0 --now 25 --run_path runs/trunkpush --wandb_mode disabled` |
| Fig. 7 | TrunkPushObstacle | infer on TrunkPush as above (`--inference_only`), then `python train_dropo.py --env trunkcubeobstacle-v0 --training_only --bounds_path <trunkpush_run>/best_phi.npy --seed 0 --now 25 --run_path runs/trunkpushobstacle --wandb_mode disabled` |
| Fig. 8 | Young's modulus misspecification | TrunkPush command with `--unmodeled YM-<value>`, value in {3150, 3600, 4050, 4950, 5400, 5850} |
| Fig. 9 | Poisson's ratio misspecification | TrunkPush command with `--unmodeled PR-<value>`, value in {0.4365, 0.4455, 0.44775, 0.449, 0.4499, 0.4501, 0.451, 0.45225, 0.4545} |
| Fig. 10 | Horizon growth rate | TrunkPush inference with `--alpha` in {0.25, 0.5, 1, 1.5, 2} |
| Fig. 11 | No horizon scheduling | TrunkPush inference with `--schedule none` |
| Fig. 12 | Trajectory length | TrunkPush inference with `--clip_episode_length` T ≤ 100 (e.g. 10; also `Dataset/TrunkCube/20230208-091408_1episodes_truncated_10.npy`) |
| Fig. 13 | Initial-state mismatch | TrunkPush inference with `--rf_initial_cable_offset_std` in {0, 0.0151875, 0.030375, 0.06075, 0.243} (σ_c ∈ {0, b/16, b/8, b/4, b}, b = 0.243 mm) and `-eps` in {1e-4, 1e-3, 1e-2} |
| Sec. 5.4, Fig. 16-19 | Sim2Real on the real Trunk | inference on a real trajectory with reduced sensing, e.g. `python train_dropo.py --env trunkcube-v0 --reduced_sensing --data custom --data_path optitrack_data/AKLWI2_collected_data_20250618-163435_filtered.npy -n 1 --rf_initial_obs_noise_var_path optitrack_data/initial_obs_variance.npy --now 25 --run_path runs/sim2real --wandb_mode disabled`; deploy with `real_deployment/closed_loop_control.py` |
| Appendix I | Compute breakdown | `python bench_sofa_compute.py --dropo-dataset Dataset/TrunkCube/20230208-091408_1episodes.npy --now 25` |

UDR (`train_udr.py`) and the oracle policy trained on the nominal parameters (`train.py`) are also included. The BayesSim and NPDR baselines of the IJRR paper are not part of this repository.

### Real robot
- `sb3-gym-soro/optitrack_data/`: the real Trunk trajectories recorded with OptiTrack (raw `.csv`, converted `.npy`, UKF-filtered `_filtered.npy`) and the initial-observation variance (`initial_obs_variance.*`, from `compute_initial_obs_variance.py`). `create_dataset.py` converts a recording into an RF-DROPO dataset.
- `real_deployment/`: open-loop data collection (`open_loop_control.py`) and closed-loop policy execution (`closed_loop_control.py`) with OptiTrack (NatNet) and an Arduino driving the cables. Pass `--port`, `--server_ip` and `--local_ip` for your setup.

### Figures
`visualizations/` contains the scripts and result data for the paper's figures (run them from that folder; add `--save_plot True --savedir <dir>` to save a PDF):

| Script | Figure |
|---|---|
| `boxplot_trunkreach.py`, `statistical_analysis_trunkreach.py` | Fig. 4 and the statistical tests of Appendix G |
| `boxplot_trunkpush.py` | Fig. 5 |
| `groupedboxplot_trunkpush_unm_YM_multi.py`, `groupedboxplot_trunkpush_unm_PR_multi.py` | Fig. 8, 9 |
| `dataEfficiency_comparison.py` | Fig. 12 |
| `real_exps_successrate_vs_threshold.py`, `real_exps_violin_trunkpush.py`, `real_exps_scatter_rollouts.py`, `real_exps_seedwise_trunkpush.py` | Sim2Real results (Sec. 5.4) |

## Details
### 0. Randomized configuration of the Gym environment
Each Gym environment is defined inside `sofagym`, as an extension of pre-existing enviroments of the [SofaGym](https://github.com/SofaDefrost/SofaGym) API. To allow the use of Domain Randomization techinques, two main steps are required:

1. Augment the simulated environment (e.g., `TrunkEnv.py`) with the following methods to allow Domain Randomization and its optimization:
  - `env.set_task(*new_task) # Set new dynamics parameters`
  - `env.get_task() # Get current dynamics parameters`   
  - `env.get_search_bounds(i) # Get search bounds for a specific parameter optimized`
  - `env.get_search_bounds_all() # Get search bounds for all the parameters optimized`
  - `env.get_task_lower_bound(i) # Get lower bound for i-th dynamics parameter`
  - `env.get_task_upper_bound(i) # Get upper bound for i-th dynamics parameter`

2. Create a randomized configuration (e.g., `Trunk_random_config.json`), where all the details of each dynamics parameter are specified:
```python
{

...

"dynamic_params": ["trunkMass", "trunkPoissonRatio", "trunkYoungModulus"],
"dynamic_params_values": [0.42, 0.45, 4500],

"trunkMass_min_search": 0.005,
"trunkMass_max_search": 1.0,
"trunkMass_lowest": 0.0001,
"trunkMass_highest": 10000,

...
}
```
  - For each dynamics parameter to be randomized, set:
    - the name (inside `dynamic_params`)
    - the target value (inside `dynamic_params_values`)
    - the search bounds (`_min_search` and `_max_search`)
    - the physical bounds (`_lowest` and `_highest`)

### 1. Dataset collection and formatting
Prior to running the code for the *inference* phase, an offline dataset of trajectories from the target (real) environment needs to be collected. This dataset can be generated either by rolling out any previously trained policy, or by kinesthetic guidance of the robot.

The `dataset` object must be formatted as follows:
```
    n : int
          state space dimensionality
    a : int
          action space dimensionality
    t : int
          number of state transitions

    dataset : dict,
          object containing offline-collected trajectories

    dataset['observations'] : ndarray
          2D array (t, n) containing the current state information for each timestep

    dataset['next_observations'] : ndarray
          2D array (t, n) containing the next-state information for each timestep

    dataset['actions'] : ndarray
          2D array (t, a) containing the action commanded to the agent at the current timestep

    dataset['terminals'] : ndarray
          1D array (t,) of booleans indicating whether or not the current state transition is terminal (ends the episode)
```
### 2. Dynamics Parameters Inference
We offer two distinct methods for inferring the dynamics parameters:

1. **ResetFree-DROPO** (**RF-DROPO**): Our method, developed as an extension of [DROPO](https://github.com/gabrieletiboni/dropo). In this approach, we relax the original assumption of resetting the simulator to each visited real-world state. Instead, we consider that we only know the initial full configuration of the environment, and actions are replayed in an open-loop fashion, always starting from the initial state configuration. For further details, please refer to Sec. IV-A in our [paper](https://arxiv.org/abs/2303.04136).

2. **[BayesSim](https://github.com/rafaelpossas/bayes_sim/tree/master)**: This method represents the classical baseline in Domain Randomization, adapted here to the offline inference setting by replaying the original action sequence during data collection.

Both of these methods are accessible within the `sb3-gym-soro/methods` directory.
As the output, we generate a distribution of the dynamics parameters saved in an `.npy` file. You can refer to the `sb3-gym-soro/BestBounds` directory to access previous inference results that we have made available.

### 3. Policy Training
The primary objective of Domain Randomization is to randomly sample new dynamics parameters, denoted as $\xi$, from the distribution $p_\phi(\xi)$ at the beginning of each training episode. If an inference algorithm like *RF-DROPO* or *BayesSim* has been used, then $p_\phi(\xi)$ represents the output from the previous step.

Additionally, we have included another baseline method known as **Uniform Domain Randomization** (**UDR**). Unlike the aforementioned inference-based approaches, UDR does not require an inference step, as $p_\phi(\xi)$ is a uniform distribution that is statically fixed in the randomized configuration file of the environment.

Upon training the agent in the source environment for a specified number of `timesteps`, the optimal policy is obtained as output and is saved in `best_model.zip`.

### 4. Evaluation
To evaluate the effectiveness of various methods in a Sim-to-Real setting, it is common practice to start with a Sim-to-Sim scenario. This allows us to test the transferability of learned policies using simulation alone. To do this, we initially worked in a source environment where the dynamics parameters were unknown. Our aim was to estimate an optimal policy that would be suitable for the unknown target domain.
Subsequently, we can now evaluate the learned policy by applying it to a target simulated environment with the nominal target dynamics parameters that we attempted to infer during the inference phase.

## Examples
The examples below are those of the IROS 2023 paper. For the IJRR 2026 experiments see [RF-DROPO (IJRR 2026)](#rf-dropo-ijrr-2026).

Notes:
- Each of the following examples should be executed within the training directory `sb3-gym-soro`. Therefore, please ensure that you change the current working directory to this location (i.e., `cd sb3-gym-soro`).
- Our toolkit is integrated with `wandb`. If you wish to use it, remember to log in beforehand and include the corresponding option in the command (i.e., `--wandb_mode online`).
- To parallelize the inference or policy training execution, use the dedicated `--now` parameter.
- Please note that both the *inference* phase and *policy training* are relatively time-consuming experiments required to reach convergence. If you are primarily interested in our results, you can quickly evaluate some pre-trained policies that we have made available in the `sb3-gym-soro/example-results` directory or following the commands reported in **Evaluation**.
  - During the evaluation of a learned policy, it is possible to visualize the execution of the task with the option `--test_render`.
- Additionally, the datasets and distributions of dynamics parameters that have already been inferred are provided in the `sb3-gym-soro/Dataset` and `sb3-gym-soro/BestBounds` directories, respectively.
### TrunkReach

<p align="center">
  <img src=https://github.com/andreaprotopapa/sofa-dr-rl/assets/44071949/47170f5d-9b51-48db-9f42-0e61ff083476 alt="trunkreach" width="400"/>
</p>

For this task, we offer various methods for training with Domain Randomization, including *RF-DROPO* (our method), *BayesSim*, and *UDR*. To keep it simple, we will provide example commands for *RF-DROPO* here. However, you can refer to the in-code documentation of each method if you wish to try them as well.
- **Inference**
  - Dataset is here collected by executing a set of 100 random actions before the inference phase.
  - ```
    python train_dropo.py --env trunk-v0 --test_env trunk-v0 --seed 0 --now 1 -n 1 --budget 5000 --data random --clipping 100 --inference_only --run_path ./runs/RFDROPO --wandb_mode disabled
    ```
- **Policy Training**
  - Inference bounds (i.e., the dynamics parameters distributions) have here already been determined in a previous inference step and are simply loaded.
  - ```
    python train_dropo.py --env trunk-v0 --test_env trunk-v0 --seed 0 --now 1 -t 2000000  --training_only --run_path ./runs/RFDROPO --bounds_path ./BestBounds/Trunk/RFDROPO/seed0_8CK3V_best_phi.npy --wandb_mode disabled
    ```
- **Evaluation** (suggested for an out-of-the-box testing)
  - A control policy has here already been trained in a previous policy training step and is simply loaded.
  - ```
    python test.py --test_env trunk-v0 --test_episodes 1 --seed 0 --offline --load_path ./example-results/trunk/RFDROPO/2023_02_28_20_31_32_trunk-v0_ppo_t2000000_seed2_login027851592_TM84F --test_render
    ```
### TrunkPush

<p align="center">
  <img src=https://github.com/andreaprotopapa/sofa-dr-rl/assets/44071949/87781dcb-ca14-487e-b276-f47795910501 alt="trunkpush" width="400"/>
</p>

For this task, we offer various methods for training with Domain Randomization, including *RF-DROPO* (our method), *BayesSim*, and *UDR*. To keep it simple, we will provide example commands for *RF-DROPO* here. However, you can refer to the in-code documentation of each method if you wish to try them as well.

It is also possible to train on an unmodeled setting, by using the option `--unmodeled`, which referers to the use of a different randomized configuration file (i.e., `TrunkCube_random_unmodeled_config.json`).

- **Inference**
  -  Dataset has here been pre-collected by a semi-converged policy and is simply loaded.
  - ```
    python train_dropo.py --env trunkcube-v0 --test_env trunkcube-v0  --seed 0 --now 1 -eps 1.0e-4 -n 1 --budget 5000 --data custom --data_path ./Dataset/TrunkCube/20230208-091408_1episodes.npy --inference_only --run_path ./runs/RFDROPO --wandb_mode disabled
    ```
- **Policy Training**
  - Inference bounds (i.e., the dynamics parameters distributions) have here already been determined in a previous inference step and are simply loaded.
  - ```
    python train_dropo.py --env trunkcube-v0 --test_env trunkcube-v0 --seed 0 --now 1 -t 2000000  --training_only --run_path ./runs/RFDROPO --bounds_path ./BestBounds/TrunkCube/RFDROPO/bounds_A1S0X.npy --wandb_mode disabled
    ```
- **Evaluation** (suggested for an out-of-the-box testing)
  - A control policy has here already been trained in a previous policy training step and is simply loaded.
  - ```
    python test.py --test_env trunkcube-v0 --test_episodes 1 --seed 0 --offline --load_path ./example-results/trunkcube/RFDROPO/2023_07_10_11_34_58_trunkcube-v0_ppo_t2000000_seed1_7901a3c94a22_G0QXG --test_render
    ```
### TrunkLift 

<p align="center">
  <img src=https://github.com/andreaprotopapa/sofa-dr-rl/assets/44071949/78eb23cf-9a8d-4d48-91d1-c818576f3748 alt="trunklift" width="400"/>
</p>

For this example, we did not perform the inference of dynamics parameter distributions. Our focus was on examining the impact of randomizing the wall position during training (as defined in the corresponding `TrunkWall_random_config.json`). Read more in Sec. V-D of our [work](https://arxiv.org/abs/2303.04136) for further details.

- **Policy Training - fixed DR**
  - ```
    python train.py --env trunkwall-v0 --algo ppo --now 1 --seed 0 -t 2000000 --run_path ./runs/trunkwall --wandb_mode disabled
    ```
- **Evaluation** (suggested for an out-of-the-box testing)
  - A control policy has here already been trained in a previous policy training step and is simply loaded.
  - ```
    python test.py --test_env trunkwall-v0 --test_episodes 1 --seed 0 --offline --load_path ./example-results/trunkwall/2023_02_26_20_46_59_trunkwall-v0_ppo_t2000000_seed3_mn011935323_R922D --test_render
    ```
### Multigait 

<p align="center">
  <img src=https://github.com/andreaprotopapa/sofa-dr-rl/assets/44071949/0cf97be8-c4b3-4dd7-9d62-a9d897428499 alt="multi-red" width="400"/>
  <img src=https://github.com/andreaprotopapa/sofa-dr-rl/assets/44071949/61cb8f3b-04a6-4d7c-bda3-29c070ff0711 alt="multi-compl" width="400"/>
</p>

For this example, we did not perform the inference of dynamics parameter distributions. Our focus was on examining the impact of randomization (as defined in the corresponding `MultiGaitRobot_random_config.json`) during training using a simplified model to then evaluate the performance on a more complex version of model.

We found that Domain Randomization is effective in enhancing robustness during training. This approach allows us to reduce the training time by utilizing simplified models for training while still achieving successful transfer of learned behavior to more accurate models during evaluation. Read more in Sec. V-C of our [work](https://arxiv.org/abs/2303.04136) for further details.
    
- **Policy Training - fixed DR**
  - ```
    python train_fixed_dr.py --env multigaitrobot-v0 --test_env multigaitrobot-v0 --eval_freq 12000 --seed 0 --now 1 -t 500000 --run_path ./runs/multigait --bounds_path ./BestBounds/MultiGait/gauss_bounds.npy --distribution_type truncnorm --wandb_mode disabled
    ```
- **Evaluation** (suggested for an out-of-the-box testing)
  - A control policy has here already been trained in a previous policy training step and is simply loaded.
  - It is possible to observe how the policy performs in both simplified and complex models by simply adjusting the value of the `reduced` attribute in the `MultiGaitRobot_random_config.json` file.
  - ```
    python test.py --test_env multigaitrobot-v0 --test_episodes 1 --seed 0 --offline --load_path ./example-results/multigait/2023_02_07_08_37_02_multigaitrobot-v0_ppo_t341000_seed1_hactarlogin358482_X54NP --test_render
    ```
## Troubleshooting
- SofaGym starts each SOFA scene in a child process with the `python3` found on your `PATH`: activate the environment where `gym` and `sofagym` are installed (e.g. `conda activate <env>`) before launching the scripts.
- The message `OSError: [Errno 98] Address already in use` printed by a background thread when an environment is created is harmless.
- If you are using a conda environment to run this tooolkit, you may fail in some errors with OpenGL libraries (e.g., `libGL error`). In this case you can try to install `conda install -c conda-forge libstdcxx-ng` or follow [this guide](https://stackoverflow.com/questions/72110384/libgl-error-mesa-loader-failed-to-open-iris) for more troubleshooting.

## Citing
If you use RF-DROPO or the IJRR experiments, please cite:

```bibtex
@article{protopapa2026rfdropo,
  title         = {RF-DROPO: Data-Efficient Adaptive Domain Randomization for Zero-Shot Sim-to-Real Transfer of Soft Robot Control Policies},
  author        = {Protopapa, Andrea and Tiboni, Gabriele and Vandaele, Julien and Tommasi, Tatiana and Camoriano, Raffaello and Duriez, Christian and Averta, Giuseppe},
  journal       = {The International Journal of Robotics Research},
  year          = {2026},
  note          = {To appear},
  eprint        = {2612.34831},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.34831}
}
```

If you use the DR toolkit of the IROS 2023 paper, please cite:

```bibtex
@inproceedings{tiboni2023domain,
  title={Domain randomization for robust, affordable and effective closed-loop control of soft robots},
  author={Tiboni, Gabriele and Protopapa, Andrea and Tommasi, Tatiana and Averta, Giuseppe},
  booktitle={2023 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  pages={612--619},
  year={2023},
  organization={IEEE}
}
```
Also, consider to cite the original SofaGym work:
```bibtex
@article{schegg2022sofagym,
  title={SofaGym: An open platform for Reinforcement Learning based on Soft Robot simulations},
  author={Schegg, Pierre and M{\'e}nager, Etienne and Khairallah, Elie and Marchal, Damien and Dequidt, J{\'e}r{\'e}mie and Preux, Philippe and Duriez, Christian},
  journal={Soft Robotics},
  year={2022},
  publisher={Mary Ann Liebert, Inc., publishers 140 Huguenot Street, 3rd Floor New~…}
}
```
