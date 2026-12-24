# -*- coding: utf-8 -*-
"""Specific environment for the trunk with a fixed obstacle."""

__authors__ = "emenager"
__contact__ = "etienne.menager@ens-rennes.fr"
__version__ = "1.0.0"
__copyright__ = "(c) 2020, Inria"
__date__ = "Oct 7 2020"

from sofagym.env.common.AbstractEnv import AbstractEnv
from sofagym.env.common.rpc_server import start_scene

from gym.envs.registration import register

from gym import spaces
import os
import numpy as np

import json


class TrunkCubeObstacleEnv(AbstractEnv):
    """Sub-class of AbstractEnv, dedicated to the trunk cube obstacle scene."""

    path = os.path.dirname(os.path.abspath(__file__))
    metadata = {'render.modes': ['human', 'rgb_array']}
    DEFAULT_CONFIG = {"scene": "TrunkCubeObstacle",
                      "deterministic": True,

                      "source": [250, 150, 250],
                      "target": [100, 0, 50],
                      "goalList": [[100.0, -100.0, 50.0]],
                      "goal_low": [-50., -50],
                      "goal_high": [50., 50.],

                      "floorHeight": -100.0,
                      "cube_initial_translation": [0.0, -60.0, 100.0],
                      "cube_initial_rotation": [0.0, 0.0, 0.0],
                      "cube_scale": 5,
                      "obstacle_translation": [0.0, -20.0, 70.0],
                      "obstacle_rotation": [0.0, 0.0, 0.0],
                      "obstacle_scale_xyz": [8.0, 20.0, 8.0],
                      "obstacle_mass": 5000.0,
                      "fast_contact": False,
                      "fast_contact_solver_max_iterations": 200,
                      "fast_contact_solver_tolerance": 1e-4,
                      "fast_contact_alarm_distance": 6.0,
                      "fast_contact_contact_distance": 2.0,
                      "fast_contact_disable_line_point_on_obstacle": True,
                      "start_node": None,
                      "scale_factor": 5,
                      "timer_limit": 25,
                      "dt": 0.01,
                      "timeout": 50,
                      "display_size": (1400, 500),
                      "render": 2,
                      "save_data": False,
                      "save_video": True,
                      "save_image": False,
                      "save_path": path + "/Results" + "/TrunkCubeObstacle",
                      "planning": False,
                      "discrete": True,
                      "seed": None,
                      "start_from_history": None,
                      "python_version": "python3.8"
                      }

    def __init__(self, config_ext_dict=None, unmodeled=None, reduced_sensing=False, noisy_setting=False):
        if unmodeled:
            parameter, value = unmodeled.split('-')
            value = float(value)
            if parameter == 'YM':
                config_path = os.path.dirname(os.path.abspath(__file__)) + "/TrunkCubeObstacle/TrunkCubeObstacle_random_unmodeled_YM_config.json"
                extra_config = {"trunkYoungModulus_init": [value]}
            elif parameter == 'PR':
                config_path = os.path.dirname(os.path.abspath(__file__)) + "/TrunkCubeObstacle/TrunkCubeObstacle_random_unmodeled_PR_config.json"
                extra_config = {"trunkPoissonRatio_init": [value]}
            else:
                raise ValueError("Unsupported unmodeled parameter")
        else:
            config_path = os.path.dirname(os.path.abspath(__file__)) + "/TrunkCubeObstacle/TrunkCubeObstacle_random_config.json"
            extra_config = {}
        with open(config_path) as config_random:
            config = json.load(config_random)

        if config_ext_dict is not None:
            config.update(config_ext_dict)

        config.update({'reduced_sensing': reduced_sensing})
        config.update({'noisy_setting': noisy_setting})
        config.update(extra_config)

        self.task_dim = len(config["dynamic_params"])
        self.min_task = np.zeros(self.task_dim)
        self.max_task = np.zeros(self.task_dim)
        self.mean_task = np.zeros(self.task_dim)
        self.stdev_task = np.zeros(self.task_dim)

        self.dyn_ind_to_name = {}
        for i in range(self.task_dim):
            self.dyn_ind_to_name[i] = config["dynamic_params"][i]

        super().__init__(config)
        nb_actions = 16
        self.action_space = spaces.Discrete(nb_actions)
        self.nb_actions = str(nb_actions)

        dim_trunk = 21 * 3 if not reduced_sensing else len(config["reduced_sensing_points"]) * 3
        dim_state = dim_trunk + 3 + 7
        low_coordinates = np.array([-1] * dim_state)
        high_coordinates = np.array([1] * dim_state)
        self.observation_space = spaces.Box(low_coordinates, high_coordinates, dtype='float32')
        self.sampling = None
        self.dr_training = False
        self.preferred_lr = None
        self.reward_threshold = None
        self.endless = False

    def get_search_bounds(self, index):
        search_bounds = {}
        for i in range(self.task_dim):
            search_bounds[i] = (
                self.config[self.dyn_ind_to_name[i] + "_min_search"],
                self.config[self.dyn_ind_to_name[i] + "_max_search"],
            )
        return search_bounds[index]

    def get_search_bounds_all(self):
        min_search = []
        max_search = []
        for i in range(self.task_dim):
            min_search.append(self.config[self.dyn_ind_to_name[i] + "_min_search"])
            max_search.append(self.config[self.dyn_ind_to_name[i] + "_max_search"])
        return min_search, max_search

    def get_task_lower_bound(self, index):
        lowest_value = {}
        for i in range(self.task_dim):
            lowest_value[i] = self.config[self.dyn_ind_to_name[i] + "_lowest"]
        return lowest_value[index]

    def get_task_upper_bound(self, index):
        highest_value = {}
        for i in range(self.task_dim):
            highest_value[i] = self.config[self.dyn_ind_to_name[i] + "_highest"]
        return highest_value[index]

    def get_task(self):
        dynamic_params_values = np.array(self.config["dynamic_params_values"])
        return dynamic_params_values

    def set_task(self, *task):
        self.config["dynamic_params_values"] = task

    def set_physical_initial_state_mismatch(self, cable_offsets, settle_steps=0):
        cable_offsets = np.asarray(cable_offsets, dtype=float)
        if cable_offsets.shape != (8,):
            raise ValueError(f"cable_offsets must contain one offset per TrunkCube cable (8), got {cable_offsets.shape}.")
        if np.any(~np.isfinite(cable_offsets)):
            raise ValueError("cable_offsets contains non-finite values.")

        settle_steps = int(settle_steps)
        if settle_steps < 0:
            raise ValueError(f"settle_steps must be >= 0, got {settle_steps}.")

        self.config["initial_cable_offsets"] = cable_offsets.tolist()
        self.config["initial_cable_settle_steps"] = settle_steps

    def clear_physical_initial_state_mismatch(self):
        self.config.pop("initial_cable_offsets", None)
        self.config.pop("initial_cable_settle_steps", None)

    def step(self, action):
        if isinstance(action, np.ndarray):
            action = action[0]
        return super().step(action)

    def reset(self):
        super().reset()

        if len(self.goal) == 2:
            self.goal = [self.goal[0], self.config["floorHeight"], self.goal[1]]
        self.config.update({'goalPos': self.goal})

        if self.dr_training:
            self.set_random_task()

        obs = start_scene(self.config, self.nb_actions)
        return obs['observation']

    def render(self, mode='rgb_array', createVideo=None):
        if createVideo is None and self.config["save_video"]:
            createVideo = self.config['save_path_video'] + "/"
        super().render(mode, createVideo)

    def get_available_actions(self):
        return list(range(int(self.nb_actions)))


register(
    id='trunkcubeobstacle-v0',
    entry_point='sofagym.env:TrunkCubeObstacleEnv',
)
