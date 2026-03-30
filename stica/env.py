import cv2
import numpy as np
import torch
import gym
from gym import Wrapper, ObservationWrapper
from gym.spaces.box import Box
from gym.wrappers import RescaleAction
from PIL import Image
from PIL import ImageOps
import utils_lib as utils
from utils_lib import NoAutoReset, NoAutoReset_OCRL
import logging
from pathlib import Path
import hydra
import omegaconf
import stable_baselines3 as sb3
import wandb
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import (DummyVecEnv, SubprocVecEnv,
                                              VecVideoRecorder)
from wandb.integration.sb3 import WandbCallback
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "OCRL")))
# import env_ocrl
import envs
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "OCRL")))
import sb3s
from utils.tools import *
from hydra.core.global_hydra import GlobalHydra
import random
SAFETY_GYM_ENVS = [
    'Safexp-PointGoal0-v0',
    'Safexp-PointGoal1-v0',
    'Safexp-PointGoal2-v0',
    'Safexp-PointButton0-v0',
    'Safexp-PointButton1-v0',
    'Safexp-PointButton2-v0',
    'Safexp-CarGoal0-v0',
    'Safexp-CarGoal1-v0',
    'Safexp-CarGoal2-v0',
    'Safexp-CarButton0-v0',
    'Safexp-CarButton1-v0',
    'Safexp-CarButton2-v0',
]

OCRL_ENVS = [
    'PushEnv',
    'TargetEnv',
    'RandomObjsEnv',
    'OddOneOutEnv',
]

def _images_to_observation(images):
    images = torch.tensor(
        cv2.resize(images, (64, 64), interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1), dtype=torch.float32
    )  # Resize and put channel first
    return images.unsqueeze(dim=0)  # Add batch dimension

def load_config(env):
    hydra.initialize(config_path="../OCRL/configs/")
    if env == 'TargetEnv':
        cfg = hydra.compose(config_name="env/target-N4C4S3S1")
    elif env == 'PushEnv':
        cfg = hydra.compose(config_name="env/push-N3C4S1S1")
    elif env =='CwTargetEnv':
        cfg = hydra.compose(config_name="env/cw-target-N4C4S1S1-hard")
    return cfg

class ReachingEnv:
    def __init__(self, env, symbolic, seed, max_episode_length, action_repeat):
        if GlobalHydra.instance().is_initialized():
            GlobalHydra.instance().clear()
        self.config = load_config(env)
        self.symbolic = symbolic
        self.max_episode_length = max_episode_length
        self.action_repeat = action_repeat
        self.env_name = env
        seed = np.random.randint(0, 10000)
        def make_env(seed=0,env=None):
            def _init():
                env1 = getattr(envs, env)(self.config.env, seed)
                env1 = Monitor(env1)  # record stats such as returns
                return env1
            return _init
        self._env = DummyVecEnv([make_env(seed=seed,env=env)])

    def render_obs(self):
        image = Image.fromarray(np.array(self._env.unwrapped.obs_vision() * 255, dtype=np.uint8,
                                             copy=False))
        image = np.asarray(ImageOps.flip(image))
        return image
    
    def render(self):
        self._env.render() 
    
    def reset(self, seed=0):
        seed = np.random.randint(0, 10000)
        self.t = 0  # Reset internal timer
        self._env.seed(seed=seed)
        state = self._env.reset()
        if self.symbolic:
            return torch.tensor(state, dtype=torch.float32).unsqueeze(dim=0)
        else:
            return np.moveaxis(state, -1, 1)

    def step(self, action, pretrain=None):
        reward = 0
        cost = 0
        for k in range(self.action_repeat):
            state, reward_k, done, info = self._env.step([action])
            reward += reward_k
            self.t += 1  # Increment internal timer
            if pretrain:
                done = done or [self.t == self.max_episode_length//5]
            else:
                done = done or [self.t == self.max_episode_length]
            if done:
                break
        if self.symbolic:
            observation = torch.tensor(state, dtype=torch.float32).unsqueeze(dim=0)
        else:
            observation = np.moveaxis(state, -1, 1)
        return observation, int(1 if reward[0] > 0 else 0), done[0], cost

    def close(self):
        self._env.close()
    def sample_random_action(self):
        return self._env.action_space.sample()

    @property
    def observation_space(self):
        return Box(low=0, high=255, shape=(3,64,64), dtype=np.uint8)

    @property
    def action_space(self):
        return self._env.action_space

class OCRLEnv:
    def __init__(self, env, symbolic, seed, max_episode_length, action_repeat):
        if GlobalHydra.instance().is_initialized():
            GlobalHydra.instance().clear()
        self.config = load_config(env)
        self.symbolic = symbolic
        self.max_episode_length = max_episode_length
        self.action_repeat = action_repeat
        self.env_name = env
        seed = np.random.randint(0, 10000)
        def make_env(seed=0,env=None):
            def _init():
                env1 = getattr(envs, env)(self.config.env, seed)
                env1 = Monitor(env1)  # record stats such as returns
                return env1
            return _init
        self._env = DummyVecEnv([make_env(seed=seed,env=env)])

    def render_obs(self):
        image = Image.fromarray(np.array(self._env.unwrapped.obs_vision() * 255, dtype=np.uint8,
                                             copy=False))
        image = np.asarray(ImageOps.flip(image))
        return image
    
    def render(self):
        self._env.render() 
    
    def reset(self, seed=0):
        seed = np.random.randint(0, 10000)
        self.t = 0  # Reset internal timer
        def make_env(seed=0,env=None):
            def _init():
                env1 = getattr(envs, env)(self.config.env, seed)
                env1 = Monitor(env1)  # record stats such as returns
                return env1
            return _init
        self._env = DummyVecEnv([make_env(seed=seed,env=self.env_name)])
        state = self._env.reset()
        if self.symbolic:
            return torch.tensor(state, dtype=torch.float32).unsqueeze(dim=0)
        else:
            return np.moveaxis(state, -1, 1)

    def step(self, action, pretrain=None):
        reward = 0
        cost = 0
        for k in range(self.action_repeat):
            state, reward_k, done, info = self._env.step([action])
            reward += reward_k
            self.t += 1  # Increment internal timer
            if pretrain:
                done = done or [self.t == self.max_episode_length//5]
            else:
                done = done or [self.t == self.max_episode_length]
            if done:
                break
        if self.symbolic:
            observation = torch.tensor(state, dtype=torch.float32).unsqueeze(dim=0)
        else:
            observation = np.moveaxis(state, -1, 1)
        return observation, int(reward[0]), done[0], cost


    def close(self):
        self._env.close()

    # Sample an action randomly from a uniform distribution over all valid actions
    def sample_random_action(self):
        return self._env.action_space.sample()

    @property
    def observation_space(self):
        return Box(low=0, high=255, shape=(3,64,64), dtype=np.uint8)
    @property
    def action_space(self):
        return self._env.action_space

class SafetyGymEnv(gym.Env):
    def __init__(self, env, symbolic, seed, max_episode_length, action_repeat):

        import safety_gym
        self.symbolic = symbolic
        self._env = gym.make(env)
        self._env.seed(seed)
        self.max_episode_length = max_episode_length
        self.action_repeat = action_repeat
        self._env.unwrapped.vision_size = (64, 64)
        self._env.unwrapped.observe_vision = True
        self._env.unwrapped.vision_render = False

    def render_obs(self):
        image = Image.fromarray(np.array(self._env.unwrapped.obs_vision() * 255, dtype=np.uint8,
                                             copy=False))
        image = np.asarray(ImageOps.flip(image))
        return image
    
    def render(self):
        self._env.render() 
    
    def reset(self):
        self.t = 0  # Reset internal timer
        state = self._env.reset()
        if self.symbolic:
            return torch.tensor(state, dtype=torch.float32).unsqueeze(dim=0)
        else:
            return _images_to_observation(self.render_obs())

    def step(self, action, pretrain=None):
        reward = 0
        for k in range(self.action_repeat):
            state, reward_k, done, info = self._env.step(action)
            reward += reward_k
            self.t += 1  # Increment internal timer
            if pretrain:
                done = done or self.t == self.max_episode_length//5
            else:
                done = done or self.t == self.max_episode_length
            if done:
                break
        if self.symbolic:
            observation = torch.tensor(state, dtype=torch.float32).unsqueeze(dim=0)
        else:
            observation = _images_to_observation(self.render_obs())
        return observation, reward, done, info['cost']


    def close(self):
        self._env.close()

    # Sample an action randomly from a uniform distribution over all valid actions
    def sample_random_action(self):
        return torch.from_numpy(self._env.action_space.sample())

    @property
    def observation_space(self):
        return Box(low=0, high=255, shape=(3,64,64), dtype=np.uint8)

    @property
    def action_space(self):
        return self._env.action_space


def Env(env, symbolic, seed, max_episode_length, action_repeat):
    if env in SAFETY_GYM_ENVS:
        return SafetyGymEnv(env, symbolic, seed, max_episode_length, action_repeat)
    elif env in OCRL_ENVS:
        return OCRLEnv(env, symbolic, seed, max_episode_length, action_repeat)
    else:
        return ReachingEnv(env, symbolic, seed, max_episode_length, action_repeat)


# Wrapper for batching environments together
class EnvBatcher:
    def __init__(self, env_class, env_args, env_kwargs, n):
        self.n = n
        self.envs = [NoAutoReset(env_class(*env_args, **env_kwargs)) for _ in range(n)]
        self.dones = [True] * n

    # Resets every environment and returns observation
    def reset(self):
        observations = [env.reset() for env in self.envs]
        self.dones = [False] * self.n
        return torch.cat(observations)

    # Steps/resets every environment and returns (observation, reward, done)
    def step(self, actions):
        done_mask = torch.nonzero(torch.tensor(self.dones))[
            :, 0
        ]  # Done mask to blank out observations and zero rewards for previously terminated environments
        observations, rewards, dones, costs = zip(*[env.step(action) for env, action in zip(self.envs, actions)])
        dones = [
            d or prev_d for d, prev_d in zip(dones, self.dones)
        ]  # Env should remain terminated if previously terminated
        self.dones = dones
        observations, rewards, dones, costs = (
            torch.cat(observations),
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(dones, dtype=torch.uint8),
            torch.tensor(costs, dtype=torch.float32),
        )
        observations[done_mask] = 0
        rewards[done_mask] = 0
        costs[done_mask] = 0
        return observations.numpy(), rewards.numpy(), dones.numpy(), costs.numpy()

    def close(self):
        [env.close() for env in self.envs]

class EnvBatcher_OCRL:
    def __init__(self, env, symbolic, seed, max_episode_length, action_repeat, n):
        self.n = n
        self.envs = [NoAutoReset_OCRL(Env(env, symbolic, seed, max_episode_length, action_repeat)) for _ in range(n)]
        self.dones = [True] * n

    # Resets every environment and returns observation
    def reset(self,seed=0):
        observations = [env.reset(seed=seed) for i, env in enumerate(self.envs)]
        self.dones = [False] * self.n
        observations = np.array(observations)
        observations = np.squeeze(observations, axis=1)
        return observations

    # Steps/resets every environment and returns (observation, reward, done)
    def step(self, actions):
        done_mask = torch.nonzero(torch.tensor(self.dones))[
            :, 0
        ]  # Done mask to blank out observations and zero rewards for previously terminated environments
        observations, rewards, dones, costs = zip(*[env.step(action) for env, action in zip(self.envs, actions)])
        dones = [
            d or prev_d for d, prev_d in zip(dones, self.dones)
        ]  # Env should remain terminated if previously terminated
        self.dones = dones
        observations, rewards, dones, costs = (
            torch.cat([torch.tensor(obs, dtype=torch.float32) for obs in observations]),
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(dones, dtype=torch.uint8),
            torch.tensor(costs, dtype=torch.float32),
        )
        observations[done_mask] = 0
        rewards[done_mask] = 0
        costs[done_mask] = 0
        return observations.squeeze(1).numpy(), rewards.numpy(), dones.numpy(), costs.numpy()

    def close(self):
        [env.close() for env in self.envs]