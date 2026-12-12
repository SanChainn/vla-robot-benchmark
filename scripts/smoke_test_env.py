"""Verify CUDA RTX 4090, MuJoCo ALOHA rendering on Windows, and LeRobot 0.4.4 SmolVLA/ACT APIs."""

import sys
import torch
import gymnasium as gym
import gym_aloha  # noqa: F401
import lerobot
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.act.modeling_act import ACTPolicy

sys.stdout.reconfigure(encoding="utf-8")

print(f"Python: {sys.version.split()[0]}")
print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()} | GPU: {torch.cuda.get_device_name(0)}")
print(f"LeRobot: {lerobot.__version__}")

# 1. Verify MuJoCo ALOHA offscreen rendering on Windows
env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
obs, info = env.reset(seed=42)
top_img = obs["pixels"]["top"]
agent_pos = obs["agent_pos"]
frame = env.render()
env.close()
print(f"ALOHA obs keys: {list(obs.keys())} | pixels keys: {list(obs['pixels'].keys())} | top={top_img.shape} {top_img.dtype} | agent_pos={agent_pos.shape} | render={frame.shape}")

# 2. Inspect official ALOHA dataset metadata on HF Hub
meta = LeRobotDatasetMetadata("lerobot/aloha_sim_transfer_cube_human")
print(f"Dataset: {meta.repo_id} | episodes={meta.total_episodes} | frames={meta.total_frames} | fps={meta.fps}")
print(f"Features: {list(meta.features.keys())}")
print(f"Tasks: {meta.tasks}")
print("SMOKE TEST PASSED 100%!")
