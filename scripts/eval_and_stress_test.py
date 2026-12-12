"""
Multi-episode MuJoCo ALOHA Transfer Cube evaluation & visual robustness stress-test suite
for Vision-Language-Action (SmolVLA) and visuomotor baseline (ACT) policies.

Evaluates:
- Clean baseline
- Low-light illumination shift (brightness x 0.55)
- Sensor Gaussian noise (sigma = 0.05)
- Partial camera occlusion (15% workspace mask)

Records exact binary success rate (reward >= 4), partial progress max reward (0..4),
per-step latency, and exports compact annotated rollout GIFs for visual inspection.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gymnasium as gym
import gym_aloha  # noqa: F401
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

import lerobot.policies.act.configuration_act  # noqa: F401
import lerobot.policies.smolvla.configuration_smolvla  # noqa: F401
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.utils import preprocess_observation
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

from src.perturbations import apply_visual_perturbation

TASK_INSTRUCTION = "Pick up the cube with the right arm and transfer it to the left arm."

DEFAULT_CONDITIONS = [
    ("clean", "none", 0.0),
    ("low_light", "brightness", 0.55),
    ("sensor_noise", "gaussian_noise", 0.05),
    ("partial_occlusion", "random_patch", 0.04),
]


def annotate_frame(frame_rgb: np.ndarray, label: str, step: int, reward: float, max_reward: float) -> np.ndarray:
    """Draw a clean monochrome/high-contrast HUD banner onto a rollout frame for GIF visualization."""
    img = Image.fromarray(frame_rgb).resize((480, 360), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(img)
    draw.rectangle([(0, 0), (480, 26)], fill=(15, 18, 24))
    status = "SUCCESS" if max_reward >= 4.0 else f"Stage {int(max_reward)}/4"
    hud = f"{label}  |  Step {step:03d}  |  Reward {reward:.0f} ({status})"
    draw.text((8, 7), hud, fill=(255, 255, 255))
    return np.asarray(img)


def make_static_patch_mask(h: int, w: int, area_frac: float, seed: int) -> tuple[int, int, int, int]:
    """Generate a deterministic rectangular occlusion box per episode inside the manipulation workspace."""
    rng = np.random.default_rng(seed + 777)
    side_frac = float(np.sqrt(max(0.01, min(0.5, area_frac))))
    ph = max(4, int(round(h * side_frac)))
    pw = max(4, int(round(w * side_frac)))
    y_min, y_max = int(h * 0.18), max(int(h * 0.18) + 1, int(h * 0.82) - ph)
    x_min, x_max = int(w * 0.18), max(int(w * 0.18) + 1, int(w * 0.82) - pw)
    y0 = int(rng.integers(y_min, y_max + 1))
    x0 = int(rng.integers(x_min, x_max + 1))
    return y0, y0 + ph, x0, x0 + pw


def load_policy_and_processors(ckpt_dir: str, device: str = "cuda", num_steps_override: int | None = None):
    cfg = PreTrainedConfig.from_pretrained(ckpt_dir)
    cfg.device = device
    if num_steps_override is not None and hasattr(cfg, "num_steps"):
        cfg.num_steps = int(num_steps_override)
    policy_cls = get_policy_class(cfg.type)
    policy = policy_cls.from_pretrained(ckpt_dir, config=cfg)
    policy.to(device)
    policy.eval()

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=ckpt_dir,
        preprocessor_overrides={
            "device_processor": {"device": device},
            "rename_observations_processor": {"rename_map": {}},
        },
    )
    return policy, cfg, preprocessor, postprocessor


def run_condition(
    policy,
    cfg,
    preprocessor,
    postprocessor,
    model_label: str,
    cond_name: str,
    cond_mode: str,
    cond_param: float,
    n_episodes: int,
    start_seed: int,
    max_steps: int,
    gif_path: Path | None,
    use_amp: bool,
) -> dict:
    env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
    episodes = []
    best_frames: list[np.ndarray] = []
    best_reward_seen = -1.0

    device_type = "cuda" if str(cfg.device).startswith("cuda") else "cpu"
    amp_ctx = (
        torch.autocast(device_type=device_type, dtype=torch.bfloat16)
        if (use_amp and device_type == "cuda")
        else nullcontext()
    )

    try:
        for ep_idx in range(n_episodes):
            seed = start_seed + ep_idx
            rng = np.random.default_rng(seed)
            policy.reset()
            obs, _ = env.reset(seed=seed)

            patch_box = None
            if cond_mode == "random_patch":
                h, w = obs["pixels"]["top"].shape[:2]
                patch_box = make_static_patch_mask(h, w, cond_param, seed)

            max_reward = 0.0
            sum_reward = 0.0
            step_times_ms = []
            ep_frames = []
            capture_this = gif_path is not None and ep_idx < 5

            for step in range(max_steps):
                raw_top = obs["pixels"]["top"]
                if cond_mode == "random_patch" and patch_box is not None:
                    perturbed = raw_top.copy()
                    y0, y1, x0, x1 = patch_box
                    perturbed[y0:y1, x0:x1, :] = 0
                else:
                    perturbed = apply_visual_perturbation(raw_top, mode=cond_mode, param=cond_param, rng=rng)

                batched_obs = {
                    "pixels": {"top": perturbed[None, ...]},
                    "agent_pos": obs["agent_pos"][None, ...],
                }
                proc_obs = preprocess_observation(batched_obs)
                proc_obs["task"] = [TASK_INSTRUCTION]
                proc_obs = preprocessor(proc_obs)

                t0 = time.perf_counter()
                with torch.inference_mode(), amp_ctx:
                    action = policy.select_action(proc_obs)
                if device_type == "cuda":
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                step_times_ms.append((t1 - t0) * 1000.0)

                action = postprocessor(action)
                action_np = action.squeeze(0).detach().float().cpu().numpy()

                obs, reward, terminated, truncated, info = env.step(action_np)
                r_val = float(reward)
                sum_reward += r_val
                if r_val > max_reward:
                    max_reward = r_val

                if capture_this and (step % 4 == 0):
                    ep_frames.append(annotate_frame(perturbed, f"{model_label} ({cond_name})", step, r_val, max_reward))

                if terminated or truncated:
                    break

            is_success = bool(max_reward >= 4.0)
            episodes.append(
                {
                    "episode": ep_idx,
                    "seed": seed,
                    "max_reward": max_reward,
                    "sum_reward": round(sum_reward, 2),
                    "success": is_success,
                    "steps": step + 1,
                    "mean_step_ms": round(float(np.mean(step_times_ms)), 3),
                }
            )
            if capture_this and max_reward > best_reward_seen:
                best_reward_seen = max_reward
                best_frames = ep_frames

        if gif_path is not None and best_frames:
            gif_path.parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(str(gif_path), best_frames, fps=12, loop=0)
    finally:
        env.close()

    success_rate = 100.0 * float(np.mean([e["success"] for e in episodes]))
    mean_max_r = float(np.mean([e["max_reward"] for e in episodes]))
    mean_sum_r = float(np.mean([e["sum_reward"] for e in episodes]))
    mean_ms = float(np.mean([e["mean_step_ms"] for e in episodes]))
    eff_hz = 1000.0 / mean_ms if mean_ms > 0 else 0.0

    summary = {
        "model": model_label,
        "condition": cond_name,
        "mode": cond_mode,
        "param": cond_param,
        "n_episodes": n_episodes,
        "success_rate_pct": round(success_rate, 2),
        "mean_max_reward": round(mean_max_r, 3),
        "mean_sum_reward": round(mean_sum_r, 2),
        "mean_step_ms": round(mean_ms, 3),
        "effective_hz": round(eff_hz, 2),
        "episodes": episodes,
    }
    print(
        f"[{model_label} | {cond_name:16s}] success={success_rate:5.1f}% | "
        f"max_reward={mean_max_r:.2f}/4.0 | mean_step={mean_ms:.2f} ms ({eff_hz:.1f} Hz)"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", required=True, help="Path to pretrained_model directory")
    ap.add_argument("--model_label", required=True, help="Short label (e.g. SmolVLA, ACT)")
    ap.add_argument("--n_episodes", type=int, default=20, help="Episodes per condition")
    ap.add_argument("--max_steps", type=int, default=400)
    ap.add_argument("--start_seed", type=int, default=1000)
    ap.add_argument("--num_steps", type=int, default=None, help="Optional SmolVLA denoising step override")
    ap.add_argument("--only_clean", action="store_true", help="Only evaluate clean condition")
    ap.add_argument("--only_condition", default=None, help="Run a single named condition and merge/save")
    ap.add_argument("--no_amp", action="store_true", help="Disable BF16 AMP autocast during eval")
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--assets_dir", default=str(Path(__file__).resolve().parents[1] / "assets"))
    args = ap.parse_args()

    policy, cfg, preprocessor, postprocessor = load_policy_and_processors(
        args.ckpt_dir, device="cuda", num_steps_override=args.num_steps
    )
    if args.only_condition:
        conds = [c for c in DEFAULT_CONDITIONS if c[0] == args.only_condition]
        if not conds:
            raise ValueError(f"Unknown condition: {args.only_condition}")
    elif args.only_clean:
        conds = [DEFAULT_CONDITIONS[0]]
    else:
        conds = DEFAULT_CONDITIONS

    results = []
    for cond_name, cond_mode, cond_param in conds:
        gif_path = Path(args.assets_dir) / f"rollout_{args.model_label.lower()}_{cond_name}.gif"
        res = run_condition(
            policy=policy,
            cfg=cfg,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            model_label=args.model_label,
            cond_name=cond_name,
            cond_mode=cond_mode,
            cond_param=cond_param,
            n_episodes=args.n_episodes,
            start_seed=args.start_seed,
            max_steps=args.max_steps,
            gif_path=gif_path if cond_name in ("clean", "partial_occlusion", "low_light") else None,
            use_amp=not args.no_amp,
        )
        results.append(res)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved evaluation results to: {out_path}")


if __name__ == "__main__":
    main()
