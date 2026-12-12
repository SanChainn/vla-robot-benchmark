"""
Full 3-Way Evaluation Suite for `SmolVLA-Robust` (10k cumulative steps: 4k clean + 6k DR & paraphrases).

Evaluates on identical MuJoCo ALOHA Transfer Cube seeds (1000..1019, n=20 per condition):
1. All 6 visual stress conditions (Clean, Low-Light 0.55x, Glare 1.65x, Gaussian Noise sigma=0.05,
   Partial Occlusion ~10% tabletop, Motion Blur k=9 px) at default S=10 denoising steps.
2. Fast 5-step denoising clean evaluation (S=5) for head-to-head Pareto comparison.
3. Zero-shot Language Grounding suite including the STRICTLY HELD-OUT paraphrase:
   "Grasp the red block with the right gripper and pass it to the left gripper."
4. Annotated rollout GIFs for visual verification.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gymnasium as gym
import gym_aloha  # noqa: F401
import imageio.v2 as imageio
import numpy as np
import torch

from scripts.eval_and_stress_test import TASK_INSTRUCTION, annotate_frame, make_static_patch_mask
from scripts.run_extended_tests import load_policy_custom
from src.perturbations import apply_visual_perturbation

ROBUST_CKPT = str(ROOT / "outputs/train/smolvla_robust_aloha/checkpoints/006000/pretrained_model")
RESULTS_DIR = ROOT / "results"
ASSETS_DIR = ROOT / "assets"

VISUAL_CONDITIONS = [
    ("clean", "none", 0.0, True),
    ("low_light", "brightness", 0.55, False),
    ("overexposure", "brightness", 1.65, False),
    ("sensor_noise", "gaussian_noise", 0.05, False),
    ("partial_occlusion", "random_patch", 0.04, True),
    ("motion_blur", "motion_blur", 9.0, True),
]


def run_eval_block(
    policy,
    preprocessor,
    postprocessor,
    model_label: str,
    cond_name: str,
    task_prompt: str = TASK_INSTRUCTION,
    cond_mode: str = "none",
    cond_param: float = 0.0,
    n_episodes: int = 20,
    start_seed: int = 1000,
    max_steps: int = 400,
    gif_path: Path | None = None,
) -> dict:
    from lerobot.envs.utils import preprocess_observation

    env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    episodes = []
    best_frames: list[np.ndarray] = []
    best_reward_seen = -1.0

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
                proc_obs["task"] = [task_prompt]
                proc_obs = preprocessor(proc_obs)

                t0 = time.perf_counter()
                with torch.inference_mode(), amp_ctx:
                    action = policy.select_action(proc_obs)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                step_times_ms.append((t1 - t0) * 1000.0)

                action = postprocessor(action)
                action_np = action.squeeze(0).detach().float().cpu().numpy()

                obs, reward, terminated, truncated, _ = env.step(action_np)
                r_val = float(reward)
                sum_reward += r_val
                if r_val > max_reward:
                    max_reward = r_val

                if capture_this and (step % 4 == 0):
                    ep_frames.append(annotate_frame(perturbed, f"{model_label} ({cond_name})", step, r_val, max_reward))

                if terminated or truncated:
                    break

            episodes.append(
                {
                    "episode": ep_idx,
                    "seed": seed,
                    "max_reward": max_reward,
                    "sum_reward": round(sum_reward, 2),
                    "success": bool(max_reward >= 4.0),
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
        "prompt": task_prompt,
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
        f"[{model_label:15s} | {cond_name:18s}] success={success_rate:5.1f}% | "
        f"max_reward={mean_max_r:.2f}/4.0 | mean_step={mean_ms:.2f} ms ({eff_hz:.1f} Hz)",
        flush=True,
    )
    return summary


def main() -> None:
    print("=== 1. SmolVLA-Robust (S=10): 6-Condition Visual Stress Suite ===", flush=True)
    pol, _, prep, post = load_policy_custom(ROBUST_CKPT, num_steps_override=10, n_action_steps_override=50)
    vis_results = []
    for cond_name, cond_mode, cond_param, save_gif in VISUAL_CONDITIONS:
        gif_p = (ASSETS_DIR / f"rollout_smolvla_robust_{cond_name}.gif") if save_gif else None
        vis_results.append(
            run_eval_block(
                pol,
                prep,
                post,
                "SmolVLA-Robust",
                cond_name,
                cond_mode=cond_mode,
                cond_param=cond_param,
                n_episodes=20,
                gif_path=gif_p,
            )
        )
    (RESULTS_DIR / "eval_smolvla_robust.json").write_text(json.dumps(vis_results, indent=2), encoding="utf-8")

    print("\n=== 2. SmolVLA-Robust (S=10): Zero-Shot Language Grounding Suite ===", flush=True)
    canon = dict(vis_results[0])
    canon["condition"] = "canonical"
    lang_results = [canon]
    prompts = [
        ("paraphrased", "Grasp the red block with the right gripper and pass it to the left gripper."),
        ("empty", ""),
        ("adversarial", "Do not touch the cube; keep both robot arms completely still."),
    ]
    for pname, ptext in prompts:
        lang_results.append(
            run_eval_block(pol, prep, post, "SmolVLA-Robust", pname, task_prompt=ptext, n_episodes=20)
        )
    (RESULTS_DIR / "eval_language_grounding_robust.json").write_text(
        json.dumps(lang_results, indent=2), encoding="utf-8"
    )
    del pol
    torch.cuda.empty_cache()

    print("\n=== 3. SmolVLA-Robust (S=5): Fast 5-Step Denoising Clean Check ===", flush=True)
    pol5, _, prep5, post5 = load_policy_custom(ROBUST_CKPT, num_steps_override=5, n_action_steps_override=50)
    s5_res = run_eval_block(pol5, prep5, post5, "SmolVLA-Rob_S5", "clean", n_episodes=20)
    (RESULTS_DIR / "eval_smolvla_robust_steps5.json").write_text(json.dumps([s5_res], indent=2), encoding="utf-8")
    del pol5
    torch.cuda.empty_cache()

    print("\nALL SMOLVLA-ROBUST EVALUATIONS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
