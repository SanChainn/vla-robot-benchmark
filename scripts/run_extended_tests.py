"""
Extended VLA & Visuomotor Diagnostics Suite on MuJoCo ALOHA Transfer Cube:

Suite A: VLA Language Grounding & Prompt Sensitivity (SmolVLA)
  Tests canonical, paraphrased, empty, and adversarial instructions on identical seeds.

Suite B: Closed-Loop Action-Chunk Replanning Horizon Pareto (SmolVLA S=5 & ACT)
  Measures real task success across n_action_steps in {10, 25, 50} (and 100 for ACT)
  to construct a true measured Accuracy-vs-Hz Pareto frontier.

Suite C: Extended Visual Stress Conditions (Overexposure 1.65x & Motion Blur k=9)
  Expands both SmolVLA and ACT visual robustness tables from 4 to 6 camera conditions.
"""

from __future__ import annotations

import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gymnasium as gym
import gym_aloha  # noqa: F401
import imageio.v2 as imageio
import numpy as np
import torch

import lerobot.policies.act.configuration_act  # noqa: F401
import lerobot.policies.smolvla.configuration_smolvla  # noqa: F401
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.utils import preprocess_observation
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

from scripts.eval_and_stress_test import TASK_INSTRUCTION, annotate_frame
from src.perturbations import apply_visual_perturbation

SMOLVLA_CKPT = str(ROOT / "outputs/train/smolvla_aloha_transfer/checkpoints/004000/pretrained_model")
ACT_CKPT = str(ROOT / "outputs/train/act_aloha_transfer/checkpoints/006000/pretrained_model")
RESULTS_DIR = ROOT / "results"
ASSETS_DIR = ROOT / "assets"


def load_policy_custom(
    ckpt_dir: str,
    device: str = "cuda",
    num_steps_override: int | None = None,
    n_action_steps_override: int | None = None,
):
    cfg = PreTrainedConfig.from_pretrained(ckpt_dir)
    cfg.device = device
    if num_steps_override is not None and hasattr(cfg, "num_steps"):
        cfg.num_steps = int(num_steps_override)
    if n_action_steps_override is not None and hasattr(cfg, "n_action_steps"):
        cfg.n_action_steps = int(n_action_steps_override)
    policy_cls = get_policy_class(cfg.type)
    policy = policy_cls.from_pretrained(ckpt_dir, config=cfg).to(device).eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=ckpt_dir,
        preprocessor_overrides={
            "device_processor": {"device": device},
            "rename_observations_processor": {"rename_map": {}},
        },
    )
    return policy, cfg, preprocessor, postprocessor


def eval_rollouts(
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

            max_reward = 0.0
            sum_reward = 0.0
            step_times_ms = []
            ep_frames = []
            capture_this = gif_path is not None and ep_idx < 5

            for step in range(max_steps):
                raw_top = obs["pixels"]["top"]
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
        f"[{model_label:12s} | {cond_name:18s}] success={success_rate:5.1f}% | "
        f"max_reward={mean_max_r:.2f}/4.0 | mean_step={mean_ms:.2f} ms ({eff_hz:.1f} Hz)",
        flush=True,
    )
    return summary


def main() -> None:
    print("=== SUITE A: VLA Language Grounding & Prompt Sensitivity (SmolVLA, S=10) ===", flush=True)
    smol_base = json.loads((RESULTS_DIR / "eval_smolvla.json").read_text(encoding="utf-8"))
    clean_smol = next(r for r in smol_base if r["condition"] == "clean")
    clean_entry = dict(clean_smol)
    clean_entry["condition"] = "canonical"
    clean_entry["prompt"] = TASK_INSTRUCTION

    policy, _, prep, post = load_policy_custom(SMOLVLA_CKPT, num_steps_override=10, n_action_steps_override=50)
    lang_results = [clean_entry]
    prompts = [
        ("paraphrased", "Grasp the red block with the right gripper and pass it to the left gripper."),
        ("empty", ""),
        ("adversarial", "Do not touch the cube; keep both robot arms completely still."),
    ]
    for pname, ptext in prompts:
        lang_results.append(
            eval_rollouts(policy, prep, post, "SmolVLA", pname, task_prompt=ptext, n_episodes=20)
        )
    (RESULTS_DIR / "eval_language_grounding.json").write_text(json.dumps(lang_results, indent=2), encoding="utf-8")

    print("\n=== SUITE C1: SmolVLA Extended Camera Stress (Overexposure 1.65x & Motion Blur k=9) ===", flush=True)
    smol_extra = [
        eval_rollouts(
            policy, prep, post, "SmolVLA", "overexposure", cond_mode="brightness", cond_param=1.65, n_episodes=20
        ),
        eval_rollouts(
            policy,
            prep,
            post,
            "SmolVLA",
            "motion_blur",
            cond_mode="motion_blur",
            cond_param=9.0,
            n_episodes=20,
            gif_path=ASSETS_DIR / "rollout_smolvla_motion_blur.gif",
        ),
    ]
    smol_merged = [r for r in smol_base if r["condition"] not in ("overexposure", "motion_blur")] + smol_extra
    (RESULTS_DIR / "eval_smolvla.json").write_text(json.dumps(smol_merged, indent=2), encoding="utf-8")
    del policy
    torch.cuda.empty_cache()

    print("\n=== SUITE B1: SmolVLA (S=5) Closed-Loop Action Horizon Trade-off (H=25, H=10) ===", flush=True)
    s5_h50 = json.loads((RESULTS_DIR / "eval_smolvla_steps5.json").read_text(encoding="utf-8"))[0]
    horizon_results = [
        {
            "model": "SmolVLA (S=5)",
            "chunk_horizon": 50,
            "success_rate_pct": s5_h50["success_rate_pct"],
            "mean_max_reward": s5_h50["mean_max_reward"],
            "mean_sum_reward": s5_h50["mean_sum_reward"],
        }
    ]
    for h in (25, 10):
        pol_h, _, prep_h, post_h = load_policy_custom(SMOLVLA_CKPT, num_steps_override=5, n_action_steps_override=h)
        res_h = eval_rollouts(pol_h, prep_h, post_h, f"SmolVLA_H{h}", f"horizon_{h}", n_episodes=20)
        horizon_results.append(
            {
                "model": "SmolVLA (S=5)",
                "chunk_horizon": h,
                "success_rate_pct": res_h["success_rate_pct"],
                "mean_max_reward": res_h["mean_max_reward"],
                "mean_sum_reward": res_h["mean_sum_reward"],
            }
        )
        del pol_h
        torch.cuda.empty_cache()

    print("\n=== SUITE C2: ACT Extended Camera Stress (Overexposure 1.65x & Motion Blur k=9) ===", flush=True)
    act_base = json.loads((RESULTS_DIR / "eval_act.json").read_text(encoding="utf-8"))
    pol_act, _, prep_act, post_act = load_policy_custom(ACT_CKPT, n_action_steps_override=100)
    act_extra = [
        eval_rollouts(
            pol_act, prep_act, post_act, "ACT", "overexposure", cond_mode="brightness", cond_param=1.65, n_episodes=20
        ),
        eval_rollouts(
            pol_act,
            prep_act,
            post_act,
            "ACT",
            "motion_blur",
            cond_mode="motion_blur",
            cond_param=9.0,
            n_episodes=20,
            gif_path=ASSETS_DIR / "rollout_act_motion_blur.gif",
        ),
    ]
    act_merged = [r for r in act_base if r["condition"] not in ("overexposure", "motion_blur")] + act_extra
    (RESULTS_DIR / "eval_act.json").write_text(json.dumps(act_merged, indent=2), encoding="utf-8")
    del pol_act
    torch.cuda.empty_cache()

    print("\n=== SUITE B2: ACT Closed-Loop Action Horizon Trade-off (H=50, H=25, H=10) ===", flush=True)
    act_clean = next(r for r in act_base if r["condition"] == "clean")
    horizon_results.append(
        {
            "model": "ACT",
            "chunk_horizon": 100,
            "success_rate_pct": act_clean["success_rate_pct"],
            "mean_max_reward": act_clean["mean_max_reward"],
            "mean_sum_reward": act_clean["mean_sum_reward"],
        }
    )
    for h in (50, 25, 10):
        pol_ah, _, prep_ah, post_ah = load_policy_custom(ACT_CKPT, n_action_steps_override=h)
        res_ah = eval_rollouts(pol_ah, prep_ah, post_ah, f"ACT_H{h}", f"horizon_{h}", n_episodes=20)
        horizon_results.append(
            {
                "model": "ACT",
                "chunk_horizon": h,
                "success_rate_pct": res_ah["success_rate_pct"],
                "mean_max_reward": res_ah["mean_max_reward"],
                "mean_sum_reward": res_ah["mean_sum_reward"],
            }
        )
        del pol_ah
        torch.cuda.empty_cache()

    (RESULTS_DIR / "eval_horizon_pareto.json").write_text(json.dumps(horizon_results, indent=2), encoding="utf-8")
    print("\nALL EXTENDED TESTS COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
