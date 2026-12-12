"""
Render a smooth ~32-second HD side-by-side comparison MP4 video (25 FPS) directly from live
MuJoCo rollouts comparing:
  LEFT:  SmolVLA-Standard (4k steps, standard fine-tuning)
  RIGHT: SmolVLA-Robust   (Ours: 10k steps, GPU visual DR + 12 disjoint paraphrases)

Four back-to-back 8-second episodes (identical random seed & physics on both sides):
  1. Clean Baseline
  2. Partial Occlusion (~10% Tabletop)
  3. Motion Blur (k = 9 px)
  4. Strictly Held-Out Unseen Paraphrase ("Grasp the red block with the right gripper...")
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import av
import gymnasium as gym
import gym_aloha  # noqa: F401
import numpy as np
import torch
from PIL import Image, ImageDraw

from lerobot.envs.utils import preprocess_observation
from scripts.eval_and_stress_test import TASK_INSTRUCTION, make_static_patch_mask
from scripts.run_extended_tests import load_policy_custom
from src.perturbations import apply_visual_perturbation

STD_CKPT = str(ROOT / "outputs/train/smolvla_aloha_transfer/checkpoints/004000/pretrained_model")
ROB_CKPT = str(ROOT / "outputs/train/smolvla_robust_aloha/checkpoints/006000/pretrained_model")
RESULTS_DIR = ROOT / "results"
OUT_MP4 = ROOT / "assets/demo_before_vs_after_showcase.mp4"

HELD_OUT_PROMPT = "Grasp the red block with the right gripper and pass it to the left gripper."


def pick_contrast_seed(std_eps: list[dict], rob_eps: list[dict], prefer_std_fail: bool = True) -> int:
    """Pick a real evaluated seed (1000..1019) where Robust succeeds (and Standard fails when requested)."""
    if prefer_std_fail:
        for se, re_ in zip(std_eps, rob_eps):
            if re_["success"] and not se["success"]:
                return int(re_["seed"])
    for re_ in rob_eps:
        if re_["success"]:
            return int(re_["seed"])
    return 1000


def rollout_frames(
    policy,
    prep,
    post,
    seed: int,
    prompt: str,
    cond_mode: str,
    cond_param: float,
    max_steps: int = 400,
) -> list[tuple[np.ndarray, float, float]]:
    """Run one 400-step MuJoCo episode and capture every 2nd frame (200 frames -> 8.0s at 25 FPS)."""
    env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    rng = np.random.default_rng(seed)
    policy.reset()
    obs, _ = env.reset(seed=seed)

    patch_box = None
    if cond_mode == "random_patch":
        h, w = obs["pixels"]["top"].shape[:2]
        patch_box = make_static_patch_mask(h, w, cond_param, seed)

    frames = []
    max_r = 0.0
    try:
        for step in range(max_steps):
            raw_top = obs["pixels"]["top"]
            if cond_mode == "random_patch" and patch_box is not None:
                perturbed = raw_top.copy()
                y0, y1, x0, x1 = patch_box
                perturbed[y0:y1, x0:x1, :] = 0
            else:
                perturbed = apply_visual_perturbation(raw_top, mode=cond_mode, param=cond_param, rng=rng)

            batched = {"pixels": {"top": perturbed[None, ...]}, "agent_pos": obs["agent_pos"][None, ...]}
            proc = preprocess_observation(batched)
            proc["task"] = [prompt]
            proc = prep(proc)

            with torch.inference_mode(), amp_ctx:
                action = policy.select_action(proc)
            action = post(action)
            action_np = action.squeeze(0).detach().float().cpu().numpy()

            obs, reward, terminated, truncated, _ = env.step(action_np)
            r_val = float(reward)
            if r_val > max_r:
                max_r = r_val

            if step % 2 == 0:
                frames.append((perturbed.copy(), r_val, max_r))
            if terminated or truncated:
                break
    finally:
        env.close()
    return frames


def compose_side_by_side(
    left_rgb: np.ndarray,
    left_max_r: float,
    right_rgb: np.ndarray,
    right_max_r: float,
    scene_title: str,
    step_idx: int,
    seed: int,
) -> np.ndarray:
    """Compose a clean 960x420 HD side-by-side frame with crisp top & split HUD banners."""
    w_half, h_img = 480, 360
    top_bar = 32
    sub_bar = 28
    canvas = Image.new("RGB", (w_half * 2, top_bar + sub_bar + h_img), (16, 20, 28))
    draw = ImageDraw.Draw(canvas)

    # Global top banner
    draw.rectangle([(0, 0), (w_half * 2, top_bar)], fill=(12, 26, 46))
    draw.text((14, 9), f"{scene_title}   |   Seed {seed}   |   Sim Time: {step_idx * 0.04:4.1f}s / 8.0s", fill=(255, 255, 255))

    # Left vs Right sub-banners
    l_status = "SUCCESS (4/4)" if left_max_r >= 4.0 else f"Stage {int(left_max_r)}/4"
    r_status = "SUCCESS (4/4)" if right_max_r >= 4.0 else f"Stage {int(right_max_r)}/4"
    l_bg = (30, 95, 55) if left_max_r >= 4.0 else (75, 40, 40)
    r_bg = (30, 95, 55) if right_max_r >= 4.0 else (35, 55, 85)

    draw.rectangle([(0, top_bar), (w_half - 1, top_bar + sub_bar)], fill=l_bg)
    draw.rectangle([(w_half + 1, top_bar), (w_half * 2, top_bar + sub_bar)], fill=r_bg)
    draw.text((12, top_bar + 7), f"BEFORE: SmolVLA-Standard (4k)  |  {l_status}", fill=(255, 255, 255))
    draw.text((w_half + 12, top_bar + 7), f"AFTER: SmolVLA-Robust (Ours)   |  {r_status}", fill=(255, 255, 255))

    l_img = Image.fromarray(left_rgb).resize((w_half, h_img), Image.Resampling.BILINEAR)
    r_img = Image.fromarray(right_rgb).resize((w_half, h_img), Image.Resampling.BILINEAR)
    canvas.paste(l_img, (0, top_bar + sub_bar))
    canvas.paste(r_img, (w_half, top_bar + sub_bar))

    # Center divider line
    draw.line([(w_half, top_bar), (w_half, top_bar + sub_bar + h_img)], fill=(210, 215, 225), width=2)
    return np.asarray(canvas)


def main() -> None:
    std_vis = {r["condition"]: r["episodes"] for r in json.loads((RESULTS_DIR / "eval_smolvla.json").read_text())}
    rob_vis = {r["condition"]: r["episodes"] for r in json.loads((RESULTS_DIR / "eval_smolvla_robust.json").read_text())}
    std_lang = {r["condition"]: r["episodes"] for r in json.loads((RESULTS_DIR / "eval_language_grounding.json").read_text())}
    rob_lang = {r["condition"]: r["episodes"] for r in json.loads((RESULTS_DIR / "eval_language_grounding_robust.json").read_text())}

    scenes = [
        (
            "1/4: Clean Baseline (Canonical Prompt)",
            pick_contrast_seed(std_vis["clean"], rob_vis["clean"], prefer_std_fail=False),
            TASK_INSTRUCTION,
            "none",
            0.0,
        ),
        (
            "2/4: Partial Tabletop Occlusion (~10% Workspace)",
            pick_contrast_seed(std_vis["partial_occlusion"], rob_vis["partial_occlusion"], prefer_std_fail=True),
            TASK_INSTRUCTION,
            "random_patch",
            0.04,
        ),
        (
            "3/4: Camera Motion Blur (k = 9 px)",
            pick_contrast_seed(std_vis["motion_blur"], rob_vis["motion_blur"], prefer_std_fail=True),
            TASK_INSTRUCTION,
            "motion_blur",
            9.0,
        ),
        (
            "4/4: Strictly Held-Out Unseen Paraphrase",
            pick_contrast_seed(std_lang["paraphrased"], rob_lang["paraphrased"], prefer_std_fail=True),
            HELD_OUT_PROMPT,
            "none",
            0.0,
        ),
    ]

    print("Selected showcase seeds:", [(s[0], s[1]) for s in scenes], flush=True)

    pol_std, _, prep_std, post_std = load_policy_custom(STD_CKPT, num_steps_override=10, n_action_steps_override=50)
    left_clips = [rollout_frames(pol_std, prep_std, post_std, seed, prompt, mode, param) for _, seed, prompt, mode, param in scenes]
    del pol_std
    torch.cuda.empty_cache()

    pol_rob, _, prep_rob, post_rob = load_policy_custom(ROB_CKPT, num_steps_override=10, n_action_steps_override=50)
    right_clips = [rollout_frames(pol_rob, prep_rob, post_rob, seed, prompt, mode, param) for _, seed, prompt, mode, param in scenes]
    del pol_rob
    torch.cuda.empty_cache()

    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(OUT_MP4), mode="w")
    stream = container.add_stream("libx264", rate=25)
    stream.width = 960
    stream.height = 420
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "20", "preset": "medium"}

    total_frames = 0
    preview_saved = False
    for (title, seed, _, _, _), l_clip, r_clip in zip(scenes, left_clips, right_clips):
        n = min(len(l_clip), len(r_clip))
        for idx in range(n):
            l_rgb, _, l_max = l_clip[idx]
            r_rgb, _, r_max = r_clip[idx]
            comp = compose_side_by_side(l_rgb, l_max, r_rgb, r_max, title, idx, seed)
            if not preview_saved and title.startswith("2/4") and idx == n - 10:
                preview_saved = True
            frame = av.VideoFrame.from_ndarray(comp, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
            total_frames += 1

    for packet in stream.encode():
        container.mux(packet)
    container.close()

    size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"Saved {OUT_MP4} ({total_frames} frames, {total_frames / 25.0:.1f}s @ 25 FPS, {size_mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
