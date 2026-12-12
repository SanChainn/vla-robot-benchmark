"""
One-command custom scenario tester for SmolVLA / SmolVLA-Robust / ACT checkpoints.

Allows anyone to test any custom text prompt, random cube seed, and camera degradation
(brightness/glare, Gaussian noise, motion blur, workspace occlusion) live in MuJoCo and
export an annotated MP4 video.

Example:
  python scripts/interactive_demo.py \
    --ckpt_dir outputs/train/smolvla_robust_aloha/checkpoints/006000/pretrained_model \
    --prompt "Lift the red block with the right arm and hand it to the left arm." \
    --seed 2026 --brightness 0.65 --blur 5 --occlusion 0.04 \
    --out_video assets/custom_test.mp4
"""

from __future__ import annotations

import argparse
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


def draw_hud(frame_rgb: np.ndarray, prompt: str, step: int, reward: float, max_r: float, tags: str) -> np.ndarray:
    img = Image.fromarray(frame_rgb).resize((640, 480), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (640, 534), (16, 20, 28))
    draw = ImageDraw.Draw(canvas)
    status = "SUCCESS (4/4)" if max_r >= 4.0 else f"Stage {int(max_r)}/4"
    bar_bg = (28, 95, 55) if max_r >= 4.0 else (20, 38, 66)
    draw.rectangle([(0, 0), (640, 28)], fill=bar_bg)
    draw.rectangle([(0, 28), (640, 54)], fill=(24, 28, 36))
    draw.text((10, 7), f"Step {step:03d}/400 | Reward {reward:.0f} ({status}) | {tags}", fill=(255, 255, 255))
    short_p = prompt if len(prompt) <= 82 else prompt[:79] + "..."
    draw.text((10, 35), f"Prompt: \"{short_p}\"", fill=(210, 225, 245))
    canvas.paste(img, (0, 54))
    return np.asarray(canvas)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run a custom live MuJoCo test with any prompt & camera stress.")
    ap.add_argument(
        "--ckpt_dir",
        default=str(ROOT / "outputs/train/smolvla_robust_aloha/checkpoints/006000/pretrained_model"),
        help="Local pretrained_model path or HuggingFace Hub repo ID",
    )
    ap.add_argument("--prompt", default=TASK_INSTRUCTION, help="Custom natural-language instruction")
    ap.add_argument("--seed", type=int, default=2026, help="Random seed controlling initial cube position")
    ap.add_argument("--num_steps", type=int, default=5, help="Flow-matching denoising steps (SmolVLA only)")
    ap.add_argument("--brightness", type=float, default=1.0, help="Brightness scale (<1 low-light, >1 glare)")
    ap.add_argument("--noise", type=float, default=0.0, help="Gaussian noise sigma (e.g. 0.05)")
    ap.add_argument("--blur", type=float, default=0.0, help="Horizontal motion blur kernel width in px (e.g. 9)")
    ap.add_argument("--occlusion", type=float, default=0.0, help="Workspace blackout box fraction (e.g. 0.04)")
    ap.add_argument("--max_steps", type=int, default=400)
    ap.add_argument("--out_video", default=str(ROOT / "assets/custom_test.mp4"))
    args = ap.parse_args()

    policy, _, prep, post = load_policy_custom(args.ckpt_dir, num_steps_override=args.num_steps)
    env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    rng = np.random.default_rng(args.seed)

    policy.reset()
    obs, _ = env.reset(seed=args.seed)
    patch_box = None
    if args.occlusion > 0.0:
        h, w = obs["pixels"]["top"].shape[:2]
        patch_box = make_static_patch_mask(h, w, args.occlusion, args.seed)

    tags = []
    if args.brightness != 1.0:
        tags.append(f"bright={args.brightness:.2f}x")
    if args.blur > 0:
        tags.append(f"blur={int(args.blur)}px")
    if args.noise > 0:
        tags.append(f"noise={args.noise:.2f}")
    if args.occlusion > 0:
        tags.append(f"occ={args.occlusion*100:.0f}%")
    tag_str = ", ".join(tags) if tags else "clean"

    frames = []
    max_r = 0.0
    try:
        for step in range(args.max_steps):
            frame = obs["pixels"]["top"].copy()
            if args.brightness != 1.0:
                frame = apply_visual_perturbation(frame, "brightness", args.brightness, rng)
            if args.blur > 0:
                frame = apply_visual_perturbation(frame, "motion_blur", args.blur, rng)
            if args.noise > 0:
                frame = apply_visual_perturbation(frame, "gaussian_noise", args.noise, rng)
            if patch_box is not None:
                y0, y1, x0, x1 = patch_box
                frame[y0:y1, x0:x1, :] = 0

            proc = preprocess_observation({"pixels": {"top": frame[None, ...]}, "agent_pos": obs["agent_pos"][None, ...]})
            proc["task"] = [args.prompt]
            proc = prep(proc)

            with torch.inference_mode(), amp_ctx:
                action = policy.select_action(proc)
            action_np = post(action).squeeze(0).detach().float().cpu().numpy()

            obs, reward, terminated, truncated, _ = env.step(action_np)
            r_val = float(reward)
            max_r = max(max_r, r_val)
            if step % 2 == 0:
                frames.append(draw_hud(frame, args.prompt, step, r_val, max_r, tag_str))
            if terminated or truncated:
                break
    finally:
        env.close()

    out_path = Path(args.out_video)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(out_path), mode="w")
    stream = container.add_stream("libx264", rate=25)
    stream.width = 640
    stream.height = 534
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "20"}
    for f in frames:
        for pkt in stream.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()

    print(
        f"Custom test finished | Seed={args.seed} | Conditions={tag_str} | "
        f"Max Stage={int(max_r)}/4 ({'SUCCESS' if max_r >= 4 else 'INCOMPLETE'}) | Saved: {out_path}"
    )


if __name__ == "__main__":
    main()
