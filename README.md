# SmolVLA vs. ACT on MuJoCo ALOHA: Robustness and Latency Experiments

This repository contains my fine-tuning, evaluation, and latency profiling code comparing [SmolVLA](https://huggingface.co/lerobot/smolvla_base) (450M) against an ACT baseline (52M) on `gym_aloha/AlohaTransferCube-v0` (14-DoF bimanual cube handover) using a single RTX 4090.

When I first fine-tuned SmolVLA on the standard 50-episode ALOHA human dataset, it beat ACT on clean frames (55% vs. 40%) using fewer steps. However, once I tested realistic camera degradations and reworded prompts, a few clear failure modes showed up:

- A small black patch covering ~10% of the table dropped SmolVLA from 55% to 5%, even when the red cube remained visible.
- Horizontal motion blur (`k = 9 px`) dropped it to 0%.
- Rewording the text instruction to a simple synonym dropped it from 55% to 0%, because the dataset repeats one exact sentence across all 20,000 frames.
- On the other side, ACT collapsed completely (0%) under Gaussian pixel noise (`sigma = 0.05`), where SmolVLA still completed 30% of episodes.

To fix the SmolVLA failure modes without losing clean accuracy, I ran a second fine-tuning stage (`SmolVLA-Robust`, +6,000 steps) adding fast per-sample GPU image augmentations (40% clean, 60% randomized exposure, noise, blur, and cutout) plus 12 paraphrased training instructions. The test paraphrase was kept strictly out of the training list.

---

## Summary of Results

All evaluation numbers below use the same 20 random seeds (`1000..1019`, 400 steps max). ALOHA Transfer Cube scores each episode from `0` to `4` (`1`: right touch, `2`: right lift, `3`: handover contact, `4`: full left-arm transfer).

### 1. Visual Stress Tests (6 Camera Conditions)

| Condition | ACT (52M, 6k steps) | SmolVLA-Standard (450M, 4k) | SmolVLA-Robust (450M, 10k) |
| :--- | :---: | :---: | :---: |
| Clean (10 denoise steps) | 40.0% (`2.60`) | 55.0% (`2.85`) | **60.0%** (`2.90`) |
| Clean (5 denoise steps) | - | 60.0% (`2.70`) | **70.0%** (`3.30`) |
| Low-light (`0.55x` brightness) | 50.0% (`2.90`) | 35.0% (`2.40`) | **70.0%** (`3.35`) |
| Overexposure (`1.65x` brightness) | **55.0%** (`2.90`) | 35.0% (`2.35`) | 50.0% (`2.65`) |
| Gaussian noise (`sigma = 0.05`) | 0.0% (`0.00`) | 30.0% (`1.55`) | **35.0%** (`2.30`) |
| Partial occlusion (~10% of table) | 20.0% (`1.15`) | 5.0% (`0.80`) | **40.0%** (`2.25`) |
| Motion blur (`k = 9 px`) | 5.0% (`1.55`) | 0.0% (`0.80`) | **65.0%** (`3.10`) |
| **Mean across 6 conditions (S=10)** | **28.3%** (`1.85`) | **26.7%** (`1.79`) | **53.3%** (`2.76`) |

![Visual Robustness Comparison](assets/fig2_robustness_stress.png)

A few things stood out from the stress tests:
- ACT handled brightness changes well (`50%` dark, `55%` bright) thanks to ImageNet ResNet-18 features, but early conv layers broke completely under pixel-level Gaussian noise (`0%`).
- Stage-2 domain randomization roughly doubled SmolVLA's 6-condition average (`26.7% -> 53.3%`), with the biggest jumps on motion blur (`0% -> 65%`), partial occlusion (`5% -> 40%`), and low light (`35% -> 70%`).

---

### 2. Prompt Sensitivity and Replanning Horizon

#### Language prompts (SmolVLA, 10 denoising steps)

| Prompt Type | Text | SmolVLA-Standard | SmolVLA-Robust |
| :--- | :--- | :---: | :---: |
| Canonical | `"Pick up the cube with the right arm and transfer it to the left arm."` | 55.0% (`2.85`) | **60.0%** (`2.90`) |
| Held-out paraphrase | `"Grasp the red block with the right gripper and pass it to the left gripper."` | 0.0% (`0.00`) | **55.0%** (`2.90`) |
| Empty | `""` | 0.0% (`0.15`) | **0.0%** (`0.00`) |
| Adversarial | `"Do not touch the cube; keep both robot arms completely still."` | 0.0% (`0.35`) | 35.0% (`1.80`) |

Adding 12 disjoint paraphrases fixed the held-out phrasing drop (`0% -> 55%`) while keeping empty prompts at `0%`. One side effect worth noting: the adversarial prompt also went from `0%` to `35%`. Training only on positive paraphrases makes the model respond broadly to keywords like "cube" and "arms", so real deployments also need negative ("do nothing") examples if refusal behavior matters.

#### Action chunk horizon (`n_action_steps`, clean baseline)

| Model | `H = 100` | `H = 50` | `H = 25` | `H = 10` |
| :--- | :---: | :---: | :---: | :---: |
| SmolVLA (5 denoise steps) | - | **60.0%** (`2.70`) | **30.0%** (`2.00`) | **30.0%** (`2.15`) |
| ACT (no temporal ensembling) | 40.0% (`2.60`) | **45.0%** (`2.75`) | 5.0% (`1.40`) | 0.0% (`0.55`) |

Without temporal ensembling, re-querying ACT every 10 or 25 steps caused oscillation between different human demonstration modes (`45% -> 5% -> 0%`). SmolVLA was less sensitive and kept 30% success even at `H = 10`, though `H = 50` worked best for both.

![Language Grounding and Replanning Horizon](assets/fig4_vla_diagnostics.png)

---

### 3. RTX 4090 Latency, Control Frequency, and VRAM

Timed with CUDA events (15 warmup + 80 measured `predict_action_chunk` passes, `batch_size = 1`, idle RTX 4090 on Windows):

| Model | Precision | Denoise Steps | Clean Success | Chunk Mean (ms) | Chunk p95 (ms) | Raw Hz (`H=1`) | Effective Hz (`H=25`) | Effective Hz (`H=50`) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SmolVLA-Robust | BF16 | 5 | **70.0%** | **439.7** | **566.6** | 2.3 Hz | **56.9 Hz** | **113.7 Hz** | 924 MB |
| SmolVLA-Robust | BF16 | 10 | 60.0% | 739.9 | 885.3 | 1.4 Hz | 33.8 Hz | 67.6 Hz | 924 MB |
| SmolVLA-Standard | FP32 | 10 | 55.0% | 811.5 | 1,166.0 | 1.2 Hz | 30.8 Hz | 61.6 Hz | 924 MB |
| SmolVLA-Standard | BF16 | 20 | 55.0% | 1,488.1 | 1,827.5 | 0.7 Hz | 16.8 Hz | 33.6 Hz | 924 MB |
| ACT | FP32 | - | 40.0% | **19.5** | **33.4** | **51.3 Hz** | **1,282.5 Hz** | **2,565.0 Hz** | **266 MB** |
| ACT | BF16 | - | 40.0% | 25.8 | 39.2 | 38.7 Hz | 968.0 Hz | 1,936.0 Hz | 275 MB |

Cutting SmolVLA's Euler flow-matching steps from 10 to 5 actually gave the highest clean success (`70.0%` on SmolVLA-Robust) while dropping chunk latency by 40% (`113.7 Hz` amortized at `H = 50`). Going up to 20 steps added no accuracy and fell below the 50 Hz ALOHA target (`33.6 Hz`). For small `batch_size = 1` runs in eager PyTorch on Windows, `autocast(bfloat16)` added enough dispatch overhead that ACT ran faster in FP32 (`19.5 ms` vs. `25.8 ms`).

![RTX 4090 Latency and Control Frequency](assets/fig3_latency_pareto_hz.png)

---

### 4. Training Curves

- **SmolVLA Stage 1 (0-4k steps, clean):** loss `1.013 -> 0.024` (~34 min on RTX 4090).
- **SmolVLA-Robust Stage 2 (4k-10k steps, DR + paraphrases):** loss started at `0.050` with the new augmentations and converged to `0.023` (~39 min, `lr: 5e-5 -> 2.5e-6`).
- **ACT (0-6k steps):** L1 + KL loss `15.035 -> 0.147` (~44 min).

![Training Curves](assets/fig1_training_curves.png)

---

## Rollout Examples

| SmolVLA-Robust (Clean) | ACT Baseline (Clean) |
| :---: | :---: |
| ![SmolVLA-Robust Clean](assets/rollout_smolvla_robust_clean.gif) | ![ACT Clean](assets/rollout_act_clean.gif) |

| SmolVLA-Standard (Partial Occlusion - 5%) | SmolVLA-Robust (Partial Occlusion - 40%) |
| :---: | :---: |
| ![SmolVLA-Standard Occlusion](assets/rollout_smolvla_partial_occlusion.gif) | ![SmolVLA-Robust Occlusion](assets/rollout_smolvla_robust_partial_occlusion.gif) |

| SmolVLA-Standard (Motion Blur - 0%) | SmolVLA-Robust (Motion Blur - 65%) |
| :---: | :---: |
| ![SmolVLA-Standard Motion Blur](assets/rollout_smolvla_motion_blur.gif) | ![SmolVLA-Robust Motion Blur](assets/rollout_smolvla_robust_motion_blur.gif) |

---

## Repository Layout

```text
vla_robot_benchmark/
├── configs/benchmark_config.yaml       # Training, eval, and perturbation settings
├── src/perturbations.py                # Brightness, noise, motion blur, and cutout transforms
├── scripts/
│   ├── smoke_test_env.py               # Quick CUDA + MuJoCo + dataset check
│   ├── prepare_smolvla_aloha.py        # Download lerobot/smolvla_base and clear feature schema
│   ├── train_policy.py                 # Stage-1 LeRobot training wrapper (Windows-safe)
│   ├── train_smolvla_robust.py         # Stage-2 GPU visual DR + 12 disjoint paraphrases
│   ├── parse_train_log.py              # Parse LeRobot step logs into exact-step CSVs
│   ├── eval_and_stress_test.py         # 4-condition eval + GIF export
│   ├── run_extended_tests.py           # Language sensitivity, horizon trade-off, blur & glare
│   ├── eval_smolvla_robust.py          # Full Stage-2 evaluation script
│   ├── interactive_demo.py             # Test any custom prompt, seed, or camera stress -> MP4
│   ├── render_showcase_video.py        # Render side-by-side before/after MP4
│   ├── benchmark_latency.py            # CUDA-event latency and peak VRAM profiler
│   └── generate_plots.py               # Rebuild all 4 figures from results/
├── results/                            # Logged CSVs and per-episode JSONs
└── assets/                             # Figures and rollout GIFs
```

---

## How to Run

### Setup

```bash
conda create -n vla_env python=3.11 -y
conda activate vla_env
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python scripts/smoke_test_env.py
python scripts/prepare_smolvla_aloha.py
```

### Training

```bash
# Stage 1: SmolVLA-Standard (4k steps)
python scripts/train_policy.py --policy.path=data/smolvla_base_aloha \
  --dataset.repo_id=lerobot/aloha_sim_transfer_cube_human --batch_size=32 --steps=4000 \
  --eval_freq=-1 --save_freq=2000 --log_freq=50 --num_workers=4 --policy.use_amp=true \
  --output_dir=outputs/train/smolvla_aloha_transfer --job_name=smolvla_aloha_transfer \
  --policy.device=cuda --policy.push_to_hub=false --wandb.enable=false --seed=42

# ACT baseline (6k steps)
python scripts/train_policy.py --policy.type=act \
  --dataset.repo_id=lerobot/aloha_sim_transfer_cube_human --batch_size=32 --steps=6000 \
  --eval_freq=-1 --save_freq=3000 --log_freq=50 --num_workers=4 --policy.use_amp=true \
  --output_dir=outputs/train/act_aloha_transfer --job_name=act_aloha_transfer \
  --policy.device=cuda --policy.push_to_hub=false --wandb.enable=false --seed=42

# Stage 2: SmolVLA-Robust (+6k steps with GPU DR and paraphrases)
python scripts/train_smolvla_robust.py \
  --policy.path=outputs/train/smolvla_aloha_transfer/checkpoints/004000/pretrained_model \
  --dataset.repo_id=lerobot/aloha_sim_transfer_cube_human --batch_size=32 --steps=6000 \
  --eval_freq=-1 --save_freq=3000 --log_freq=50 --num_workers=4 --policy.use_amp=true \
  --policy.optimizer_lr=5e-5 --policy.scheduler_warmup_steps=300 --policy.scheduler_decay_steps=6000 \
  --policy.scheduler_decay_lr=2.5e-6 --output_dir=outputs/train/smolvla_robust_aloha \
  --job_name=smolvla_robust_aloha --policy.device=cuda --policy.push_to_hub=false \
  --wandb.enable=false --seed=100
```

### Evaluation and Custom Testing

```bash
python scripts/eval_and_stress_test.py --ckpt_dir outputs/train/smolvla_aloha_transfer/checkpoints/004000/pretrained_model --model_label SmolVLA --n_episodes 20 --out_json results/eval_smolvla.json
python scripts/eval_and_stress_test.py --ckpt_dir outputs/train/act_aloha_transfer/checkpoints/006000/pretrained_model --model_label ACT --n_episodes 20 --out_json results/eval_act.json
python scripts/run_extended_tests.py
python scripts/eval_smolvla_robust.py
python scripts/benchmark_latency.py \
  --smolvla_ckpt outputs/train/smolvla_aloha_transfer/checkpoints/004000/pretrained_model \
  --act_ckpt outputs/train/act_aloha_transfer/checkpoints/006000/pretrained_model
python scripts/generate_plots.py

# Run a single live episode with any custom prompt, cube seed, and camera stress
python scripts/interactive_demo.py \
  --ckpt_dir outputs/train/smolvla_robust_aloha/checkpoints/006000/pretrained_model \
  --prompt "Lift the red block with the right gripper and pass it to the left arm." \
  --seed 2026 --brightness 0.65 --blur 5 --occlusion 0.04 \
  --out_video assets/custom_test.mp4
```

---

## Author

San Chain Tun ([github.com/SanChainn](https://github.com/SanChainn))  
Ph.D. Candidate, Graduate School of Engineering, University of Miyazaki
