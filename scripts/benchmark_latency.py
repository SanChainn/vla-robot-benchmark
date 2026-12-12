"""
Real-Time Control-Loop Latency, Control Frequency (Hz), and GPU VRAM Profiler on RTX 4090.

Benchmarks:
- SmolVLA (450M Vision-Language-Action): FP32 vs BF16 AMP, denoising steps {5, 10, 20},
  and action-chunk execution horizons {1, 10, 25, 50}.
- ACT Baseline (Visuomotor Transformer): FP32 vs BF16 AMP, action-chunk horizons {1, 10, 25, 50, 100}.

Outputs exact CUDA-event-timed median/mean/p95 inference latency (ms), amortized control
frequency (Hz), and peak VRAM (MB) into `results/latency_benchmark.csv` and `.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

import lerobot.policies.act.configuration_act  # noqa: F401
import lerobot.policies.smolvla.configuration_smolvla  # noqa: F401
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

TASK_INSTRUCTION = "Pick up the cube with the right arm and transfer it to the left arm."


def profile_model(
    ckpt_dir: str,
    model_label: str,
    precisions: list[str],
    denoise_steps_list: list[int | None],
    chunk_horizons: list[int],
    warmup: int = 15,
    iters: int = 80,
) -> list[dict]:
    rows = []
    device = "cuda"

    for prec in precisions:
        for d_steps in denoise_steps_list:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            cfg = PreTrainedConfig.from_pretrained(ckpt_dir)
            cfg.device = device
            if d_steps is not None and hasattr(cfg, "num_steps"):
                cfg.num_steps = int(d_steps)
            policy_cls = get_policy_class(cfg.type)
            policy = policy_cls.from_pretrained(ckpt_dir, config=cfg).to(device).eval()

            preprocessor, _ = make_pre_post_processors(
                policy_cfg=cfg,
                pretrained_path=ckpt_dir,
                preprocessor_overrides={
                    "device_processor": {"device": device},
                    "rename_observations_processor": {"rename_map": {}},
                },
            )

            dummy_batch = {
                "observation.images.top": torch.rand(1, 3, 480, 640, dtype=torch.float32),
                "observation.state": torch.zeros(1, 14, dtype=torch.float32),
                "task": [TASK_INSTRUCTION],
            }
            proc_batch = preprocessor(dummy_batch)

            amp_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if prec == "bf16"
                else nullcontext()
            )

            # Force full chunk prediction every iteration (predict_action_chunk) to measure raw model forward pass
            for _ in range(warmup):
                with torch.inference_mode(), amp_ctx:
                    _ = policy.predict_action_chunk(proc_batch)
            torch.cuda.synchronize()

            timings_ms = []
            for _ in range(iters):
                start_ev = torch.cuda.Event(enable_timing=True)
                end_ev = torch.cuda.Event(enable_timing=True)
                start_ev.record()
                with torch.inference_mode(), amp_ctx:
                    _ = policy.predict_action_chunk(proc_batch)
                end_ev.record()
                torch.cuda.synchronize()
                timings_ms.append(start_ev.elapsed_time(end_ev))

            peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            mean_ms = float(np.mean(timings_ms))
            p50_ms = float(np.percentile(timings_ms, 50))
            p95_ms = float(np.percentile(timings_ms, 95))
            raw_hz = 1000.0 / mean_ms

            for horizon in chunk_horizons:
                if hasattr(cfg, "chunk_size") and horizon > int(cfg.chunk_size):
                    continue
                amortized_ms = mean_ms / float(horizon)
                effective_hz = 1000.0 / amortized_ms
                row = {
                    "model": model_label,
                    "precision": prec.upper(),
                    "denoise_steps": d_steps if d_steps is not None else "N/A",
                    "chunk_horizon": horizon,
                    "chunk_infer_mean_ms": round(mean_ms, 2),
                    "chunk_infer_p50_ms": round(p50_ms, 2),
                    "chunk_infer_p95_ms": round(p95_ms, 2),
                    "raw_chunk_hz": round(raw_hz, 2),
                    "amortized_step_ms": round(amortized_ms, 3),
                    "effective_control_hz": round(effective_hz, 1),
                    "peak_vram_mb": round(peak_vram_mb, 1),
                }
                rows.append(row)

            print(
                f"[{model_label:8s} | {prec.upper():4s} | steps={str(d_steps):>4s}] "
                f"chunk_infer={mean_ms:6.2f} ms (p95={p95_ms:6.2f} ms) | "
                f"raw={raw_hz:5.1f} Hz | VRAM={peak_vram_mb:6.0f} MB"
            )
            del policy
            torch.cuda.empty_cache()

    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smolvla_ckpt", required=True)
    ap.add_argument("--act_ckpt", required=True)
    ap.add_argument("--out_dir", default=str(Path(__file__).resolve().parents[1] / "results"))
    args = ap.parse_args()

    all_rows = []
    all_rows.extend(
        profile_model(
            ckpt_dir=args.smolvla_ckpt,
            model_label="SmolVLA",
            precisions=["fp32", "bf16"],
            denoise_steps_list=[5, 10, 20],
            chunk_horizons=[1, 10, 25, 50],
        )
    )
    all_rows.extend(
        profile_model(
            ckpt_dir=args.act_ckpt,
            model_label="ACT",
            precisions=["fp32", "bf16"],
            denoise_steps_list=[None],
            chunk_horizons=[1, 10, 25, 50, 100],
        )
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "latency_benchmark.csv"
    json_path = out_dir / "latency_benchmark.json"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_rows, f, indent=2)

    print(f"Saved RTX 4090 latency benchmarks to:\n  {csv_path}\n  {json_path}")


if __name__ == "__main__":
    main()
