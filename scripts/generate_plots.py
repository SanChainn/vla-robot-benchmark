"""
Generate publication-grade 300-DPI benchmark figures for the 3-way controlled VLA study:
1. assets/fig1_training_curves.png     - Stage-1 SmolVLA + Stage-2 SmolVLA-Robust & ACT loss curves
2. assets/fig2_robustness_stress.png   - 3-way comparison across 6 camera stress conditions + mean
3. assets/fig3_latency_pareto_hz.png   - RTX 4090 latency (ms), control frequency (Hz) & VRAM profile
4. assets/fig4_vla_diagnostics.png     - Before vs. After zero-shot language grounding & horizon trade-off
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ASSETS = ROOT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def plot_training_curves() -> None:
    smol_csv = RES / "train_log_smolvla_aloha_transfer.csv"
    rob_csv = RES / "train_log_smolvla_robust_aloha.csv"
    act_csv = RES / "train_log_act_aloha_transfer.csv"
    if not smol_csv.exists() or not act_csv.exists():
        print("Skipping Fig 1 (missing training CSVs)")
        return

    df_s = pd.read_csv(smol_csv)
    df_a = pd.read_csv(act_csv)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4), dpi=300)

    axes[0].plot(df_s["step"], df_s["loss"], color="#5b9bd5", lw=2.0, label="Stage 1: SmolVLA-Standard (0-4k, clean)")
    if rob_csv.exists():
        df_r = pd.read_csv(rob_csv)
        axes[0].plot(
            df_r["step"] + 4000,
            df_r["loss"],
            color="#1f4e79",
            lw=2.2,
            label="Stage 2: SmolVLA-Robust (4k-10k, DR + paraphrases)",
        )
        axes[0].axvline(4000, color="#444444", linestyle="--", lw=1.1, alpha=0.8)
        axes[0].text(4150, 0.78, "Stage-2 DR +\nParaphrases", fontsize=8.5, color="#333333")
    axes[0].set_title("SmolVLA Two-Stage Fine-Tuning Loss (RTX 4090)", fontweight="bold", pad=8)
    axes[0].set_xlabel("Cumulative Optimization Step (batch_size=32)")
    axes[0].set_ylabel("Flow-Matching Loss")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper right")

    axes[1].plot(df_a["step"], df_a["loss"], color="#c55a11", lw=2.1, label="ACT Baseline (52M CVAE + Transformer)")
    axes[1].set_title("ACT Baseline Training Loss (RTX 4090)", fontweight="bold", pad=8)
    axes[1].set_xlabel("Optimization Step (batch_size=32)")
    axes[1].set_ylabel("L1 + KL Action Chunking Loss")
    axes[1].legend(frameon=False, fontsize=8.5, loc="upper right")

    fig.tight_layout(w_pad=3.0)
    out = ASSETS / "fig1_training_curves.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_robustness() -> None:
    smol_json = RES / "eval_smolvla.json"
    rob_json = RES / "eval_smolvla_robust.json"
    act_json = RES / "eval_act.json"
    if not smol_json.exists() or not act_json.exists() or not rob_json.exists():
        print("Skipping Fig 2 (missing eval JSONs)")
        return

    map_a = {r["condition"]: r for r in json.loads(act_json.read_text(encoding="utf-8"))}
    map_s = {r["condition"]: r for r in json.loads(smol_json.read_text(encoding="utf-8"))}
    map_r = {r["condition"]: r for r in json.loads(rob_json.read_text(encoding="utf-8"))}

    order = ["clean", "low_light", "overexposure", "sensor_noise", "partial_occlusion", "motion_blur"]
    cond_labels = {
        "clean": "Clean\nBaseline",
        "low_light": "Low-Light\n(0.55x)",
        "overexposure": "Glare\n(1.65x)",
        "sensor_noise": "Gaussian\nNoise",
        "partial_occlusion": "Partial\nOcclusion",
        "motion_blur": "Motion Blur\n(k=9 px)",
    }

    a_succ = [map_a[c]["success_rate_pct"] for c in order]
    s_succ = [map_s[c]["success_rate_pct"] for c in order]
    r_succ = [map_r[c]["success_rate_pct"] for c in order]

    a_rew = [map_a[c]["mean_max_reward"] for c in order]
    s_rew = [map_s[c]["mean_max_reward"] for c in order]
    r_rew = [map_r[c]["mean_max_reward"] for c in order]

    # Append 6-condition mean bar
    labels = [cond_labels[c] for c in order] + ["6-Cond.\nMean"]
    a_succ.append(float(np.mean(a_succ)))
    s_succ.append(float(np.mean(s_succ)))
    r_succ.append(float(np.mean(r_succ)))

    a_rew.append(float(np.mean(a_rew)))
    s_rew.append(float(np.mean(s_rew)))
    r_rew.append(float(np.mean(r_rew)))

    x = np.arange(len(labels))
    w = 0.26

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.0), dpi=300)

    b1 = axes[0].bar(x - w, a_succ, w, label="ACT Baseline (52M, 6k)", color="#c55a11")
    b2 = axes[0].bar(x, s_succ, w, label="SmolVLA-Standard (450M, 4k)", color="#7fa8d4")
    b3 = axes[0].bar(x + w, r_succ, w, label="SmolVLA-Robust (Ours, 10k DR+Para)", color="#1f4e79")
    axes[0].axvline(5.5, color="#555555", linestyle=":", lw=1.1)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.4)
    axes[0].set_ylabel("Task Success Rate (%)")
    axes[0].set_ylim(0, 86)
    axes[0].set_title("3-Way Transfer Success Across 6 Camera Stress Modes", fontweight="bold", pad=10)
    axes[0].legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.95, loc="upper right", fontsize=8.3)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.2,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.1,
                fontweight="bold",
            )

    b4 = axes[1].bar(x - w, a_rew, w, label="ACT Baseline (52M, 6k)", color="#c55a11")
    b5 = axes[1].bar(x, s_rew, w, label="SmolVLA-Standard (450M, 4k)", color="#7fa8d4")
    b6 = axes[1].bar(x + w, r_rew, w, label="SmolVLA-Robust (Ours, 10k DR+Para)", color="#1f4e79")
    axes[1].axvline(5.5, color="#555555", linestyle=":", lw=1.1)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.4)
    axes[1].set_ylabel("Mean Max Stage Reward (0 = None, 4 = Transfer)")
    axes[1].set_ylim(0, 4.15)
    axes[1].set_title("3-Way Manipulation Stage Progress Across 6 Stress Modes", fontweight="bold", pad=10)
    axes[1].legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.95, loc="upper right", fontsize=8.3)
    for bars in (b4, b5, b6):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.06,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold",
            )

    fig.tight_layout(w_pad=2.8)
    out = ASSETS / "fig2_robustness_stress.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_latency() -> None:
    lat_csv = RES / "latency_benchmark.csv"
    if not lat_csv.exists():
        print("Skipping Fig 3 (missing latency CSV)")
        return

    df = pd.read_csv(lat_csv)
    df["d_num"] = pd.to_numeric(df["denoise_steps"], errors="coerce")
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.7), dpi=300)

    raw = df[df["chunk_horizon"] == 1].copy()
    labels = [
        f"{r['model']}\n{r['precision']}" + (f"\n(S={int(r['d_num'])})" if pd.notna(r["d_num"]) else "")
        for _, r in raw.iterrows()
    ]
    colors = ["#1f4e79" if r["model"] == "SmolVLA" else "#c55a11" for _, r in raw.iterrows()]
    xpos = np.arange(len(raw))
    bars = axes[0].bar(xpos, raw["chunk_infer_mean_ms"], color=colors, alpha=0.92, width=0.62)
    axes[0].set_xticks(xpos)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel("Single Action-Chunk Forward Latency (ms)")
    axes[0].set_ylim(0, max(raw["chunk_infer_mean_ms"]) * 1.15)
    axes[0].set_title("RTX 4090 Action-Chunk Forward Latency (Batch=1)", fontweight="bold")
    for bar in bars:
        h = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            h + 18,
            f"{h:.0f} ms" if h >= 100 else f"{h:.1f} ms",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    smol_bf16_5 = df[(df["model"] == "SmolVLA") & (df["precision"] == "BF16") & (df["d_num"] == 5)]
    smol_bf16_10 = df[(df["model"] == "SmolVLA") & (df["precision"] == "BF16") & (df["d_num"] == 10)]
    smol_bf16_20 = df[(df["model"] == "SmolVLA") & (df["precision"] == "BF16") & (df["d_num"] == 20)]
    act_fp32 = df[(df["model"] == "ACT") & (df["precision"] == "FP32") & (df["chunk_horizon"] <= 50)]

    axes[1].plot(act_fp32["chunk_horizon"], act_fp32["effective_control_hz"], marker="^", lw=2.2, color="#c55a11", label="ACT Baseline FP32 (266 MB VRAM)")
    axes[1].plot(smol_bf16_5["chunk_horizon"], smol_bf16_5["effective_control_hz"], marker="o", lw=2.2, color="#2e75b6", label="SmolVLA BF16, 5 steps (70% Robust clean)")
    axes[1].plot(smol_bf16_10["chunk_horizon"], smol_bf16_10["effective_control_hz"], marker="s", lw=2.2, color="#1f4e79", label="SmolVLA BF16, 10 steps (60% Robust clean)")
    axes[1].plot(smol_bf16_20["chunk_horizon"], smol_bf16_20["effective_control_hz"], marker="D", lw=2.0, linestyle=":", color="#5b9bd5", label="SmolVLA BF16, 20 steps (55% Std clean)")
    axes[1].axhline(50.0, color="#222222", linestyle="--", lw=1.3, label="ALOHA Real-Time Target (50 Hz)")
    axes[1].set_yscale("log")
    axes[1].set_xticks([1, 10, 25, 50])
    axes[1].set_xlabel("Action Chunk Execution Horizon (steps per forward pass)")
    axes[1].set_ylabel("Effective Amortized Control Frequency (Hz, log scale)")
    axes[1].set_title("Control Frequency vs. Action Chunking Horizon (RTX 4090)", fontweight="bold")
    axes[1].legend(frameon=False, fontsize=8.0, loc="lower right")

    fig.tight_layout(w_pad=2.8)
    out = ASSETS / "fig3_latency_pareto_hz.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_vla_diagnostics() -> None:
    lang_std_json = RES / "eval_language_grounding.json"
    lang_rob_json = RES / "eval_language_grounding_robust.json"
    hor_json = RES / "eval_horizon_pareto.json"
    if not lang_std_json.exists() or not lang_rob_json.exists() or not hor_json.exists():
        print("Skipping Fig 4 (missing diagnostic JSONs)")
        return

    d_std = {r["condition"]: r for r in json.loads(lang_std_json.read_text(encoding="utf-8"))}
    d_rob = {r["condition"]: r for r in json.loads(lang_rob_json.read_text(encoding="utf-8"))}
    d_hor = json.loads(hor_json.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8), dpi=300)

    # Panel A: Before vs. After Zero-Shot Language Grounding
    p_order = ["canonical", "paraphrased", "empty", "adversarial"]
    lbl_map = {
        "canonical": "Canonical\nPrompt",
        "paraphrased": "Held-Out\nParaphrase\n(Unseen)",
        "empty": "Empty\nPrompt ('')",
        "adversarial": "Adversarial\n('Do Not\nTouch')",
    }
    x = np.arange(len(p_order))
    w = 0.35
    std_s = [d_std[c]["success_rate_pct"] for c in p_order]
    rob_s = [d_rob[c]["success_rate_pct"] for c in p_order]

    b1 = axes[0].bar(x - w / 2, std_s, w, color="#7fa8d4", label="SmolVLA-Standard (1 prompt)")
    b2 = axes[0].bar(x + w / 2, rob_s, w, color="#1f4e79", label="SmolVLA-Robust (12 disjoint paraphrases)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl_map[c] for c in p_order], fontsize=8.6)
    axes[0].set_ylabel("Task Success Rate (%)")
    axes[0].set_ylim(0, 76)
    axes[0].set_title("Zero-Shot Prompt Generalization & Safety Trade-Off", fontweight="bold", pad=10)
    axes[0].legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.95, loc="upper right", fontsize=8.3)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.4,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
            )

    # Panel B: Closed-Loop Replanning Horizon Trade-off
    smol_h = sorted([r for r in d_hor if r["model"].startswith("SmolVLA")], key=lambda r: r["chunk_horizon"])
    act_h = sorted([r for r in d_hor if r["model"] == "ACT"], key=lambda r: r["chunk_horizon"])

    axes[1].plot(
        [r["chunk_horizon"] for r in smol_h],
        [r["success_rate_pct"] for r in smol_h],
        marker="o",
        lw=2.4,
        markersize=7,
        color="#1f4e79",
        label="SmolVLA (450M VLA, 5 denoise steps)",
    )
    axes[1].plot(
        [r["chunk_horizon"] for r in act_h],
        [r["success_rate_pct"] for r in act_h],
        marker="^",
        lw=2.4,
        markersize=7,
        color="#c55a11",
        label="ACT Baseline (52M CVAE, no ensembling)",
    )
    for r in smol_h:
        axes[1].annotate(
            f"{r['success_rate_pct']:.0f}%",
            (r["chunk_horizon"], r["success_rate_pct"]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.3,
            fontweight="bold",
            color="#1f4e79",
        )
    for r in act_h:
        dy = -15 if r["chunk_horizon"] == 50 else 8
        axes[1].annotate(
            f"{r['success_rate_pct']:.0f}%",
            (r["chunk_horizon"], r["success_rate_pct"]),
            textcoords="offset points",
            xytext=(0, dy),
            ha="center",
            fontsize=8.3,
            fontweight="bold",
            color="#c55a11",
        )
    axes[1].set_xticks([10, 25, 50, 100])
    axes[1].set_ylim(-5, 76)
    axes[1].set_xlabel("Action Chunk Execution Horizon H (steps before replanning)")
    axes[1].set_ylabel("Clean Task Success Rate (%)")
    axes[1].set_title("Closed-Loop Replanning Horizon vs. Task Success", fontweight="bold", pad=10)
    axes[1].legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.95, loc="upper right", fontsize=8.3)

    fig.tight_layout(w_pad=3.0)
    out = ASSETS / "fig4_vla_diagnostics.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    plot_training_curves()
    plot_robustness()
    plot_latency()
    plot_vla_diagnostics()
