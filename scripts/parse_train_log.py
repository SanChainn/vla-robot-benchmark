"""
Parse LeRobot training console logs into clean, exact-step CSV metric tables.

LeRobot formats step numbers >= 1000 as rounded strings (e.g., `step:4K` for steps 3800-4000).
This utility extracts exact optimization steps from either the progress bar (`3850/4000`) or
exact sequential `log_freq` increments so training curves have accurate x-axes.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

LOG_PATTERN = re.compile(
    r"(?:(?P<exact_step>\d+)/\d+\s+\[[^\]]+\].*?)?"
    r"step:(?P<step>[0-9.KkMm]+)\s+"
    r"smpl:(?P<smpl>[0-9.KkMm]+)\s+"
    r"ep:(?P<ep>[0-9.KkMm]+)\s+"
    r"epch:(?P<epch>[0-9.]+)\s+"
    r"loss:(?P<loss>[0-9.eE+-]+)\s+"
    r"grdn:(?P<grdn>[0-9.eE+-]+)\s+"
    r"lr:(?P<lr>[0-9.eE+-]+)\s+"
    r"updt_s:(?P<updt_s>[0-9.]+)\s+"
    r"data_s:(?P<data_s>[0-9.]+)"
)


def parse_short_num(tok: str) -> float:
    t = tok.strip()
    mult = 1.0
    if t.endswith(("K", "k")):
        mult = 1e3
        t = t[:-1]
    elif t.endswith(("M", "m")):
        mult = 1e6
        t = t[:-1]
    return float(t) * mult


def parse_log_file(log_path: Path, out_csv: Path, log_freq: int = 50, batch_size: int = 32) -> int:
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    rows = []
    idx = 0
    for line in text.splitlines():
        m = LOG_PATTERN.search(line)
        if not m:
            continue
        idx += 1
        if m.group("exact_step") is not None:
            exact_step = int(m.group("exact_step"))
        else:
            exact_step = idx * log_freq
        rows.append(
            {
                "step": exact_step,
                "samples": exact_step * batch_size,
                "episodes": int(round(parse_short_num(m.group("ep")))),
                "epoch": float(m.group("epch")),
                "loss": float(m.group("loss")),
                "grad_norm": float(m.group("grdn")),
                "lr": float(m.group("lr")),
                "updt_s": float(m.group("updt_s")),
                "data_s": float(m.group("data_s")),
            }
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["step", "samples", "episodes", "epoch", "loss", "grad_norm", "lr", "updt_s", "data_s"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log_file", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--log_freq", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()
    n = parse_log_file(Path(args.log_file), Path(args.out_csv), args.log_freq, args.batch_size)
    print(f"Parsed {n} training log rows -> {args.out_csv}")


if __name__ == "__main__":
    main()
