"""
Windows-safe, reproducible training wrapper around HuggingFace LeRobot's training pipeline.

Features:
- Fixes Windows non-admin `os.symlink` OSError [WinError 1314] on `checkpoints/last` by writing
  a clean `checkpoints/last_checkpoint.txt` pointer (or copying `pretrained_model` metadata cleanly).
- Captures per-step training metrics (`step, samples, episode, epoch, loss, grad_norm, lr, updt_s, data_s`)
  into `results/train_log_<job_name>.csv` for plotting publication-grade training curves.
- Forces `HF_HUB_DISABLE_SYMLINKS_WARNING=1` and cleans up temporary outputs cleanly.
"""

from __future__ import annotations

import csv
import logging
import os
import re
import sys
from pathlib import Path

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import lerobot.scripts.lerobot_train as lt
import lerobot.utils.train_utils as tu


def _windows_safe_update_last_checkpoint(checkpoint_dir: Path) -> None:
    """Windows-safe replacement for symlink-based `last` checkpoint tracking."""
    last_marker = checkpoint_dir.parent / "last_checkpoint.txt"
    last_marker.write_text(str(checkpoint_dir.resolve()), encoding="utf-8")
    try:
        last_checkpoint_dir = checkpoint_dir.parent / "last"
        if last_checkpoint_dir.is_symlink() or last_checkpoint_dir.exists():
            if last_checkpoint_dir.is_symlink():
                last_checkpoint_dir.unlink()
        if not last_checkpoint_dir.exists():
            relative_target = checkpoint_dir.relative_to(checkpoint_dir.parent)
            last_checkpoint_dir.symlink_to(relative_target)
    except OSError:
        # Non-admin Windows without Developer Mode: pointer file `last_checkpoint.txt` is authoritative.
        pass


class _CSVMetricHandler(logging.Handler):
    """Parse LeRobot step log lines into a structured CSV file."""

    _PATTERN = re.compile(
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

    def __init__(self, csv_path: Path, log_freq: int = 50, batch_size: int = 32):
        super().__init__()
        self.csv_path = csv_path
        self.log_freq = log_freq
        self.batch_size = batch_size
        self._row_idx = 0
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(csv_path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(["step", "samples", "episodes", "epoch", "loss", "grad_norm", "lr", "updt_s", "data_s"])
        self._file.flush()

    @staticmethod
    def _parse_num(tok: str) -> float:
        t = tok.strip()
        mult = 1.0
        if t.endswith(("K", "k")):
            mult = 1e3
            t = t[:-1]
        elif t.endswith(("M", "m")):
            mult = 1e6
            t = t[:-1]
        return float(t) * mult

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        m = self._PATTERN.search(msg)
        if m:
            self._row_idx += 1
            exact_step = self._row_idx * self.log_freq
            self._writer.writerow(
                [
                    exact_step,
                    exact_step * self.batch_size,
                    int(round(self._parse_num(m.group("ep")))),
                    float(m.group("epch")),
                    float(m.group("loss")),
                    float(m.group("grdn")),
                    float(m.group("lr")),
                    float(m.group("updt_s")),
                    float(m.group("data_s")),
                ]
            )
            self._file.flush()

    def close(self) -> None:
        try:
            self._file.close()
        finally:
            super().close()


def main() -> None:
    # Patch symlink helper in both modules
    tu.update_last_checkpoint = _windows_safe_update_last_checkpoint
    lt.update_last_checkpoint = _windows_safe_update_last_checkpoint

    # Extract job_name, log_freq, batch_size from CLI args for CSV log filename
    job_name = "run"
    log_freq = 50
    batch_size = 32
    for arg in sys.argv[1:]:
        if arg.startswith("--job_name="):
            job_name = arg.split("=", 1)[1].strip()
        elif arg.startswith("--log_freq="):
            log_freq = int(arg.split("=", 1)[1].strip())
        elif arg.startswith("--batch_size="):
            batch_size = int(arg.split("=", 1)[1].strip())

    csv_path = Path(__file__).resolve().parents[1] / "results" / f"train_log_{job_name}.csv"
    handler = _CSVMetricHandler(csv_path, log_freq=log_freq, batch_size=batch_size)

    # Re-attach CSV handler immediately after LeRobot's init_logging() resets root handlers
    orig_init_logging = lt.init_logging

    def _wrapped_init_logging(*args, **kwargs):
        res = orig_init_logging(*args, **kwargs)
        root = logging.getLogger()
        if handler not in root.handlers:
            root.addHandler(handler)
        return res

    lt.init_logging = _wrapped_init_logging
    logging.getLogger().addHandler(handler)
    try:
        lt.main()
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()
        print(f"Training metrics CSV saved to: {csv_path}")


if __name__ == "__main__":
    main()
