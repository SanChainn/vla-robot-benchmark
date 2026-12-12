"""
Download (if needed) and prepare a local ALOHA-ready SmolVLA base checkpoint at `data/smolvla_base_aloha`:
clears the pretrained 3-camera / 6-DoF feature schema so `lerobot` binds ALOHA's camera views and
14-DoF bimanual state/action spaces cleanly while preserving all 450M pretrained SmolVLA weights.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "smolvla_base"
DST = ROOT / "data" / "smolvla_base_aloha"

if not (SRC / "config.json").exists():
    SRC.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id="lerobot/smolvla_base", local_dir=str(SRC))

DST.mkdir(parents=True, exist_ok=True)
for item in SRC.iterdir():
    target = DST / item.name
    if item.is_file() and not target.exists():
        shutil.copy2(item, target)

cfg_path = DST / "config.json"
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
cfg["input_features"] = {}
cfg["output_features"] = {}
cfg["push_to_hub"] = False
cfg_path.write_text(json.dumps(cfg, indent=4), encoding="utf-8")

print(f"Prepared ALOHA-compatible SmolVLA base at: {DST}")
