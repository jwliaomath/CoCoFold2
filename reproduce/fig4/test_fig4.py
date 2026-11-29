"""Model-free checks of the full and smoke Figure 4 commands."""

import json
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("smoke", [False, True], ids=["full", "smoke"])
@pytest.mark.parametrize("mode", ["resampled", "fine-tuning"])
def test_dry_run_preserves_fig4_settings(tmp_path, mode, smoke):
    runner = Path(__file__).with_name("run.py")
    output = tmp_path / "new run"
    flags = ["--smoke"] if smoke else []
    dry_run = subprocess.run(
        [sys.executable, str(runner), "6ZBH", mode, "--star", "subset.star",
         "--particles", "stacks", "--placed-model", "placed.cif", "--cache", "cache.pth",
         "--output-dir", str(output), "--dry-run", *flags],
        cwd=tmp_path, capture_output=True, text=True, check=True,
    )
    command = json.loads(dry_run.stdout)
    assert not output.exists()
    for key, value in {
        "--boxsize": "288", "--apix": "1.073", "--mini_batch_size": "8",
        "--batch_size": "32", "--epochs": "1" if smoke else "10", "--seed": "42", "--rng-mode": "legacy",
        "--projection-frame": "fixed", "--decode-mode": "legacy", "--gmm-kernel": "legacy",
    }.items():
        assert command[command.index(key) + 1] == value
    expected_star = output / "smoke_32.star" if smoke else tmp_path / "subset.star"
    assert Path(command[command.index("--star_data_dir") + 1]) == expected_star
    origin_pos = command.index("--projection-origin") + 1
    assert command[origin_pos:origin_pos + 3] == ["154.512"] * 3
    assert "--transR" in command
    if mode == "fine-tuning":
        assert Path(command[2]).name == "train_finetune.py"
        assert "--train_deterministic" in command
        assert command[command.index("--lr-diffusion") + 1] == "0.00001"
    else:
        assert Path(command[2]).name == "train_random.py"
        assert "--no-train-deterministic" in command
        assert command[command.index("--lr_bias") + 1] == "0.01"
