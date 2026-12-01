"""Diffusion-weight fine-tuning ablation with fixed stochasticity."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ablation._train import run_cli


if __name__ == '__main__':
    run_cli('finetune')
