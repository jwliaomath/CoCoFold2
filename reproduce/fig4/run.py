"""Launch a 6ZBH Figure 4 ablation with user-supplied inputs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CASES = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
PARTICLES_PER_BATCH = 32
SMOKE_STAR = f"smoke_{PARTICLES_PER_BATCH}.star"
MODE = {
    "resampled": ("train_random.py", ["--no-train-deterministic", "--lr_bias", "0.01"]),
    "fine-tuning": ("train_finetune.py", ["--train_deterministic", "--lr-diffusion", "0.00001"]),
}


def build_command(args, source):
    target = CASES[args.target]
    entrypoint, mode_flags = MODE[args.mode]
    output = args.output_dir
    star = output / SMOKE_STAR if args.smoke else args.star
    command = [
        sys.executable, "-u", str(source / "ablation" / entrypoint),
        "--star_data_dir", str(star),
        "--mrc_data_dir", str(args.particles),
        "--output_trained_model_dir", str(output / "model_"),
        "--cif_path", str(args.placed_model),
        "--diffusion_data_dir", str(args.cache),
        "--boxsize", str(target["boxsize"]),
        "--apix", str(target["apix"]),
        "--batch_size", str(PARTICLES_PER_BATCH),
        "--mini_batch_size", str(target["microbatch_size"]),
        "--epochs", "1" if args.smoke else "10",
        "--seed", "42",
        "--rng-mode", "legacy",
        "--map_resolution", str(target["frc_resolution"]),
        "--resolution", "3",
        "--particle_sign", "-1",
        "--projection-frame", "fixed",
        "--projection-origin", *map(str, target["projection_origin_A"]),
        "--gmm-sdev-init-mode", "legacy",
        "--gmm-kernel", "legacy",
        "--gmm-amplitude", "auto",
        "--gmm-checkpoint-peak2d",
        "--lr_atom_weights", "0.01",
        "--lr_sdevs", "0.005",
        "--output-format", "cif",
        "--record-dir", str(output / "record"),
        *mode_flags,
    ]
    if args.historical_source is None:
        command.extend(["--decode-mode", "legacy"])
    if target["transR"]:
        command.append("--transR")
    if args.check_inputs:
        command.extend(["--check-inputs", "--device", "cpu"])
    return command


def verify_historical_source(source):
    manifest = json.loads((HERE / "historical_source_sha256.json").read_text(encoding="utf-8"))
    mismatches = []
    for relative, expected in manifest.items():
        path = source / relative
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != expected:
            mismatches.append(relative)
    if mismatches:
        raise ValueError(f"Archived ablation source checksum mismatch: {', '.join(mismatches)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=str.upper, choices=CASES)
    parser.add_argument("mode", choices=MODE)
    parser.add_argument("--star", type=Path, required=True, help="STAR from the paper's particle subset")
    parser.add_argument("--particles", type=Path, required=True, help="Root of stacks named by the STAR")
    parser.add_argument("--placed-model", type=Path, required=True, help="Placed initial CIF in the experiment frame")
    parser.add_argument("--cache", type=Path, required=True, help="Initial diffusion cache")
    parser.add_argument("--output-dir", type=Path, required=True, help="New folder for checkpoints and records")
    parser.add_argument("--historical-source", type=Path,
                        help="Use the byte-verified archived src tree instead of the public checkout")
    parser.add_argument("--smoke", action="store_true",
                        help="Run the original ablation on one 32-particle batch for one epoch")
    staging = parser.add_mutually_exclusive_group()
    staging.add_argument("--dry-run", action="store_true", help="Print the command as JSON without running it")
    staging.add_argument("--check-inputs", action="store_true", help="Run the trainer's CPU preflight and stop")
    args = parser.parse_args()
    for name in ("star", "particles", "placed_model", "cache", "output_dir", "historical_source"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.expanduser().resolve())
    source = args.historical_source or REPO / "src"
    command = build_command(args, source)
    if args.dry_run:
        print(json.dumps(command, indent=2))
        return 0
    try:
        if args.historical_source is not None:
            verify_historical_source(source)
        for path in (args.star, args.placed_model, args.cache, Path(command[2])):
            if not path.is_file():
                raise FileNotFoundError(path)
        if not args.particles.is_dir():
            raise NotADirectoryError(args.particles)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        if args.smoke:
            sys.path.insert(0, str(HERE.parent))
            from smoke_particles import write_smoke_star

            write_smoke_star(args.star, args.output_dir / SMOKE_STAR, count=PARTICLES_PER_BATCH)
        return subprocess.call(command, cwd=source.parent)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
