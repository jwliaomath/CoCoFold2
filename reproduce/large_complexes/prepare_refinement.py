#!/usr/bin/env python3
"""Prepare the recorded 7U8P component-parallel refinement commands."""

from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shlex
import shutil
import sys


HERE = Path(__file__).resolve().parent
COCO_ROOT = HERE.parents[1]
CASES = ("7u8p",)
MODES = ("independent", "contextual")


def read_case(target):
    with (HERE / f"{target}.json").open(encoding="utf-8") as source:
        case = json.load(source)
    if case["schema_version"] != 1 or case["target"].lower() != target:
        raise ValueError(f"Invalid case definition for {target}")
    chains = [chain for component in case["components"] for chain in component["chains"]]
    counts = sum(component["expected_n_token"] for component in case["components"])
    if len(chains) != len(set(chains)) or set(chains) != set(case["full_chain_order"]):
        raise ValueError(f"{target}: the partition must cover each original chain once")
    if counts != case["expected_n_token"]:
        raise ValueError(f"{target}: component token counts do not sum to the full assembly")
    return case


def _add_file(inputs, path, expected, snapshot=None):
    inputs.append({"source": path, "expected_sha256": expected, "snapshot": snapshot})
    return str(snapshot or path)


def prepare_plan(options, case):
    """Resolve checked-in component IDs into a trainer manifest and command vectors."""
    settings = case["training"]
    inputs = []
    snapshot = options.output / "inputs"
    source_star = _add_file(inputs, options.star, settings["star_sha256"],
                            snapshot / case["training_star"])
    particle_count = settings["batch_size"] if options.smoke else settings["particles"]
    epochs = 1 if options.smoke else settings["epochs"]
    star_path = str(snapshot / "smoke_32.star") if options.smoke else source_star
    components = []
    for rank, block in enumerate(case["components"]):
        entry = block[options.mode]
        chain_map = entry["chain_id_map"]
        if list(chain_map.values()) != block["chains"]:
            raise ValueError(f"{block['id']}: incorrect case-sensitive chain traversal order")
        cache_name = entry["cache_filename"]
        placed_name = entry["placed_filename"]
        component = {
            "id": block["id"],
            "rank": rank,
            "diffusion_data_dir": _add_file(inputs, options.cache_dir / cache_name, entry["cache_sha256"]),
            "cif_path": _add_file(inputs, options.placed_dir / placed_name, entry["placed_sha256"],
                                  snapshot / placed_name),
            "chain_id_map": chain_map,
        }
        components.append(component)

    trainer = COCO_ROOT / "src" / "chain_parallel" / "train_chain_parallel_2d.py"
    result = options.output / "refinement"
    common = [
        str(trainer),
        "--component_manifest", str(options.output / "component_manifest.yaml"),
        "--star_data_dir", star_path,
        "--mrc_data_dir", str(options.mrc_root),
        "--backend", "nccl",
        "--boxsize", str(settings["boxsize"]),
        "--apix", str(settings["apix"]),
        "--resolution", "3.0",
        "--map_resolution", str(settings["map_resolution"]),
        "--batch_size", str(settings["batch_size"]),
        "--mini_batch_size", str(settings["mini_batch_size"]),
        "--epochs", str(epochs),
        "--particle_sign", "-1",
        "--seed", str(settings["seed"]),
        "--rng-mode", "legacy",
        "--train_deterministic",
        "--learn-gmm",
        "--gmm-kernel", "legacy",
        "--gmm-sdev-init-mode", "legacy",
        "--gmm-amplitude", "auto",
        "--lr_bias", "0.01",
        "--lr_atom_weights", "0.01",
        "--lr_sdevs", "0.005",
        "--projection-frame", "fixed",
        "--projection-origin", *map(str, settings["projection_origin"]),
        "--output-format", "cif",
        "--distributed-timeout", "600",
        "--decode-mode", "legacy",
    ]
    preflight = [options.python, *common, "--check-inputs",
                 "--output_trained_model_dir", str(options.output / "preflight" / "model_")]
    launch = [
        options.python, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
        "--nproc_per_node", str(len(components)), "--", *common,
        "--output_trained_model_dir", str(result / "model_"),
        "--record-dir", str(result / "records"),
    ]
    return {
        "case": case["target"],
        "particle_subset": case["dataset"],
        "mode": options.mode,
        "profile": "smoke" if options.smoke else "paper",
        "particle_count": particle_count,
        "epochs": epochs,
        "optimizer_updates": 1 if options.smoke else settings["updates"],
        "source_star": source_star,
        "training_star": star_path,
        "gpu_count": len(components),
        "resource_root": str(options.resource_root),
        "preflight": preflight,
        "launch": launch,
        "endpoint": str(result / f"model_merged_{epochs}.cif"),
        "archived_run": None if options.smoke else case["archived_runs"][options.mode],
        "manifest": {"schema_version": 1, "components": components},
        "inputs": inputs,
    }


def materialize(options, plan):
    for path in (options.mrc_root, options.resource_root):
        if not path.is_dir():
            raise FileNotFoundError(f"Expected an input directory: {path}")

    hashes = {}
    for entry in plan["inputs"]:
        source = entry["source"]
        if not source.is_file() or not source.stat().st_size:
            raise FileNotFoundError(f"Expected a nonempty input file: {source}")
        if options.verify_archive_inputs:
            if source not in hashes:
                with source.open("rb") as stream:
                    hashes[source] = file_digest(stream, "sha256").hexdigest()
            if hashes[source] != entry["expected_sha256"]:
                raise ValueError(f"Input differs from the archived paper experiment: {source}")
    options.output.mkdir(parents=True, exist_ok=False)
    (options.output / "inputs").mkdir()
    for entry in plan["inputs"]:
        if entry["snapshot"]:
            shutil.copy2(entry["source"], entry["snapshot"])
    if options.smoke:
        sys.path.insert(0, str(HERE.parent))
        from smoke_particles import write_smoke_star

        write_smoke_star(Path(plan["source_star"]), Path(plan["training_star"]),
                         count=plan["particle_count"])

    # JSON syntax is valid YAML and the trainer uses yaml.safe_load.
    (options.output / "component_manifest.yaml").write_text(
        json.dumps(plan["manifest"], indent=2) + "\n", encoding="utf-8", newline="\n",
    )
    (options.output / "recipe.json").write_text(
        json.dumps({**plan, "verified_archive_inputs": options.verify_archive_inputs},
                   indent=2, default=str) + "\n", encoding="utf-8", newline="\n",
    )
    train_dir = options.output / "refinement"
    log = options.output / "preflight.log"
    script = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"export PROTENIX_ROOT_DIR={shlex.quote(str(options.resource_root))}",
        f"export COCOFOLD2_ROOT={shlex.quote(str(COCO_ROOT / 'src'))}",
        'export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"',
        shlex.join(plan["preflight"]) + f" 2>&1 | tee {shlex.quote(str(log))}",
        shlex.join(["mkdir", str(train_dir)]),
        shlex.join(plan["launch"]) + f" 2>&1 | tee {shlex.quote(str(train_dir / 'train.log'))}",
        shlex.join(["test", "-s", plan["endpoint"]]),
    ]
    (options.output / "run.sh").write_text(
        "\n".join(script) + "\n", encoding="utf-8", newline="\n",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True, dest="target")
    parser.add_argument("--mode", choices=MODES, required=True)
    for option in ("star", "mrc-root", "cache-dir", "placed-dir", "resource-root", "output"):
        parser.add_argument("--" + option, type=lambda value: Path(value).expanduser().resolve(),
                            required=True)
    parser.add_argument("--python", default="python", help="Executable in the CoCoFold2 environment")
    parser.add_argument("--smoke", action="store_true",
                        help="Use the first 32 STAR particles for one epoch and one optimizer update")
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--dry-run", action="store_true", help="Print plan without checking files or writing")
    flags.add_argument("--verify-archive-inputs", action="store_true",
                       help="Require byte-identical archived STAR, caches and CIFs before any smoke subsetting")
    options = parser.parse_args()
    try:
        plan = prepare_plan(options, read_case(options.target))
        if options.dry_run:
            print(json.dumps(plan, indent=2, default=str))
        else:
            materialize(options, plan)
            print(f"Prepared {options.output / 'run.sh'} for {plan['gpu_count']} GPUs on one node.")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
