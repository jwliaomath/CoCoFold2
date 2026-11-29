"""Evaluate a Figure 4 endpoint with the pinned ModelAngelo 1.0.13 metrics."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import sys


UPSTREAM_COMMIT = "5e150c96de80b0075148c3c5220299d5f5c95e22"
SOURCE_SHA256 = {
    # Hashes of UTF-8 source text with line endings normalized to LF.
    "model_angelo/apps/evaluate.py": "9536d2a6003e459e1ac960f87b7610a5bc63ef5ff1f96b8339ead158b61ea2d6",
    "model_angelo/utils/cas_utils.py": "b0e767d11490154e14fa73d22dd747e4a15e6054e8d2b7c5811553b6a3030e36",
    "model_angelo/utils/protein.py": "fdb1cd828071c0e1b9ef1edf8f9c657a836c5c4fa217baea64cc1a2d09e0363e",
}
SEED = 42
DISTANCE_CUTOFF = 3.0


def load_evaluator(checkout):
    for relative, digest in SOURCE_SHA256.items():
        source = (checkout / relative).read_text(encoding="utf-8")
        if sha256(source.encode("utf-8")).hexdigest() != digest:
            raise ValueError(f"ModelAngelo source mismatch for commit {UPSTREAM_COMMIT}: {relative}")
    sys.path.insert(0, str(checkout))
    import model_angelo
    from model_angelo.apps import evaluate as native

    if model_angelo.__version__ != "1.0.13" or Path(native.__file__).resolve() != (
        checkout / "model_angelo/apps/evaluate.py"
    ).resolve():
        raise ValueError("Expected the supplied ModelAngelo 1.0.13 checkout")
    return native


def evaluate(native, prediction, reference):
    import numpy as np
    import torch

    predicted = native.get_protein_from_file_path(str(prediction))
    target = native.get_protein_from_file_path(str(reference))
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    scores = native.get_all_atom_fit_report(
        predicted, target, max_dist=DISTANCE_CUTOFF, two_rounds=True, match_type="both",
    )
    if len(scores) != 6 or not all(math.isfinite(float(value)) for value in scores):
        raise ValueError("ModelAngelo did not produce a complete finite fit report")
    backbone, ca, lddt, recall, precision, sequence_match = map(float, scores)
    return {
        "modelangelo_commit": UPSTREAM_COMMIT,
        "seed": SEED,
        "distance_cutoff_A": DISTANCE_CUTOFF,
        "prediction_sha256": sha256(prediction.read_bytes()).hexdigest(),
        "reference_sha256": sha256(reference.read_bytes()).hexdigest(),
        "backbone_rmsd_A": backbone,
        "ca_rmsd_A": ca,
        "recall": recall,
        "precision": precision,
        "lddt": lddt,
        "sequence_match": sequence_match,
        "completeness": recall * sequence_match,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modelangelo", type=Path, required=True, help="Path to the pinned source checkout")
    parser.add_argument("--prediction", type=Path, required=True, help="Placed prior or epoch-10 model CIF")
    parser.add_argument("--reference", type=Path, required=True, help="Experimental reference CIF")
    args = parser.parse_args()
    try:
        native = load_evaluator(args.modelangelo.expanduser().resolve())
        scores = evaluate(native, args.prediction.expanduser().resolve(strict=True),
                          args.reference.expanduser().resolve(strict=True))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(scores, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
