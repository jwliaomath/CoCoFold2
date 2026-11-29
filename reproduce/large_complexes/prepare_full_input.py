#!/usr/bin/env python3
"""Recreate a case's full Protenix JSON from existing MSA-annotated block inputs."""

from collections import Counter
from hashlib import sha256
from itertools import groupby
from pathlib import Path
import argparse
import json

from prepare_refinement import CASES, read_case


MSA_FIELDS = {"pairedMsaPath": "pairing.a3m", "unpairedMsaPath": "non_pairing.a3m"}


def resolve_path(base, value):
    return (base / Path(value).expanduser()).resolve()


def read_block(path):
    source = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(source, list) or len(source) != 1:
        raise ValueError(f"Expected exactly one Protenix complex in {path}")
    if not source[0]["sequences"]:
        raise ValueError(f"No protein entries in {path}")
    for item in source[0]["sequences"]:
        if set(item) != {"proteinChain"}:
            raise ValueError(f"Only protein chains are supported in {path}")
        protein = item["proteinChain"]
        if set(protein) - {"sequence", "count", "msa", *MSA_FIELDS}:
            raise ValueError(f"Unexpected protein fields in {path}")
        sequence = protein["sequence"]
        count = protein.get("count", 1)
        if not isinstance(sequence, str) or not sequence or type(count) is not int or count < 1:
            raise ValueError(f"Invalid sequence or copy count in {path}")

        old_msa = protein.get("msa") or {}
        folder = old_msa.get("precomputed_msa_dir")
        paths = {}
        for key, filename in MSA_FIELDS.items():
            if protein.get(key):
                msa = resolve_path(path.parent, protein[key])
                if not msa.is_file() or not msa.stat().st_size:
                    raise FileNotFoundError(f"Missing or empty {key} in {path}: {msa}")
                paths[key] = str(msa)
            elif folder:
                msa = resolve_path(path.parent, folder) / filename
                if msa.is_file() and msa.stat().st_size:
                    paths[key] = str(msa)
        if not paths:
            raise ValueError(f"No nonempty precomputed A3M was found for a protein entry in {path}")
        yield sha256(sequence.encode("utf-8")).hexdigest(), count, {"sequence": sequence, **paths}


def build_full(case, block_paths):
    target = case["target"]
    chain_hashes = case["chain_sequence_sha256"]
    blocks = case["components"]
    if set(block_paths) != {block["id"] for block in blocks}:
        expected = ", ".join(block["id"] for block in blocks)
        raise ValueError(f"{target}: supply exactly one MSA JSON for each of {expected}")

    # Historical inputs reuse the first available block's MSA for each entity.
    proteins = {}
    for block in blocks:
        block_id = block["id"]
        counts = Counter()
        for sequence_hash, count, protein in read_block(block_paths[block_id]):
            counts[sequence_hash] += count
            proteins.setdefault(sequence_hash, protein)
        if counts != Counter(chain_hashes[chain] for chain in block["chains"]):
            raise ValueError(f"{block_id}: sequences or multiplicities differ from the archived block")

    entities = []
    ordered_hashes = (chain_hashes[chain] for chain in case["full_chain_order"])
    for sequence_hash, copies in groupby(ordered_hashes):
        entities.append({"proteinChain": {**proteins[sequence_hash],
                                          "count": sum(1 for _ in copies)}})
    if len(entities) != len(proteins):
        raise ValueError("Case order does not group all copies of the same entity")
    return [{"name": f"{target.lower()}_full", "sequences": entities}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--block-input", action="append", metavar="ID=JSON", required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    try:
        block_paths = {}
        for arg in options.block_input:
            block_id, separator, path = arg.partition("=")
            if not separator or not block_id or not path or block_id in block_paths:
                raise ValueError(f"Expected a unique block ID and a JSON path: {arg}")
            block_paths[block_id] = Path(path).expanduser().resolve()
        job = build_full(read_case(options.case), block_paths)
        options.output.parent.mkdir(parents=True, exist_ok=True)
        with options.output.open("x", encoding="utf-8", newline="\n") as out:
            json.dump(job, out, ensure_ascii=False, indent=2)
            out.write("\n")
        print(f"Prepared {options.output}")
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
