"""Pair a recorded Big input with its component and cache definitions."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re


STANDARD_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
COMPONENT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def msa_query(path):
    sequence = []
    in_query = False
    with Path(path).open(encoding="utf-8-sig") as stream:
        for raw in stream:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith(">"):
                if in_query:
                    break
                in_query = True
            elif in_query:
                sequence.append("".join(letter for letter in line if letter.isupper()))
    return "".join(sequence)


def make_spec(case, full_input, reference_caches):
    """Expand Protenix's entity/copy order into global asym IDs."""
    full_input = Path(full_input).resolve(strict=True)
    rows = read_json(full_input)
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict) or not rows[0].get("sequences"):
        raise ValueError("Expected a single full-complex Protenix input")
    order = case["full_chain_order"]
    if (not isinstance(order, list) or not all(isinstance(name, str) and name for name in order)
            or not order or len(set(order)) != len(order)):
        raise ValueError("Full chain order must name every Protenix copy exactly once")
    sequences, msa_hashes, queries = [], {}, {}
    for entity in rows[0]["sequences"]:
        if set(entity) != {"proteinChain"}:
            raise ValueError("This reproduction adapter accepts standard protein chains")
        protein = entity["proteinChain"]
        sequence, count = protein["sequence"], protein.get("count", 1)
        if not isinstance(sequence, str) or not sequence or set(sequence) - STANDARD_AMINO_ACIDS:
            raise ValueError("Expected a nonempty sequence of standard amino acids")
        if type(count) is not int or not 1 <= count <= len(order) - len(sequences):
            raise ValueError("Protein copy count differs from the full chain order")
        msa_paths = [Path(protein[key]) for key in ("pairedMsaPath", "unpairedMsaPath") if protein.get(key)]
        if not msa_paths:
            raise ValueError("Every entity must name its existing local MSA files")
        for path in msa_paths:
            if not path.is_absolute() or not path.is_file() or not path.stat().st_size:
                raise ValueError(f"Expected a nonempty absolute MSA file path: {path}")
            if path not in queries:
                queries[path] = msa_query(path)
                msa_hashes[str(path)] = digest(path)
            if queries[path] != sequence:
                raise ValueError(f"MSA query differs from the protein sequence: {path}")
        sequences.extend([sequence] * count)

    if len(order) != len(sequences):
        raise ValueError("Full chain order must name every Protenix copy exactly once")
    total = sum(map(len, sequences))
    if total != case["expected_n_token"]:
        raise ValueError(f"Expected {case['expected_n_token']} total protein tokens, found {total}")
    chains = [{"asym_id": index, "original_chain": name, "sequence": seq}
              for index, (name, seq) in enumerate(zip(order, sequences, strict=True))]
    by_original = {chain["original_chain"]: chain for chain in chains}
    if "chain_sequence_sha256" in case:
        observed = {name: sha256(seq.encode("utf-8")).hexdigest()
                    for name, seq in zip(order, sequences, strict=True)}
        if observed != case["chain_sequence_sha256"]:
            raise ValueError("Input sequences differ from the recorded chain order")

    names, assigned_chains, components = set(), [], []
    for component in case["components"]:
        name = component["id"]
        if not COMPONENT_NAME.fullmatch(name) or name.casefold() in names:
            raise ValueError(f"Invalid or duplicate component ID: {name}")
        names.add(name.casefold())
        labels = component["chains"]
        if not labels or set(labels) - by_original.keys():
            raise ValueError(f"Unknown or empty component chains: {name}")
        selected = [by_original[label] for label in labels]
        ids = [chain["asym_id"] for chain in selected]
        if ids != sorted(set(ids)):
            raise ValueError(f"Component chains must follow full input copy order: {name}")
        tokens = sum(len(chain["sequence"]) for chain in selected)
        if tokens != component["expected_n_token"]:
            raise ValueError(f"Component token count differs: {name} ({tokens})")
        if name not in reference_caches:
            raise ValueError(f"Missing --reference-cache for {name}")
        cache = Path(reference_caches[name]).resolve(strict=True)
        if not cache.is_file() or not cache.stat().st_size:
            raise ValueError(f"Expected an existing nonempty cache file: {cache}")
        assigned_chains.extend(labels)
        components.append(dict(id=name, asym_ids=ids, chains=selected, expected_n_token=tokens,
                               reference_kind="independent", reference_cache=str(cache)))
    if sorted(assigned_chains) != sorted(order):
        raise ValueError("Components must be a complete disjoint partition of the full chain order")
    if reference_caches.keys() - {component["id"] for component in components}:
        raise ValueError("Unknown component supplied with --reference-cache")
    return dict(expected_n_token=total, chains=chains, components=components,
                input_sha256=digest(full_input), msa_sha256=msa_hashes)


def verify_input(spec, full_input):
    if not spec.get("msa_sha256") or digest(full_input) != spec.get("input_sha256"):
        raise ValueError("Full input differs from the prepared spec; rerun prepare_spec.py")
    for path, expected in spec["msa_sha256"].items():
        if digest(path) != expected:
            raise ValueError(f"MSA changed since spec preparation: {path}")


def component_names(spec):
    names = [component["id"] for component in spec["components"]]
    if (not names or any(not COMPONENT_NAME.fullmatch(name) for name in names)
            or len({name.casefold() for name in names}) != len(names)):
        raise ValueError("Invalid or duplicate component ID")
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--reference-cache", metavar="COMPONENT=PATH", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    caches = {}
    for entry in args.reference_cache:
        name, separator, path = entry.partition("=")
        if not separator or not name or not path or name in caches:
            parser.error("Expected each --reference-cache as COMPONENT=PATH once")
        caches[name] = path
    try:
        spec = make_spec(read_json(args.case), args.input, caches)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(spec, handle, indent=2)
            handle.write("\n")
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
