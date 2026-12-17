"""Prepare Protenix 1.0.2 protein MSAs for CoCoFold2 and CoCoFlex (Python 3.11).

ColabFold receives the sequences with generated query IDs. Use
--existing-msa-json to reuse local alignments entirely offline.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import string
import sys
import tarfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

API = "https://api.colabfold.com"
ENV_FILE = "bfd.mgnify30.metaeuk30.smag30.a3m"
MAX_BYTES = 256 * 1024 * 1024
POLL_SECONDS = 10
WAIT_SECONDS = 1800
AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWYX")


def validate_name(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name in (".", ".."):
        raise ValueError("name must be a safe filename using letters, numbers, _, . or -")
    return name


def read_fasta(fasta):
    """One record is one chain; optional header token count=N repeats that chain."""
    records = []
    for original in Path(fasta).read_text(encoding="utf-8-sig").splitlines():
        line = original.strip()
        if not line:
            continue
        if line.startswith(">"):
            header = line[1:].strip()
            if not header:
                raise ValueError("FASTA header is empty")
            counts = re.findall(r"(?:^|\s)count=([^\s]*)", header)
            if len(counts) > 1 or (counts and not re.fullmatch(r"[1-9][0-9]*", counts[0])):
                raise ValueError("FASTA count must be one positive integer: " + header)
            records.append(dict(header=header, sequence="", count=int(counts[0]) if counts else 1))
        else:
            if not records:
                raise ValueError("FASTA sequence precedes its header")
            records[-1]["sequence"] += "".join(line.split()).upper()
    if not records:
        raise ValueError("FASTA has no records")
    for record in records:
        invalid = sorted(set(record["sequence"]) - AMINO_ACIDS)
        if not record["sequence"] or invalid:
            raise ValueError(f"Empty/invalid protein FASTA record {record['header']}: {invalid}")
    return records


def expanded_sequences(records):
    return [record["sequence"] for record in records for _ in range(record["count"])]


def sequence_info(records):
    return dict(n_chains=sum(record["count"] for record in records),
                n_residues=sum(len(record["sequence"]) * record["count"] for record in records),
                chain_lengths=[len(sequence) for sequence in expanded_sequences(records)],
                records=[dict(header=r["header"], length=len(r["sequence"]), count=r["count"],
                    sequence_sha256=hashlib.sha256(r["sequence"].encode()).hexdigest()) for r in records])


def request_from_fasta(fasta, name):
    records = read_fasta(fasta)
    request = [dict(name=validate_name(name), sequences=[dict(proteinChain=dict(
        sequence=r["sequence"], count=r["count"])) for r in records])]
    return request, records


def write_json(path, value):
    with Path(path).open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def canonicalize_paths(data, base):
    base = Path(base)
    for item in data[0]["sequences"]:
        chain = item["proteinChain"]
        for key in ("pairedMsaPath", "unpairedMsaPath"):
            if chain.get(key):
                path = Path(chain[key])
                chain[key] = str((path if path.is_absolute() else base / path).resolve())
        msa = chain.get("msa") or {}
        if msa.get("precomputed_msa_dir"):
            path = Path(msa["precomputed_msa_dir"])
            msa["precomputed_msa_dir"] = str((path if path.is_absolute() else base / path).resolve())
    return data


def read_query(path):
    query, started = [], False
    with Path(path).open(encoding="utf-8-sig") as handle:
        for original in handle:
            line = original.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith(">"):
                if started:
                    break
                started = True
            elif started:
                query.append(line)
            else:
                raise ValueError(f"A3M query precedes its header: {path}")
    return "".join(char for char in "".join(query) if char.isupper())


def validate_input(path, fasta, name=None, require_msa=False, allow_name_change=False):
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    expected = expanded_sequences(read_fasta(fasta))
    if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
        raise ValueError("Expected exactly one protein prediction target")
    if name and not allow_name_change and data[0].get("name") != name:
        raise ValueError("Prepared target name differs from --name")
    entries = data[0].get("sequences", [])
    if not isinstance(entries, list) or not entries:
        raise ValueError("Expected proteinChain entries")
    actual, info = [], []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or set(entry) != {"proteinChain"}:
            raise ValueError("Only proteinChain entries are supported")
        chain = entry["proteinChain"]
        if not isinstance(chain, dict) or not isinstance(chain.get("msa") or {}, dict):
            raise ValueError(f"Invalid proteinChain or legacy MSA object at index {index}")
        count = chain.get("count", 1)
        if type(count) is not int or count < 1 or not isinstance(chain.get("sequence"), str):
            raise ValueError("Each proteinChain needs a sequence and positive integer count")
        if any(chain.get(key) is not None for key in ("pairedMsa", "unpairedMsa")):
            raise ValueError("Inline MSA data would override the checked file paths")
        actual.extend([chain["sequence"]] * count)
        paths = [chain[key] for key in ("pairedMsaPath", "unpairedMsaPath") if chain.get(key)]
        paired = bool(chain.get("pairedMsaPath"))
        legacy = (chain.get("msa") or {}).get("precomputed_msa_dir")
        if legacy and not paths:
            directory = Path(legacy)
            directory = directory if directory.is_absolute() else path.parent / directory
            paired = (directory / "pairing.a3m").is_file()
            paths += [str(directory / filename) for filename in ("pairing.a3m", "non_pairing.a3m")
                      if (directory / filename).is_file()]
        if require_msa and not paths:
            raise ValueError(f"No MSA files for proteinChain {index}; prepare the alignments first")
        files = []
        for value in paths:
            msa = Path(value)
            msa = (msa if msa.is_absolute() else path.parent / msa).resolve()
            if not msa.is_file() or msa.stat().st_size == 0:
                raise FileNotFoundError(f"Missing/empty MSA: {msa}")
            if read_query(msa) != chain["sequence"]:
                raise ValueError(f"MSA query does not match proteinChain {index}: {msa}")
            files.append(str(msa))
        info.append(dict(record=index, length=len(chain["sequence"]), count=count,
                         sequence_sha256=hashlib.sha256(chain["sequence"].encode()).hexdigest(),
                         msa_files=sorted(set(files)),
                         has_pairing=paired))
    if actual != expected:
        raise ValueError("Prepared sequence/count/chain order differs from the complete FASTA")
    return data, info


def _request(path, form=None, *, archive=False):
    payload = urlencode(form).encode("ascii") if form else None
    request = Request(API + path, data=payload, headers={"User-Agent": "CoCo-MSA/1.0 (CoCoFold2, CoCoFlex)"})
    limit = MAX_BYTES if archive else 65536
    try:
        with urlopen(request, timeout=90) as response:
            body = response.read(limit + 1)
    except HTTPError as exc:
        raise RuntimeError(f"ColabFold returned HTTP {exc.code}. Check the service or retry later.") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"Could not reach ColabFold: {exc}") from exc
    if len(body) > limit:
        raise ValueError("ColabFold response exceeded the size limit")
    if archive:
        return body
    state = json.loads(body)
    if not isinstance(state, dict) or "status" not in state:
        raise ValueError("Invalid ColabFold ticket response")
    return state


def fetch_archive(kind, mode, query):
    """Submit one request at a time and avoid resubmitting a failed ticket."""
    state = _request("/ticket/" + kind, {"q": query, "mode": mode, "email": ""})
    ticket = state.get("id") or ""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", ticket):
        raise RuntimeError(f"ColabFold did not issue a ticket ({state['status']}). Try again later.")
    deadline = time.monotonic() + WAIT_SECONDS
    while state["status"] in ("PENDING", "RUNNING", "UNKNOWN"):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"ColabFold {kind} ticket timed out after {WAIT_SECONDS} seconds")
        time.sleep(POLL_SECONDS)
        state = _request("/ticket/" + ticket)
    if state["status"] != "COMPLETE":
        raise RuntimeError(f"ColabFold {kind} failed ({state['status']}). Check the service or retry later.")
    return _request("/result/download/" + ticket, archive=True)


def _read_archive(blob, wanted):
    """Read only named regular files, never extract archive paths or scripts."""
    files = {}
    remaining = MAX_BYTES
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r|gz") as archive:
        for member in archive:
            remaining -= member.size
            if remaining < 0:
                raise ValueError("ColabFold archive exceeded the unpacked size limit")
            key = member.name.removeprefix("./")
            if key not in wanted:
                continue
            if not member.isfile() or key in files:
                raise ValueError(f"Invalid or duplicate member: {key}")
            with archive.extractfile(member) as src:
                files[key] = src.read().decode("utf-8")
    missing = set(wanted) - files.keys()
    if missing:
        raise ValueError(f"Missing ColabFold alignment files: {sorted(missing)}")
    return files


def _blocks(text, expected):
    """Match NUL-separated ColabFold blocks by query ID, preserving all hit positions."""
    blocks = {}
    for block in text.split("\0"):
        if not block.strip():
            continue
        rows = []
        for raw in block.splitlines():
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                rows.append([line[1:], ""])
            elif not rows:
                raise ValueError("Missing ColabFold query header")
            else:
                rows[-1][1] += line
        key, query = rows[0]
        if key not in expected or key in blocks or query != expected[key]:
            raise ValueError(f"Unexpected, duplicated or mismatched ColabFold query: {key}")
        for header, row in rows[1:]:
            if (not header or header.startswith("query_") or not re.fullmatch(r"[A-Za-z-]+", row)
                    or len(row.translate(_STRIP_INSERTIONS)) != len(query)):
                raise ValueError(f"Malformed A3M hit in {key}")
        blocks[key] = rows[1:]
    if set(blocks) != set(expected):
        raise ValueError("Incomplete ColabFold query blocks")
    return blocks


_STRIP_INSERTIONS = str.maketrans("", "", string.ascii_lowercase)


def _pair_header(header, index, seq):
    # Protenix 1.0.2 groups UniRef100_<accession>_<id>/ hits by <id>.
    # These IDs preserve the service's alignment rows. They are not taxonomy IDs.
    if not seq.translate(_STRIP_INSERTIONS).strip("-"):
        return f"gap_{index} {header}"
    accession = re.match(r"UniRef100_([^\s_/]+)", header)
    if not accession:
        raise ValueError("Unrecognized ColabFold pairing header, check the server format")
    return f"UniRef100_{accession[1]}_{index}/ {header}"


def _write_alignment(path, query, hits, *, paired=False):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        out.write(f">query\n{query}\n")
        for i, (header, row) in enumerate(hits, start=1):
            if paired:
                header = _pair_header(header, i, row)
            out.write(f">{header}\n{row}\n")


def _search(request, output):
    sequences = sorted({item["proteinChain"]["sequence"] for item in request[0]["sequences"]})
    queries = {f"query_{i}": seq for i, seq in enumerate(sequences)}
    paths, details = {}, {}
    for i, (key, seq) in enumerate(queries.items()):
        print(f"[colabfold] MSA {i + 1}/{len(queries)} ({len(seq)} residues)", flush=True)
        files = _read_archive(fetch_archive("msa", "env", f">{key}\n{seq}\n"),
                              [ENV_FILE, "uniref.a3m"])
        hits = []
        for source in (ENV_FILE, "uniref.a3m"):
            hits.extend(_blocks(files[source], {key: seq})[key])
        folder = output / str(i)
        folder.mkdir()
        _write_alignment(folder / "non_pairing.a3m", seq, hits)
        paths[seq] = dict(unpairedMsaPath=f"{i}/non_pairing.a3m", pairedMsaPath=f"{i}/pairing.a3m")
        details[key] = dict(directory=str(i), unpaired_hits=len(hits), length=len(seq),
                            sequence_sha256=hashlib.sha256(seq.encode()).hexdigest())
        del files, hits

    pairs = {key: [] for key in queries}
    paired_hits = 0
    if len(queries) > 1:
        print("[colabfold] Pairing distinct sequences", flush=True)
        query = "".join(f">{key}\n{seq}\n" for key, seq in queries.items())
        files = _read_archive(fetch_archive("pair", "pairgreedy", query), ["pair.a3m"])
        pairs = _blocks(files["pair.a3m"], queries)
        if len({len(rows) for rows in pairs.values()}) != 1:
            raise ValueError("Different row counts in ColabFold paired blocks")
        paired_hits = sum(sum(bool(row.translate(_STRIP_INSERTIONS).strip("-")) for _, row in group) >= 2
                          for group in zip(*pairs.values()))
        if not paired_hits:
            raise ValueError("No usable inter-chain matches. Inspect the search or supply an existing MSA.")
    for key, seq in queries.items():
        _write_alignment(output / paths[seq]["pairedMsaPath"], seq, pairs[key], paired=True)
        details[key]["paired_rows_excluding_query"] = len(pairs[key])
    for item in request[0]["sequences"]:
        chain = item["proteinChain"]
        chain.update(paths[chain["sequence"]])
    return dict(service=API, queries=details, paired_hits=paired_hits,
                pairing="pairgreedy" if len(queries) > 1 else "not_applicable")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", required=True, type=Path, help="Ordered protein FASTA, optional count=N in headers")
    parser.add_argument("--name", required=True, help="Target name for prediction")
    parser.add_argument("--output", required=True, type=Path, help="New directory for this request")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--backend", choices=["colabfold"], help="Online search service (default: colabfold)")
    group.add_argument("--existing-msa-json", "--existing-json", dest="existing_json", type=Path,
                       help="Reuse a local Protenix target and A3M files offline")
    parser.add_argument("--plan-only", action="store_true", help="Validate and show the plan without network or writes")
    # Older shell wrappers pass these runtime settings through to Python.
    for flag in ("--protenix-root", "--conda-base", "--gnu-module", "--proxy-script"):
        parser.add_argument(flag, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    fasta = args.fasta.expanduser().resolve()
    output = args.output.expanduser().resolve()
    request, records = request_from_fasta(fasta, args.name)
    mode = "existing" if args.existing_json else "colabfold"
    metadata = dict(name=args.name, mode=mode, output=str(output), fasta=str(fasta),
                    fasta_sha256=hashlib.sha256(fasta.read_bytes()).hexdigest(),
                    coordinates_used=False, **sequence_info(records))
    warnings = []
    if args.existing_json:
        source = args.existing_json.expanduser().resolve()
        request, info = validate_input(source, fasta, require_msa=True)
        canonicalize_paths(request, source.parent)
        metadata.update(source_json=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                        source_target_name=request[0].get("name"), output_target_name=args.name)
        request[0]["name"] = args.name
        for entry in request[0]["sequences"]:
            entry["proteinChain"].setdefault("count", 1)
        if len({r["sequence"] for r in records}) > 1 and not all(c["has_pairing"] for c in info):
            warnings.append("Some chains lack a pairing file. Check pairedMsaPath before using this existing MSA.")
    if args.plan_only:
        plan = dict(**metadata, request=request, warnings=warnings, executed=False)
        print(json.dumps(plan, indent=2))
        return plan

    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "input.json", request)
    if mode == "colabfold":
        metadata.update(_search(request, output))
        source = output / "input_portable.json"
        write_json(source, request)
        request, info = validate_input(source, fasta, name=args.name, require_msa=True)
    for warning in warnings:
        print(f"WARNING: {warning}", file=sys.stderr)
    ready = output / "input_ready.json"
    summary = dict(**metadata, chains=info, warnings=warnings, ready=str(ready))
    write_json(output / "msa_summary.json", summary)
    write_json(ready, canonicalize_paths(request, source.parent))
    print(f"MSA_READY_JSON={ready}", flush=True)
    return summary


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, tarfile.TarError) as exc:
        sys.exit(f"MSA preparation failed: {exc}")
