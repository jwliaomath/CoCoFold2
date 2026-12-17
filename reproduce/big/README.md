# Contextual cache export with Anthropic Big

Use the Anthropic Big adapter to prepare contextual component caches from a
large assembly, illustrated here with 7U8P. Big computes full-assembly
Pairformer features. The exporter saves the single features and pair block
for each component from the row-sharded features. Conversion reconstructs one
pair block at a time and builds the component's relative-position and
atom-local features. Full-assembly prediction and component decoding use
separate diffusion schedules. CoCoFold2 refines the placed components using
the converted caches. [7U8P refinement guide](../large_complexes/README.md)

## Inputs and environments

- Provide one full Protenix input JSON for a single protein-only assembly
  and its local A3M files. Set absolute `pairedMsaPath` or `unpairedMsaPath`
  values for each entity. Keep the chain-copy order specified in the case.
  For a new full-assembly FASTA, the [ColabFold input guide](../../docs/data_requirements.md#prepare-msas-from-fasta)
  explains how to generate `input_ready.json` for `FULL_INPUT`. Check that the
  JSON uses explicit A3M paths if you reuse older alignments.
- Provide the case definition and compatible initial independent diffusion
  caches for all seven groups. The caches supply the constructor settings
  and local decode schedule. Conversion checks the atom and residue
  identities, sequence, and frozen weights against the Big export. See the
  [7U8P case definition](../large_complexes/7u8p.json) and
  [input preparation guide](../large_complexes/README.md#reassemble-the-full-protenix-input).
- Set up the Big optimization kit at `f4f62fa6592ae4938d49b1757bea0cfeff9f468e`
  with Protenix **1.1.0** and provision its weights and chemical data. Use the
  CoCoFold2 environment with Protenix **1.0.2** for cache conversion and
  component decoding. Supply only trusted `.pt` and `.pth` files because
  they contain serialized Python and tensor objects. [Pinned Big kit](https://github.com/anthropics/uplifting-biomolecular-modeling/tree/f4f62fa6592ae4938d49b1757bea0cfeff9f468e/protenix_v1)

## Prepare a specification

Run from the CoCoFold2 checkout. Set `FULL_INPUT` to the full Protenix JSON and `CACHE_DIR` to the directory holding the seven independent caches under the filenames below. Set `RUN_DIR` to a fresh work directory. Use absolute paths for these variables because the export command enters the kit checkout.

```bash
REPO="$PWD"
mkdir -p "$RUN_DIR"
python "$REPO/reproduce/big/prepare_spec.py" \
  --case "$REPO/reproduce/large_complexes/7u8p.json" \
  --input "$FULL_INPUT" --output "$RUN_DIR/spec.json" \
  --reference-cache "7u8pADIMQ=$CACHE_DIR/7u8pADIMQ_diffusion_data.pth" \
  --reference-cache "7u8pBEJNR=$CACHE_DIR/7u8pBEJNR_diffusion_data.pth" \
  --reference-cache "7u8pCFKOS=$CACHE_DIR/7u8pCFKOS_diffusion_data.pth" \
  --reference-cache "7u8pHLd=$CACHE_DIR/7u8pHLd_diffusion_data.pth" \
  --reference-cache "7u8paefGT=$CACHE_DIR/7u8paefGT_diffusion_data.pth" \
  --reference-cache "7u8pbghijklmno=$CACHE_DIR/7u8pbghijklmno_diffusion_data.pth" \
  --reference-cache "7u8pcp=$CACHE_DIR/7u8pcp_diffusion_data.pth"
```

Keep the generated spec with the run. It records the case partition and SHA-256 of the full input and MSA files. The exporter checks them before starting the multi-GPU run.

## Export on one node with eight visible GPUs

In the Big environment, set `KIT` to the absolute checkout root and export
`PROTENIX_ROOT_DIR` as the root containing weights and resources. The 7U8P
example uses eight GPUs for export, seed 101, 10 Pairformer cycles and 200
full-assembly diffusion steps. The command exposes `BIG_SEED`, `BIG_CYCLES`
and `BIG_STEPS` as overrides.

```bash
(
  set -e
  unset PROTENIX_V1_OPT PROTENIX_V1_OPT_N_GPU PROTENIX_V1_OPT_DET
  unset MODEL_OPT_TARGET_GPU MODEL_OPT_STACK_KEY LAYERNORM_TYPE
  export MODEL_OPT="$KIT/protenix_v1"
  cd "$KIT/protenix_v1"
  source configs/a100.env
  python -m protenix_v1_opt._producers
  python -I stock/check_pins.py
  python "$REPO/reproduce/big/export_big.py" --spec "$RUN_DIR/spec.json" \
    --dest "$RUN_DIR/shards" --kit "$KIT" -- pred --mode big --det 1 --n_gpu 8 \
    --input "$FULL_INPUT" --out_dir "$RUN_DIR/official_prediction" \
    --model_name protenix_base_default_v1.0.0 --seeds "${BIG_SEED:-101}" \
    --cycle "${BIG_CYCLES:-10}" --step "${BIG_STEPS:-200}" --sample 1 \
    --use_msa true --use_template false --use_seeds_in_json false
)
```

The official CLI launches its own rank processes. The adapter forwards the command through that launcher and records a checksum for every saved shard. Proceed after `shards/EXPORT_COMPLETE.json` exists. The tap reads the component blocks directly from the row-sharded features and preserves the upstream full-model prediction.

## Convert and decode on one GPU

In the separate CoCoFold2 environment, run the following commands. The converted caches retain the original global asym/entity/sym IDs and have component-local atom conditioning. Each inherits the five-step decode schedule from its independent cache.

```bash
python "$REPO/reproduce/big/finalize_cache.py" --spec "$RUN_DIR/spec.json" \
  --shards "$RUN_DIR/shards" --output "$RUN_DIR/caches" \
  --coco-src "$REPO/src" --device cuda:0
python "$REPO/reproduce/big/decode_caches.py" --spec "$RUN_DIR/spec.json" \
  --caches "$RUN_DIR/caches" --output "$RUN_DIR/initial_cifs" \
  --coco-src "$REPO/src" --device cuda:0 --seed 42
```

`caches/{component}_big_contextual_diffusion_data.pth` is the input cache for
refinement. Check `CACHE_COMPLETE.json` and `DECODE_COMPLETE.json`.
`SOURCE_EXPORT_MANIFEST.json` identifies the shared source of the component
caches. Each component has two decoded CIFs with the same unplaced coordinates.
One uses the cache's native chain names and the other uses the case's original
chain names. Fit the component structures into the experimental frame and
validate their atom identities and chain maps before training. [7U8P refinement guide](../large_complexes/README.md)

## Smoke tests

For an end-to-end smoke run, use a fresh `RUN_DIR` and export
`BIG_SEED=101 BIG_CYCLES=10 BIG_STEPS=5` before the command above. Use the
full 7U8P input, pinned weights and eight GPUs. Five steps shorten
full-assembly diffusion. The run still includes full-assembly Pairformer
feature generation and any initial compilation.

Complete the single-GPU conversion and decode. Check for
`EXPORT_COMPLETE.json` and seven successful components in both
`CACHE_COMPLETE.json` and `DECODE_COMPLETE.json` before preparing refinement.

To test just the single-GPU stages, use the exact `spec.json` and `shards` directory from a completed export in the [conversion and decode commands](#convert-and-decode-on-one-gpu). Keep output directories fresh. The spec must match `shards/request.json` and its independent cache paths must resolve. That smoke exercises the saved-shard checks, assembly of the seven component caches and local decoding. A fresh eight-GPU smoke additionally covers the upstream Big launcher and feature export.

## Repair an early export

For a legacy export that needs corrected partition metadata, supply its
original spec, shard markers and finalize directory. The repair writes a
fresh directory with the repaired caches and existing decoded CIFs, verifies
tensor equality and checks the complete token and atom partition.

```bash
python "$REPO/reproduce/big/repair_partition_metadata.py" \
  --spec "$ARCHIVED_SPEC" --shards "$ARCHIVED_SHARDS" \
  --source "$ARCHIVED_FINALIZE" --output "$NEW_FINALIZE"
```

Run `python -m pytest -q reproduce/big/test_big_adapter.py` for the CPU-only checks of chain order, input identity, noncontiguous row shards, parent-to-rank dispatch and legacy repair. Actual GPU export and cache decoding require the pinned environments and datasets above.
