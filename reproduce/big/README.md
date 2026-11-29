# Contextual cache export with Anthropic Big

This optional adapter reproduces the Big-to-CoCoFold2 cache handoff used in the 7U8P J958 Contextual run. Big computes full-assembly Pairformer features. The export tap selects each component's single features and pair block from the row-wise shards. Conversion reconstructs one local pair block at a time and rebuilds the component relative-position and atom-local features. Full-assembly diffusion and subsequent component-only decoding use separate sampling schedules.

## Inputs and environments

- Have the archived full Protenix input JSON and its local A3M files. The JSON must contain a single protein-only assembly. Each entity must name its existing MSA files with absolute `pairedMsaPath` or `unpairedMsaPath` values. Use the recorded MSA and full-input ordering. Equivalent sequence copies inherit their recorded chain labels here, while experimental placement is a later step.
- Use the [7U8P case JSON](../large_complexes/7u8p.json) and the seven compatible initial independent diffusion caches. Independent caches supply the frozen weights, constructor configuration and local decode schedule. Conversion checks the atom and residue identities, sequence, and exact frozen weights against the Big export. The [7U8P recipe](../large_complexes/README.md) describes how to prepare the full JSON from the seven input JSONs if needed.
- Have a local checkout and installation of the [Big optimization kit at `f4f62fa6592ae4938d49b1757bea0cfeff9f468e`](https://github.com/anthropics/uplifting-biomolecular-modeling/tree/f4f62fa6592ae4938d49b1757bea0cfeff9f468e/protenix_v1) with Protenix **1.1.0**. Use the kit's pinned environment and already provisioned weights and chemical data. Perform conversion and local decoding separately in the CoCoFold2 **Protenix 1.0.2** environment. Supply only trusted `.pt` and `.pth` artifacts because they contain serialized Python and tensor objects.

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

In the Big environment, set `KIT` to the absolute checkout root and export `PROTENIX_ROOT_DIR` as the existing weights/data root. The 7U8P export reused the successful `7u8p_big8` command settings. The prepared defaults were seed 101, 10 Pairformer cycles, and 200 full-complex diffusion steps. For a historical replay, compare the archived `command.sh` and use its values via `BIG_SEED`, `BIG_CYCLES`, and `BIG_STEPS` if they differ from the defaults below.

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

`caches/{component}_big_contextual_diffusion_data.pth` is the input cache for refinement. Check `CACHE_COMPLETE.json` and `DECODE_COMPLETE.json`. `SOURCE_EXPORT_MANIFEST.json` gives all components the same content-addressed source identity. The two decoded CIFs contain the same unplaced coordinates, with either the cache's native chain names or the archived experiment's original chain names. The [7U8P recipe](../large_complexes/README.md) describes the placed inputs and grouped particle refinement. With a freshly exported cache and an archived placement, validate the atom identities, chain mapping and grouped inputs before training. Archive-byte validation applies to the exact archived cache and placement pair.

## Smoke tests

For a fresh end-to-end smoke, start with a fresh `RUN_DIR` and set `BIG_SEED=101 BIG_CYCLES=10 BIG_STEPS=5` before the export command above. Use the same full 7U8P input, pinned weights and eight GPUs. The exporter writes the shards before it calls the full-complex diffusion sampler. Five steps shorten that last operation while keeping upstream feature generation and rank dispatch in the check. Full-complex Pairformer compute and initial compilation can still be substantial.

Complete the single-GPU conversion and decode. An `EXPORT_COMPLETE.json` plus seven successful components in both `CACHE_COMPLETE.json` and `DECODE_COMPLETE.json` establish the cache and decode handoff. Record the shortened full-complex sample separately from the archived prediction and refinement results. The pinned CLI exposes the short schedule and the local CPU test verifies its argument handoff. Real GPU execution is a separate check.

To test just the single-GPU stages, use the exact `spec.json` and `shards` directory from a completed export in the [conversion and decode commands](#convert-and-decode-on-one-gpu). Keep output directories fresh. The spec must match `shards/request.json` and its independent cache paths must resolve. That smoke exercises the saved-shard checks, assembly of the seven component caches and local decoding. A fresh eight-GPU smoke additionally covers the upstream Big launcher and feature export.

## Repair an early export

The original 7U8P export required a metadata-only repair. Fresh conversions already write the needed source identity. For an early successful run, supply its original spec, shard markers and original finalize directory. The repair writes a fresh directory containing the repaired caches and the existing decoded CIFs, verifies tensor equality, and checks the complete token/atom partition.

```bash
python "$REPO/reproduce/big/repair_partition_metadata.py" \
  --spec "$ARCHIVED_SPEC" --shards "$ARCHIVED_SHARDS" \
  --source "$ARCHIVED_FINALIZE" --output "$NEW_FINALIZE"
```

Run `python -m pytest -q reproduce/big/test_big_adapter.py` for the CPU-only checks of chain order, input identity, noncontiguous row shards, parent-to-rank dispatch and legacy repair. Actual GPU export and cache decoding require the pinned environments and datasets above.
