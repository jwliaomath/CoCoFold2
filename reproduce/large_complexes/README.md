# Large-complex refinement with 7U8P

Component-parallel CoCoFold2 refines a large assembly as groups of chains.
Each GPU decodes and renders one placed group. The trainer sums the group
projections in a shared experimental frame and evaluates a common particle loss.

- **Independent** generates one Protenix conditioning cache per group.
- **Contextual** extracts group conditioning from a full-assembly Pairformer
  run. For the 7U8P example, use the [Anthropic Big adapter](../big/README.md)
  for full-assembly feature generation and cache export.

Both modes decode structures within individual groups. Choose one group per
refinement GPU, with each group sized to fit its GPU's memory. For a custom
partition, see the [component-parallel tutorial](../../docs/component_parallel_tutorial.md).

| Case | Particle subset | Groups in rank order | Refinement GPUs |
| --- | --- | --- | ---: |
| [7U8P](7u8p.json) | 4,956 particles, EMPIAR-10874 | `ADIMQ`, `BEJNR`, `CFKOS`, `HLd`, `aefGT`, `bghijklmno`, `cp` | 7 |

The 7U8P presets use the same particle subset and fixed-frame origin in both
modes. They select legacy decoding, seed 42, a batch size of 32, a microbatch
size of 6, and 10 refinement epochs. Contextual Big export and cache
conversion are separate stages with their own GPU requirements.

## Inputs

Supply the processed particle STAR, the image stacks it references, one
conditioning cache per group, and the corresponding placed CIFs. The 7U8P
example uses 4,956 experimental particle images from the 19,158-image
`TundraPolished.mrcs` stack in EMPIAR-10874. The selection method for this
subset is undocumented in the available run records. Use the same exported STAR for both
parallel modes. For a new selection, see the [particle subset guide](../README.md#prepare-the-particle-subset).

The case JSON records the checksums of the example STAR and fitted placements.
Relative image paths in the STAR resolve under the supplied MRC root. Check
absolute paths before moving the stacks. Rewriting STAR paths changes the file
checksum.

- **Independent.** Use ordinary CoCoFold2 component caches generated with
  Protenix-v1. The example uses model `protenix_base_default_v1.0.0`,
  prediction seed 101, one sample, five diffusion steps, and fixed diffusion
  seed 42. 7U8P has seven distinct caches. Put the cache files named in
  the case JSON together under the chosen cache directory.
- **Contextual.** Supply the case JSON, the full-assembly Protenix input with
  precomputed MSAs, and the independent caches as compatibility references.
  Convert the exported shards into component caches and decode the initial
  component CIFs with the [Big adapter](../big/README.md).
- **Placement.** Fit each mode's decoded component CIFs into the same
  experimental frame before training. Preserve the case-sensitive chain IDs
  and atom order expected by its cache. The 7U8P example uses whole-component
  alignment in both modes. The saved Contextual placement includes a
  reference-assisted rigid correction for component `HLd`.

Read `components[].independent` or `components[].contextual` for input
basenames and chain maps. The SHA-256 fields identify the saved input files.

### Reassemble the full Protenix input

For a new ColabFold search, [prepare one input](../../docs/data_requirements.md#prepare-msas-from-fasta)
from the full assembly FASTA in the `full_chain_order` of `7u8p.json`. Pass
the absolute path of `input_ready.json` as `FULL_INPUT` to the Big adapter.
Do not combine pairing files from separate group searches. The tool assigns
pair IDs by row within each search, so equal IDs in different searches can
refer to unrelated hits.

For archived group inputs with compatible MSAs, the helper below reconstructs
the full JSON in the case's copy order. It checks sequence identities and
copy counts and takes the first available MSA for each sequence in rank
order. It does not recompute cross-group pairings. Supply one
`--block-input ID=JSON` for every component.

```bash
python reproduce/large_complexes/prepare_full_input.py --case 7u8p \
  --block-input 7u8pADIMQ=/data/7u8p/7u8pADIMQ.json \
  --block-input 7u8pBEJNR=/data/7u8p/7u8pBEJNR.json \
  --block-input 7u8pCFKOS=/data/7u8p/7u8pCFKOS.json \
  --block-input 7u8pHLd=/data/7u8p/7u8pHLd.json \
  --block-input 7u8paefGT=/data/7u8p/7u8paefGT.json \
  --block-input 7u8pbghijklmno=/data/7u8p/7u8pbghijklmno.json \
  --block-input 7u8pcp=/data/7u8p/7u8pcp.json \
  --output /work/7u8p/7u8p_full.json
```

The helper accepts existing direct A3M paths or a legacy
`msa.precomputed_msa_dir`. The adapter verifies MSA query identity before
feature export. Pass the full JSON to the [Big adapter](../big/README.md).

### Generate an independent cache

Repeat this command with the input for each named component. Set `NAME`,
`BLOCK_JSON`, `CACHE_DIR`, `WORK` and `PROTENIX_ROOT_DIR` to local values.

```bash
python src/inference.py --resource-root "$PROTENIX_ROOT_DIR" \
  --model_name protenix_base_default_v1.0.0 \
  --load_checkpoint_dir "$PROTENIX_ROOT_DIR/checkpoint" \
  --input_json_path "$BLOCK_JSON" --sample_name "$NAME" \
  --output_model_dir "$CACHE_DIR/" --dump_dir "$WORK/$NAME" \
  --seeds 101 --diffusion-seed 42 --rng-mode legacy \
  --train-deterministic --N_step 5 --N_sample 1 \
  --use_msa true --use_template false

python src/get_pdb.py --pdbid "$NAME" \
  --diffusion_data_dir "$CACHE_DIR/${NAME}_diffusion_data.pth" \
  --out_dir "$WORK/$NAME/initial" --output-format cif \
  --seed 42 --rng-mode legacy --device cuda:0
```

## Prepare and run a refinement mode

From the checkout root, with the CoCoFold2 environment active:

```bash
python reproduce/large_complexes/prepare_refinement.py \
  --case 7u8p --mode contextual --star /data/7u8p/particles.star \
  --mrc-root /data/particles --cache-dir /work/7u8p/caches \
  --placed-dir /data/7u8p/placed_contextual --resource-root /data/protenix \
  --output /work/7u8p/contextual_refinement --dry-run
```

The dry run prints the ordered component manifest, preflight command, launch
command and expected endpoint without accessing caches or requiring a GPU.
Omit `--dry-run` to prepare the new directory. Use `--mode independent` with
the independent cache and placement directories to run that mode. Set a
distinct `--output` directory for each mode. Add `--verify-archive-inputs`
to require the input byte checksums stored in the case JSON. Preparation
snapshots the STAR and placed CIFs.
The generated `run.sh` uses the caches in place. Keep those files unchanged
between preparation and execution.

Inside one node's GPU allocation with seven visible GPUs,
run `bash /work/7u8p/contextual_refinement/run.sh` with the CoCoFold2 environment.
The script performs trainer input validation before launching the distributed
job. It writes epoch records, training logs and the final model at
`refinement/model_merged_10.cif`. Choose a fresh output directory for each run.

### Run a single-update smoke test

Add `--smoke` to the preparation command and choose a fresh output directory
for each mode. Pair it with `--dry-run` to inspect the selected settings. The
smoke test uses the first 32 rows from the supplied real-particle STAR and
retains the optics table. The original STAR is separately snapshotted.
`--verify-archive-inputs` checks its original hash before the subset is
written. One epoch with a batch size of 32 and a microbatch of 6 performs one
optimizer update across all seven ranks. Execute the generated `run.sh` as
above and check for `refinement/model_merged_1.cif`.

## Evaluate the models

Use the same experimental reference when evaluating a merged placed starting
model and a refined model. The example uses `7u8p_placed.cif` and ModelAngelo
1.0.13 with a 3 Å matching cutoff. Run the wrapper for each model.

```bash
python reproduce/fig4/evaluate.py --modelangelo /tools/model-angelo-1.0.13 \
  --prediction /work/7u8p/contextual_refinement/refinement/model_merged_10.cif \
  --reference /data/7u8p/7u8p_placed.cif
```

The wrapper sets a matching seed and reports both matched distances and
completeness. Use the same matching settings when comparing models.
