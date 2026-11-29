# 7U8P large-complex refinement

This recipe follows the training settings of the 7U8P J958 particle-refinement
experiment from Table S7. Cache generation and particle refinement use
separate environments. The [Big adapter](../big/) exports contextual conditioning
from the full-complex Protenix run. The public CoCoFold2 component trainer then
refines the placed groups, one per GPU, with a shared particle loss.

| Case | Supplied particle subset | Groups in rank order | GPUs | Successful microbatch | S7 endpoints, Independent / Contextual |
| --- | --- | --- | ---: | ---: | --- |
| [7U8P](7u8p.json) | J958, 4,956 particles, EMPIAR-10874 | ADIMQ, BEJNR, CFKOS, HLd, aefGT, bghijklmno, cp | 7 | 6 | 2114554 / 2116679 |

Both modes use the same particle subset, fixed-frame origin, random seed 42,
32 particles per optimizer step, and 10 epochs. The presets use the successful
microbatch size directly. The historical jobs used an OOM retry ladder.
The launcher selects `--decode-mode legacy` to match the repeated-decode
algorithm used in the recorded runs. The case JSON records the historical
trainer checksum and runtime versions. The public runner uses the current
trainer, so reruns can differ numerically. The FRC cutoff is
a loss setting. The reported GPU counts here refer to refinement.

## Inputs

For the archived settings, obtain the exact processed STAR subset, stacks,
component cache files, and placed input CIFs. The public EMPIAR accessions
identify the underlying experiments. The selected STAR subsets and fitted
placements are distinct artifacts identified by their checksums in the case
JSONs. An exact historical rerun requires access to those files.
Check the STAR image paths when moving stacks. Relative filenames are resolved
under the supplied MRC root, and absolute STAR paths are used as written.
Rewriting STAR paths for relocation changes the byte checksum.

- **Independent.** Use ordinary CoCoFold2 component caches generated with
  Protenix-v1. The recorded setup uses model `protenix_base_default_v1.0.0`,
  prediction seed 101, one sample, five diffusion steps, and fixed diffusion
  seed 42. 7U8P has seven distinct caches. Put the cache files named in
  the case JSON together under the chosen cache directory.
- **Contextual.** Follow the [Big adapter](../big/) with the case JSON, the
  original full Protenix input JSON and its MSAs, and the independent caches
  as compatibility references. Give the resulting cache directory to the
  refinement launcher. Use the adapter's per-cache decoded CIFs for placement.
  The full Big sample and separately decoded component structures come from
  different sampling runs. 7U8P uses the corrected partition metadata in
  the contextual caches.
- **Placement.** Supply each mode's own placed CIFs. The chain IDs are
  case-sensitive and follow the case JSON. Both modes used whole-component
  fits to the supplied placements. The saved Contextual
  `placedv2` has a reference-assisted rigid correction for component HLd.
  The original placement protocol for its other six components is only
  partially documented. Use the exact archived placed CIFs when comparing
  to S7. Passing the native Big CIF directly as an already placed component
  would change the experiment.

Read `components[].independent` or `components[].contextual` for exact input
basenames. The SHA-256 fields identify archived artifacts and allow you to
distinguish the corrected HLd from earlier files with the same name.

### Reassemble the full Protenix input

Use the archived full Protenix JSON if available. You can also assemble it
from existing per-block JSONs with precomputed MSAs. This preserves the
original copy ordering and reuses the first block's MSA for each sequence,
in the case's rank order. The case sequence checksums detect changed chains
or copy counts. Supply one `--block-input ID=JSON` for every component:

```bash
python reproduce/large_complexes/prepare_full_input.py --case 7u8p \
  --block-input 7u8pADIMQ=/data/J958/7u8pADIMQ.json \
  --block-input 7u8pBEJNR=/data/J958/7u8pBEJNR.json \
  --block-input 7u8pCFKOS=/data/J958/7u8pCFKOS.json \
  --block-input 7u8pHLd=/data/J958/7u8pHLd.json \
  --block-input 7u8paefGT=/data/J958/7u8paefGT.json \
  --block-input 7u8pbghijklmno=/data/J958/7u8pbghijklmno.json \
  --block-input 7u8pcp=/data/J958/7u8pcp.json \
  --output /work/J958/7u8p_full.json
```

Pass the full JSON to the [Big adapter](../big/).
Use the original precomputed A3Ms to match the recorded experiment. The
helper accepts existing direct A3M paths or a legacy
`msa.precomputed_msa_dir`. The adapter verifies MSA query identity before
feature export.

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

## Prepare and run an arm

From the checkout root, with the CoCoFold2 environment active:

```bash
python reproduce/large_complexes/prepare_refinement.py \
  --case 7u8p --mode contextual --star /data/J958/958.star \
  --mrc-root /data/particles --cache-dir /work/J958/caches \
  --placed-dir /data/J958/contextual_placedv2 --resource-root /data/protenix \
  --output /work/J958/contextual_refinement --dry-run
```

The dry run prints the ordered component manifest, preflight command, launch
command and expected endpoint without accessing caches or requiring a GPU.
Omit `--dry-run` to prepare the new directory. Use
`--verify-archive-inputs` to require the exact archived input byte checksums.
Preparation snapshots the STAR and placed CIFs.
The generated `run.sh` uses the caches in place. Keep those files unchanged
between preparation and execution.

Inside one node's GPU allocation with seven visible GPUs,
run `bash /work/J958/contextual_refinement/run.sh` with the CoCoFold2 environment.
The script performs trainer input validation before launching the distributed
job. It writes epoch records, training logs and the endpoint
`refinement/model_merged_10.cif`. Choose a fresh output directory for each arm or
rerun.

### Run a single-update smoke test

Add `--smoke` to the preparation command and choose a fresh output directory
for each mode. Pair it with `--dry-run` to inspect the selected settings. The
smoke test uses the first 32 rows from the supplied real-particle STAR and
retains the optics table. The original STAR is separately snapshotted.
`--verify-archive-inputs` checks its original hash before the subset is
written. One epoch with a batch size of 32 and a microbatch of 6 performs one
optimizer update across all seven ranks. Execute the generated `run.sh` as
above and check for `refinement/model_merged_1.cif`. This output checks
the training path. The ten-epoch endpoint is used for the Table S7 scores.

## Evaluate the endpoints

Use ModelAngelo 1.0.13 with the 3 Å matching cutoff for both the merged placed
start and the merged epoch-10 output. Use the archived `7u8p_placed.cif`.
Each case JSON identifies the exact evaluator reference, placed start and
archived epoch-10 model by SHA-256.
The repository provides a [native ModelAngelo wrapper](../fig4/evaluate.py):

```bash
python reproduce/fig4/evaluate.py --modelangelo /tools/model-angelo-1.0.13 \
  --prediction /work/J958/contextual_refinement/refinement/model_merged_10.cif \
  --reference /data/J958/7u8p_placed.cif
```

The historical values in the JSONs summarize the archived S7 endpoint
evaluations. The wrapper controls the matching seed for reproducible local
re-evaluation. The historical Table S7 seed could not be recovered from the
archived metric summary, so compare settings and both matched distance and
completeness together before interpreting numerical differences.
