# Ablation experiments and large-complex refinement

| Example | Experimental particles | What it covers |
| --- | --- | --- |
| [6ZBH single-GPU ablations](fig4/README.md) | 1,181 randomly sampled in cryoSPARC | Resampled updates the latent bias with fresh diffusion noise. Fine-tuning updates diffusion weights with fixed noise at a learning rate of `1e-5`. |
| [6ZBH component-parallel refinement](../examples/6zbh_parallel/README.md) | 3,324 selected with CryoSieve | Refine chain A on one GPU and chains B–D on a second GPU using Independent or Contextual conditioning. |
| [7U8P component-parallel refinement with Big export](large_complexes/README.md) | 4,956 from EMPIAR-10874 | For Contextual conditioning, generate full-assembly features with Big. Refine seven chain groups on seven GPUs. |

Independent refinement starts from one Protenix conditioning cache per
group. Contextual refinement starts from features computed for the full
assembly. Both refine the placed components against a common particle loss
in a shared experimental coordinate frame. The general preparation steps are
described in the [component-parallel tutorial](../docs/component_parallel_tutorial.md).

Use the CoCoFold2 environment for refinement and cache conversion and the
pinned Big environment for Big export. Obtain the particle inputs, placed
models, model weights, and MSA files listed in each guide. [Installation](../docs/installation.md)

## Prepare the particle subset

Start from a processed particle set with poses and CTF estimates. To sample
uniformly, randomly draw the desired number of particles from the available
set and record the selection seed when supported. To select by particle
quality, use CryoSieve and record the retention settings. Export the selected
rows as a STAR file with working paths to the image stacks. Use the same STAR
and stacks for each method being compared.

## Short setup checks

- **6ZBH ablations.** Run each control with `--smoke` on one GPU. The launcher uses
  32 particles for one optimizer update and writes `model_1.cif` and run records.
  [6ZBH smoke test](fig4/README.md#gpu-smoke-test)
- **6ZBH parallel.** Use `--dry-run` to check the two-rank launch command
  before starting refinement. [6ZBH parallel launch](../examples/6zbh_parallel/README.md#full-refinement-without-slurm)
- **7U8P.** Use `BIG_STEPS=5` for a short full-assembly export on eight GPUs,
  then convert and decode the seven caches on one GPU. Run the Contextual
  launcher with `--smoke` on seven GPUs and check `refinement/model_merged_1.cif`.
  [Big smoke test](big/README.md#smoke-tests) · [7U8P smoke test](large_complexes/README.md#run-a-single-update-smoke-test)

## Run the CPU checks

```bash
python tests/run_public_tests.py --groups reproduction b9 --output results/reproduction_check
```
