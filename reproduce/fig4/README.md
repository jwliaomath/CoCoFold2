# Run ablation experiments on 6ZBH

Use the same placed model, diffusion cache and particle data for both controls.
**Resampled** (Random) freezes the diffusion weights and optimizes an additive
latent bias with fresh diffusion noise at each decode. **Fine-tuning** updates
the diffusion-module weights with fixed diffusion noise. The 6ZBH example uses
AdamW learning rates of `0.01` for the latent bias and `1e-5` for the diffusion
weights. Both runs use a batch size of 32 and seed 42.

## Inputs

Prepare a processed particle STAR file with particle poses and CTF metadata,
its corresponding MRCS stacks, a Protenix-v1 starting model placed in the
experimental coordinate frame, and its matching initial diffusion cache.
For this example, 1,181 particles were drawn randomly from the available
6ZBH particle set using cryoSPARC's particle-set tool. EMPIAR-10437 identifies
the parent dataset. Use the same exported STAR and matching image stacks for
both controls. Use a diffusion cache from a trusted source.

| Target | Parent dataset | Particles | Box | Å/pixel | Projection origin, Å (each axis) | FRC cutoff, Å | Microbatch | TransR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 6ZBH | EMPIAR-10437 | 1,181 | 288 | 1.073 | 154.512 | 2.146 | 8 | yes |

## GPU smoke test

Use the repository's [GPU environment](../../docs/installation.md) and run
from its root. Each control runs on one GPU.

```bash
python reproduce/fig4/run.py 6ZBH fine-tuning \
    --star inputs/6zbh/particles.star --particles inputs/stacks \
    --placed-model inputs/6zbh/placed.cif --cache inputs/6zbh/diffusion.pth \
    --output-dir results/ablations/6zbh-fine-tuning-smoke --smoke
```

For Resampled, select `resampled` and use its own output directory.
The launcher copies the first 32 particle rows into `smoke_32.star`, retaining
their experimental metadata. The smoke job does one optimizer update with four
microbatches of eight particles and writes `model_1.cif` and `record/`. Its
purpose is to verify that the real-weight training and export path runs.

## Run both controls on the full subset

Remove `--smoke` and set a fresh output directory such as
`results/ablations/6zbh-fine-tuning`. The launcher uses the full STAR for 10 epochs
and writes `model_10.cif`, its checkpoint and run records.

Add `--dry-run` to inspect the command without opening inputs or creating
files. Use `--check-inputs` with a separate output directory for the
trainer's CPU preflight.

Both controls use fixed-frame projections with the 6ZBH pose convention and
optimize the GMM amplitudes and widths. They decode each microbatch and apply
a new Kabsch fit to the placed CIF. For other inputs, use the
[single-GPU ablation commands](../../src/ablation/README.md) with the geometry
and projection settings for your dataset.

## Evaluate the endpoints

Evaluation uses the pinned ModelAngelo 1.0.13 source checkout and runs on CPU.
The tested evaluator environment contains Python 3.11.5, NumPy 1.26.4, SciPy
1.11.1, Biopython 1.84, Torch 2.1.2, einops 0.8.1, loguru 0.7.3, pandas 2.2.0,
tqdm 4.65.0, and psutil 5.9.0. [Pinned ModelAngelo source](https://github.com/3dem/model-angelo/tree/5e150c96de80b0075148c3c5220299d5f5c95e22)

```bash
python reproduce/fig4/evaluate.py --modelangelo /path/to/model-angelo \
    --prediction results/ablations/6zbh-fine-tuning/model_10.cif \
    --reference inputs/6zbh/reference.cif
```

Use the same experimental reference CIF to evaluate each refined endpoint and
the placed starting model. The evaluator uses two-round matching, a 3 Å cutoff
and seed 42. It reports the native ModelAngelo backbone and Cα RMSD fields,
completeness (recall multiplied by sequence match), and the hashes of both
coordinate inputs. The native
RMSD-labeled fields are mean distances on the matched atom sets in this
version. The placed initial and reference CIFs must have sufficient overlap
for the native spatial correspondence to start.
