# Figure 4 and Supplementary Table S6 ablations

This example runs the two Figure 4 controls on 6ZBH. The full recipe uses 10
epochs, batch size 32 and seed 42. Fine-tuning uses an AdamW weight learning
rate of `1e-5`. Resampled optimizes the latent bias with `0.01`.

## Inputs

Prepare the same particle subset STAR, its associated MRCS stacks, the placed
Protenix-v1 initial CIF, and the matching initial diffusion cache. The STAR
must carry the experiment's poses and CTF metadata. Subset 69 identifies the
processed particle inputs. Use those inputs and the placed coordinates to
reproduce the paper. The EMPIAR accession identifies the raw particle
dataset. PyTorch loads the supplied cache. Use a cache from a trusted source.

| Target | Parent entry | Paper subset | Particles | Box | Å/pixel | Projection origin, Å (each axis) | FRC cutoff, Å | Microbatch | TransR |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 6ZBH | EMPIAR-10437 | 69 | 1,181 | 288 | 1.073 | 154.512 | 2.146 | 8 | yes |

## GPU smoke test

Use the repository's [GPU environment](../../docs/installation.md) and run
from its root. The archived jobs used one GPU, Protenix 1.0.2, Python 3.11,
and PyTorch 2.7.1 with CUDA 12.6.

```bash
python reproduce/fig4/run.py 6ZBH fine-tuning \
    --star inputs/6zbh/69.star --particles inputs/stacks \
    --placed-model inputs/6zbh/placed.cif --cache inputs/6zbh/diffusion.pth \
    --output-dir results/fig4/6zbh-fine-tuning-smoke --smoke
```

For the other control, select `resampled` and use its own output directory.
The launcher copies the first 32 particle rows into `smoke_32.star`, retaining
their experimental metadata. The smoke job does one optimizer update with four
microbatches of eight particles and writes `model_1.cif` and `record/`. Its
purpose is to verify that the real-weight training and export path runs.

## Full 6ZBH recipe

Remove `--smoke` and set a fresh output directory such as
`results/fig4/6zbh-fine-tuning`. The launcher uses the full STAR for 10 epochs
and writes `model_10.cif`, its checkpoint and run records.

Add `--dry-run` to inspect the command without opening inputs or creating
files. Use `--check-inputs` with a separate output directory for the
trainer's CPU preflight.

Both controls use fixed-frame projections, the archived particle sign,
legacy GMM and RNG settings, and one diffusion decode and detached Kabsch
placement per microbatch. They optimize GMM amplitudes and widths. Resampled
uses advancing diffusion stochasticity and frozen decoder weights. Fine-tuning
updates the diffusion-module weights with fixed stochasticity. The recipe
explicitly uses legacy repeated decoding to match the paper's ablation code.

The default launcher uses the public CoCoFold2 source. The six archived jobs
used the same 45-file source snapshot. Its optimization loop and diffusion
sampler are preserved here, with the shared-decode CLI and current projection
preflight handled explicitly. For byte-exact source selection, pass
`--historical-source /path/to/archived/src` using the experiment's archived
source tree. The launcher checks all 45 SHA-256 values before starting it.
Keep the original source file bytes when unpacking the archive.

## Evaluate the endpoints

Evaluation uses the pinned ModelAngelo 1.0.13 source checkout and runs on CPU.
The tested evaluator environment contains Python 3.11.5, NumPy 1.26.4, SciPy
1.11.1, Biopython 1.84, Torch 2.1.2, einops 0.8.1, loguru 0.7.3, pandas 2.2.0,
tqdm 4.65.0, and psutil 5.9.0. [Pinned ModelAngelo source](https://github.com/3dem/model-angelo/tree/5e150c96de80b0075148c3c5220299d5f5c95e22)

```bash
python reproduce/fig4/evaluate.py --modelangelo /path/to/model-angelo \
    --prediction results/fig4/6zbh-fine-tuning/model_10.cif \
    --reference inputs/6zbh/reference.cif
```

Use the placed prior and CoCoFold2 epoch-10 CIFs for the two other Figure 4
conditions. The evaluator uses two-round matching, a 3 Å cutoff and seed 42.
It reports the native ModelAngelo backbone and Cα RMSD fields and sequence
coverage (completeness), with the hashes of both coordinate inputs. The native
RMSD-labeled fields are mean distances on the matched atom sets in this
version. The placed initial and reference CIFs must have sufficient overlap
for the native spatial correspondence to start.
