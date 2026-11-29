# Single-GPU ablations

Use the [Figure 4 recipes](../../reproduce/fig4/README.md) for the recorded
settings. These explicitly pass the paper's `--lr-diffusion 0.00001`.

These entry points use the current CoCoFold2 input validation, diffusion sampler,
Gaussian renderer, checkpoint writer, and structure exporter. Run them with the
same STAR, placed CIF, diffusion cache, particle-root, geometry, and GMM options
as `src/train.py`:

```bash
python src/ablation/train_random.py --star_data_dir INPUT.star \
  --mrc_data_dir PARTICLE_ROOT --cif_path PLACED.cif \
  --diffusion_data_dir INITIAL_CACHE.pth \
  --output_trained_model_dir OUTPUT_PREFIX \
  --boxsize BOX --apix APIX --map_resolution CUTOFF \
  --projection-frame fixed --projection-origin X Y Z
```

Substitute `train_finetune.py` for the Fine-tuning ablation. Pass `--transR`
only for datasets whose particle-pose convention needs it. Defaults remain the
historical legacy renderer, legacy GMM width, 10 epochs, batch size 32, and
mini-batch size 12. Use `--projection-frame fixed` and a measured
`--projection-origin` to opt into the corrected fixed-frame projection.

**Random** freezes the diffusion weights, trains an additive latent bias and
the GMM, and samples fresh diffusion stochasticity on every call. `--seed` is
applied once at the beginning of the run; it never reseeds individual Random
samples. **Fine-tuning** trains diffusion weights and the GMM with fixed
diffusion stochasticity; it does not train a latent bias. Both fit a new rigid
Kabsch transform to the supplied placed CIF for every decoded structure.
The FRC objective, mini-batch reduction, GMM regularization, and AdamW learning
rates follow the original scripts. Fine-tuning uses `--lr-diffusion 0.0001` by
default. Half-map weighting, block alignment, and training resume are not
supported by these two entry points. Saved checkpoints and structures are
post-update snapshots; Random export snapshots preserve the advancing training
RNG stream. `--check-inputs` can be used before allocating the model.
