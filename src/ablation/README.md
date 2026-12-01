# Single-GPU ablations

The [6ZBH example](../../reproduce/fig4/README.md) shows how to run both
controls on the same particle subset. It sets the Fine-tuning diffusion-weight
learning rate to `1e-5`.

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
  --projection-frame fixed --projection-origin X Y Z --decode-mode legacy
```

For Fine-tuning, use `train_finetune.py` and set `--lr-diffusion` to the desired
AdamW learning rate. The direct entry point defaults to `1e-4`. Use `1e-5` to
run with the 6ZBH example setting. Pass `--transR` when required by the
validated particle-pose convention. Supply the projection origin in Å in the
same coordinate frame as the placed CIF. The direct entry points use the legacy
renderer and GMM width initialization, 10 epochs, batch size 32, and microbatch
size 12 by default.

**Resampled** (Random) freezes the diffusion weights, trains an additive latent
bias and the GMM, and uses fresh diffusion noise at each decode. Its diffusion
random number stream advances from the supplied seed. **Fine-tuning** trains
diffusion weights and the GMM with fixed diffusion noise. Both fit each decoded
structure to the placed CIF using a global Kabsch transform. Start each run
from an initial cache and use `--check-inputs` to validate the inputs before
allocating the model. Saved checkpoints and structures capture the post-update
state. Random exports preserve the advancing training RNG stream.
