# Paper examples and server smoke runs

| Result | Workflow |
| --- | --- |
| Fig. 4 / Supplementary Table S6 | [6ZBH Resampled and Fine-tuning](fig4/README.md). Fine-tuning uses an AdamW diffusion-weight learning rate of `1e-5`. |
| Supplementary Fig. S1 / Table S7 | [7U8P J958](large_complexes/README.md). Each refinement mode uses seven GPUs and its own placed components. |
| Contextual feature preparation for 7U8P | [Anthropic Big adapter](big/README.md). The kit is pinned to `f4f62fa6592ae4938d49b1757bea0cfeff9f468e`. |

For Contextual refinement, Big processes the full assembly and exports the pair
blocks selected by the component partition. CoCoFold2 converts the blocks into
local caches, decodes starting structures and refines the placed components
against the particle data. Independent refinement starts from separately
prepared component caches. The case guides specify the chain maps, required
placement inputs and historical refinement settings.

Use the CoCoFold2 environment pinned in [installation](../docs/installation.md)
for refinement and cache conversion. The optional Big stage uses its own
environment as described in the adapter guide. Obtain the particle subsets,
placed models, model weights and MSA inputs identified by the case guides
separately. The checked-in recipes contain code and configuration. The case
guides give the individual preflight commands.

## Short server acceptance

1. Run the 6ZBH Resampled and Fine-tuning commands with `--smoke` on one GPU
   per run. Each uses 32 real particles and performs one optimizer update.
   Check `model_1.cif` and the run records. The resolved settings should show
   latent-bias optimization with resampling, and diffusion-weight optimization
   with fixed noise and a learning rate of `1e-5`, respectively.
2. To check the 7U8P Big exporter, use `BIG_STEPS=5` with the full assembly on
   eight GPUs. Convert and decode the seven resulting caches on one GPU,
   then use the 7U8P Contextual launcher with `--smoke` on seven GPUs. Verify
   export, cache and decode completion, one update on each rank, and
   `refinement/model_merged_1.cif`. Archived shards can be used for a check
   that starts at conversion. Archived contextual caches can be used for a
   check that starts at refinement.

These runs use a shorter budget for software acceptance. The paper recipes
use the full particle subsets and ten refinement epochs. To check the scripts
and package contents in the CPU test environment, run:

```bash
python tests/run_public_tests.py --groups reproduction b9 --output results/reproduction_check
```
