# Data requirements for particle-guided CoCoFold2

This document describes the inputs consumed by the current particle-guided release. CoCoFold2 assumes that standard upstream cryo-EM processing has already produced particle orientations, translations and CTF estimates.

## Required inputs

### 1. Protenix input JSON

For inference with `src/inference.py`, supply a Protenix 1.0.2 JSON with the protein sequence and any MSA/template inputs required by that pipeline.

#### Prepare MSAs from FASTA

If your Protenix JSON and alignment files are ready, pass the JSON directly
to `src/inference.py --input_json_path`. Keep the original alignments when
reproducing an earlier run. New searches may return different hits and
pairings. If you change the MSAs, regenerate the initial structure and
prediction caches together.

For a new target, `tools/prepare_msa.py` prepares multiple sequence alignments
(MSAs) for local Protenix-v1 prediction. It uses the Python 3.11 standard
library. Run it from the repository root with one protein FASTA record per
chain in assembly order. A header such as `>A count=2` specifies two
consecutive copies.

**Check the input locally first.** The tool defaults to a public ColabFold
search if you omit both source options. The following preview makes no network
requests and writes no files. Its output includes the sequences.

```bash
python tools/prepare_msa.py --fasta input.fasta --name target --output msa --plan-only
```

Choose **one** of the two options below and use a new output directory.

##### Reuse local alignments offline

```bash
python tools/prepare_msa.py --fasta input.fasta --name target --output msa --existing-msa-json archive/input.json
```

Supply a single target with only `proteinChain` entries and local A3M files.
The tool checks the chain order and copy counts against the FASTA after
expanding repeated chains. It resolves relative MSA paths from the source
JSON's directory and checks each A3M query. Inline alignments are unsupported.
For distinct sequences, a missing pairing file produces a warning. Review it
before using an intentionally unpaired input. Keep the original A3M files in
place because the new JSON references them directly.

##### Search ColabFold online

Use this option only for a small number of sequences you can share publicly.
The tool sends sequences with generated IDs to the
[ColabFold service](https://api.colabfold.com) and omits FASTA headers.
Use one client at a time and follow the
[ColabFold usage guidance](https://github.com/sokrypton/ColabFold#faq).
Use local alignments for confidential sequences or large batches.

```bash
python tools/prepare_msa.py --fasta input.fasta --name target --output msa --backend colabfold
```

The tool searches once per distinct sequence and stores `non_pairing.a3m`
and `pairing.a3m` in numbered directories (`msa/0/`, `msa/1/`, ...).
With one distinct sequence, the pairing file contains only the query.
With multiple distinct sequences, the tool also requests paired alignments
and stops if the service returns no usable cross-chain pair.

##### Use the prepared JSON

After a successful run, use the path printed as `MSA_READY_JSON`. Pass
`--input_json_path msa/input_ready.json` to [Stage C of the inference tutorial](particle_tutorial_6zbh.md)
with the remaining arguments for your target. Review `msa/msa_summary.json`
for warnings and file locations. If preparation fails, retry in a fresh
directory. The intermediate `input.json` can exist even after a failed search.

`input_ready.json` uses absolute paths. To move an online search to another
machine, copy the entire `msa/` directory and the FASTA. Rebuild local paths
offline on the destination machine and keep the copied A3M files in place.

```bash
python tools/prepare_msa.py --fasta input.fasta --name target --output msa_local --existing-msa-json moved/msa/input_portable.json
```

Use `msa_local/input_ready.json` on that machine. Only the online search
writes `input_portable.json`.

To test the tool offline with synthetic inputs, run
`python -B tests/public/test_prepare_msa.py`.

### 2. Protein sequence and Protenix resources

Provide all sequence, MSA and template resources referenced by the input JSON. Protenix model parameters are not distributed by CoCoFold2.

### 3. RELION-format STAR metadata

`ParticleDataset` supports two layouts:

- pre-RELION-3.1-style STAR metadata represented as one `images`-like table;
- RELION 3.1+ STAR metadata containing `optics` and `particles` blocks.

#### Pre-RELION-3.1 required columns

```text
rlnOriginX
rlnOriginY
rlnAngleRot
rlnAngleTilt
rlnAnglePsi
rlnVoltage
rlnDefocusU
rlnDefocusV
rlnDefocusAngle
rlnSphericalAberration
rlnAmplitudeContrast
rlnImageName
```

For this layout, the pixel size is supplied to CoCoFold2 through `--apix`.

#### RELION 3.1+ required optics columns

```text
rlnVoltage
rlnImagePixelSize
rlnSphericalAberration
rlnAmplitudeContrast
rlnOpticsGroup
```

#### RELION 3.1+ required particle columns

```text
rlnOriginXAngst
rlnOriginYAngst
rlnAngleRot
rlnAngleTilt
rlnAnglePsi
rlnDefocusU
rlnDefocusV
rlnDefocusAngle
rlnOpticsGroup
rlnImageName
```

Across the workflow, the important STAR fields include:

```text
rlnVoltage
rlnImagePixelSize
rlnSphericalAberration
rlnAmplitudeContrast
rlnOpticsGroup
rlnOriginXAngst
rlnOriginYAngst
rlnAngleRot
rlnAngleTilt
rlnAnglePsi
rlnDefocusU
rlnDefocusV
rlnDefocusAngle
rlnImageName
```

`rlnPhaseShift` and `rlnRandomSubset` are optional. If `rlnRandomSubset` is absent, all particles are assigned to subset 1 internally.

### 4. MRC/MRCS particle stack

Each `rlnImageName` entry uses a one-based `index@path/to/stack.mrcs` reference.
Absolute paths are used directly. Relative paths resolve against
`--mrc_data_dir` when supplied, otherwise against the STAR file's directory.
No trailing slash is required. Prefer a documented relative layout for portability.
The input preflight checks referenced stacks, image indices and header shape.
Pixel finiteness is checked when each particle is read; preflight is not a full
scan of every pixel in every stack.

### 5. Particle poses and translations

CoCoFold2 reads Euler angles and particle origins from the STAR file. The workflow does not optimize these quantities. Use `--transR` only when required by the orientation convention of the upstream processing workflow.

### 6. CTF parameters

Voltage, defocus values, defocus angle, spherical aberration, amplitude contrast and optional phase shift are read from STAR metadata and used to construct particle-specific CTFs. CoCoFold2 does not re-estimate CTF parameters.

### 7. Pixel size and box size

- `--boxsize` must match the particle images.
- For pre-RELION-3.1 metadata, `--apix` supplies the pixel size.
- For RELION 3.1+ metadata, `ParticleDataset` reads `rlnImagePixelSize` from the optics table; the command-line `--apix` is also used by the frequency-domain loss setup and should be consistent with the data.

### 8. Initial Protenix structure and topology

`get_pdb.py` can reconstruct topology from compatible cache features without a template. If `--cif_path` is supplied, its atom identities and topology must correspond to the generated coordinate tensor; use the matching Protenix-generated CIF/PDB. Do not substitute a deposited reference structure as this topology template.

### 9. Rigidly fitted initial model

Before refinement, the initial Protenix model must be rigidly placed once into the coordinate frame defined by the particle poses or reconstructed density. This fitted model is supplied to `train.py --cif_path` and is used as the optimization-frame topology and placement reference.

New runs use fixed-frame projection. Record the 3D map/CIF reference point in
Angstrom and pass it as `--projection-origin X_A Y_A Z_A`; the trainer cannot
infer it safely from a STAR file alone. Confirm the reconstructed map's origin,
starts, axis order, voxel size and box size before selecting the point. See
[choosing the projection origin](parameter_guide.md#choosing-the-projection-origin)
for the zero-origin-box-center and centered-molmap examples. Multi-GPU
component references must all use this same physical frame.

For an independent comparison with a deposited structure, fit the prediction
to the experimental map and reserve the deposited model for evaluation.

### 10. Cached diffusion tensor file

`inference.py --output_model_dir` writes a cache such as:

```text
params/6zbh_diffusion_data.pth
```

It contains the frozen diffusion-module state, conditional representations, cached `pair_z` or `z_trunk`, atom-level caches, noise schedule, configuration and initial prediction dictionary required for iterative refinement.

For **Big Contextual** export, prepare a full-assembly protein-only JSON with
local, precomputed A3M files, a case definition assigning chains to groups,
and one compatible independent diffusion cache per group. After conversion,
refinement takes each group's contextual cache and its decoded CIF placed in
the common experimental frame. See the [7U8P input checklist](../reproduce/large_complexes/README.md#inputs)
and [Big export instructions](../reproduce/big/README.md).
