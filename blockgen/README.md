# BlockGen — server run kit

Scripts that replace `data_processing.ipynb` and `train_vae.ipynb` on the GPU server (NVIDIA A40,
driver 550.90.07; Python 3.11, PyTorch 2.14.1 + TorchVision 0.29.1 built for CUDA 12.6). One command downloads the data, checks the midterm
checkpoint, runs the future-direction experiments, and writes `REPORT.md` + `results_bundle.tar.gz`.

## Server layout

Upload the **contents** of this folder into a project folder on the server (`~/vast/joshua/ECE285` below), copy
`vae_last.pt` next to them, and build the venv there:

```
~/vast/joshua/ECE285/
├── .venv/                 (uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt)
├── vae_last.pt            (the midterm checkpoint from train_vae.ipynb)
├── README.md  run_pipeline.sh  requirements.txt
├── configs/   baseline.json  midterm_original.json  experiments.json
└── blockgen/  (the Python package)
```

From the repo root on your laptop:

```bash
rsync -av --exclude __pycache__ --exclude .gitignore --exclude .DS_Store blockgen/ USER@SERVER:~/vast/joshua/ECE285/
```

No `--delete`: that would remove `.venv`, `vae_last.pt` and results on the server. Created later on the server:
`data/`, `runs/`, `logs/`, `REPORT.md`, `results_bundle.tar.gz`.

## Run

```bash
ssh USER@SERVER
tmux new -s blockgen
cd ~/vast/joshua/ECE285 && ./run_pipeline.sh
```

| Stage | What happens | Output |
|---|---|---|
| `env` | installs anything missing from `requirements.txt` into `.venv`, checks the GPU / its kernels / a training step, and that `vae_last.pt` loads | `logs/check_env.log` |
| `data` | downloads Dream-Cubed Human at the pinned revision (~1.7 GB, one file at a time), filters, dedupes, splits, compares with Table 1 | `data/processed/`, `logs/prepare_data.log` |
| `original` | **the midterm checkpoint**: data checks, recomputes the logged validation metrics with this code (must match), midterm Figures 1–4, then the full evaluation | `runs/midterm_original/` |
| `experiments` | trains + evaluates every run in `configs/experiments.json`, `JOBS` (default 3) at a time on the GPU | `runs/<name>/`, `logs/<name>.{train,eval}.log` |
| `report` (always last) | every number as text tables + figure paths | `REPORT.md`, `results_bundle.tar.gz` |

`./run_pipeline.sh original` (etc.) runs one stage. Everything resumes, so after an interruption just run it
again. `JOBS=2 ./run_pipeline.sh experiments` changes parallelism; `ONLY=baseline,vampprior` limits the runs.
A failing run does not stop the others; failures and log tails appear in `REPORT.md` section 10.

**Send back `results_bundle.tar.gz`** (REPORT.md + all figures + JSON, no checkpoints or data, a few MB):

```bash
scp USER@SERVER:~/vast/joshua/ECE285/results_bundle.tar.gz .
```

`REPORT.md` alone has every number; the figures in the bundle are referenced by path from it.

## The experiments (`configs/experiments.json`)

One change from the midterm setup per run, all 10 epochs unless noted:

| Run | Change | Midterm "future direction" |
|---|---|---|
| `baseline` | none (retrained with this code) | reference for every other run |
| `no_class_weights` | plain cross-entropy | ablation: class weights |
| `no_kl_warmup` | β = 1 from step 0 | ablation: KL warm-up |
| `no_free_bits` | λ = 0 | ablation: free bits |
| `air_weight_0.25` | weights ∝ p^-0.25 instead of p^-0.5 | less down-weighting of air |
| `air_weight_0.25_30ep` | same, 30 epochs | … and training longer |
| `factorized_decoder` | occupancy (BCE) + block type (CE on filled voxels) | predict filled voxels and block types separately |
| `latent_grid_4` | 4×4×4 grid of 4-dim latents (256 dims, like the baseline; 1.5M parameters vs 7.1M) | small 3D grid of latents |
| `vampprior` | VampPrior, 64 learned pseudo-inputs | learned prior |

Spherical interpolation, more interpolation pairs, the linear probe, UMAP, floating-block counts against a
naive voxel blend, and render-based FID / precision / recall are part of the evaluation of every run.

Weighted reconstruction losses differ between variants, so compare runs on the unweighted `nll` and `-ELBO`
(nats per chunk), which every evaluation reports.

## Notes

- The script uses `.venv` in the project folder (or `VENV=/path/to/venv ./run_pipeline.sh`) and prints which Python and
  torch it loaded. Before `original`/`experiments` it runs one kernel on the GPU and stops if that fails
  (`logs/gpu_check.log`), e.g. when a torch built for a different GPU or CUDA version gets picked up.

- Midterm checkpoint: loaded with `torch.load(weights_only=True)`. If that refuses the file, rerun the stage
  as `python -m blockgen.reproduce_midterm --config configs/midterm_original.json --trust-checkpoint` (and the
  same flag for `evaluate`), only because it is your own file.
- The rebuilt data is byte-identical to the notebook's pipeline (tested on synthetic files). The `original`
  stage confirms it on the real data: the recomputed validation metrics only match if data, vocabulary, model
  and metric code all match the run that produced `vae_last.pt`.
- FID uses a voxel renderer with one fixed colour per block class (no textures in the data) and torchvision's
  ImageNet InceptionV3 (downloads ~100 MB to `~/.cache/torch` on first use). Good for comparing runs here; not
  comparable with published FIDs.
- Differences from the notebooks (none change the method): validation again logs `acc`, `occ_iou`, `kl`, `loss`
  (the midterm log had them; the final notebook had dropped them) plus `nll`; data order and augmentation use
  per-epoch seeded generators; the next part files are decompressed in a background thread.
- Single modules can be run by hand, e.g. `python -m blockgen.experiments --list`,
  `python -m blockgen.train --set name=test --set num_epochs=1`, `python -m blockgen.report`.
