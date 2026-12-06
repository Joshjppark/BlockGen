"""BlockGen: a 3D convolutional VAE on 32x32x32 Minecraft chunks from Dream-Cubed Human.

Run every module from the project root on the server as ``python -m blockgen.<module>``:

- ``check_env``          verify Python / PyTorch / CUDA / GPU and the midterm checkpoint
- ``prepare_data``       download, filter, deduplicate and split the data
- ``reproduce_midterm``  midterm figures 1-4 and a pass/fail table against the midterm numbers
- ``evaluate``           linear probe, UMAP, interpolation, prior samples, render-based FID / precision / recall
- ``train``              train one VAE from a config
- ``experiments``        train + evaluate every run in configs/experiments.json (the future directions)
- ``report``             REPORT.md + results_bundle.tar.gz
"""
