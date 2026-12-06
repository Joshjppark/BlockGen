"""Step 3: train the VAE (a script version of train_vae.ipynb).

    python -m blockgen.train                                   # configs/baseline.json -> runs/baseline/
    python -m blockgen.train --set name=long --set num_epochs=30
    python -m blockgen.train --fresh                           # ignore an existing checkpoint

Resumes from runs/<name>/ckpt_last.pt at the next epoch boundary. Writes config.json, history.json (train entries
every log_every steps, val metrics every epoch), ckpt_last.pt and, optionally, model_epochXX.pt.

Differences from the notebook (none change the method): the data order and augmentation use per-epoch seeded
generators (so a resumed run continues exactly), the next group of part files is decompressed in a background
thread, and the per-epoch validation computes the metrics the midterm log printed (acc, occ_iou, kl, loss).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time

import numpy as np
import torch
from tqdm.auto import tqdm

from .config import add_config_args, load_config
from .data import approx_num_batches, augment, iterate_batches, load_info
from .losses import kl_warmup, make_weights, vae_objective
from .metrics import evaluate_recon
from .model import build_model, num_params
from .utils import atomic_torch_save, autocast, get_device, seed_all, write_json


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--fresh", action="store_true", help="start over even if runs/<name>/ckpt_last.pt exists")
    ap.add_argument("--allow-cpu", action="store_true", help="smoke tests only")
    ap.add_argument("--allow-config-change", action="store_true",
                    help="resume although config.json differs from the current config")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    if cfg.checkpoint:
        raise SystemExit(f"{args.config} sets checkpoint={cfg.checkpoint!r}: it describes a fixed, already-trained "
                         "model and is for reproduce_midterm / evaluate only. Train with configs/baseline.json.")
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "ckpt_last.pt"

    seed_all(cfg.seed)
    device = get_device(args.allow_cpu)
    torch.backends.cudnn.benchmark = cfg.cudnn_benchmark
    info = load_info(cfg.data_path)
    num_classes = info["num_classes"]

    model = build_model(cfg, num_classes).to(device)
    weights = make_weights(info, cfg, device)
    jw = weights["joint"]
    print(f"device {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}) | "
          f"classes {num_classes} | splits {info['splits']} | parameters {num_params(model) / 1e6:.2f}M | "
          f"latent {model.latent_dim} | decoder {model.decoder_type} | prior {model.prior}")
    print(f"class weights: air {jw[0].item():.2f}, range {jw.min().item():.2f} - {jw.max().item():.2f}")
    if model.prior == "vamp" and cfg.free_bits > 0:
        print("note: free_bits is ignored with the VampPrior (no per-dimension KL)")

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    use_scaler = device.type == "cuda" and cfg.amp_dtype == "float16"
    scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)
    history = {"train": [], "val": []}
    start_epoch, step = 0, 0

    if ckpt_path.exists() and not args.fresh:
        saved_cfg = json.loads((run_dir / "config.json").read_text())
        if saved_cfg != cfg.to_dict() and not args.allow_config_change:
            diff = {k: (saved_cfg.get(k), v) for k, v in cfg.to_dict().items() if saved_cfg.get(k) != v}
            raise SystemExit(f"config differs from the saved run {diff}; use --fresh, a new name, or --allow-config-change")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        torch.set_rng_state(ckpt["torch_rng"].cpu())
        if device.type == "cuda" and "cuda_rng" in ckpt:
            torch.cuda.set_rng_state(ckpt["cuda_rng"].cpu())
        history, start_epoch, step = ckpt["history"], ckpt["epoch"] + 1, ckpt["step"]
        print(f"resumed {run_dir.name} after epoch {ckpt['epoch']} (step {step})")
    write_json(run_dir / "config.json", cfg.to_dict())

    if start_epoch >= cfg.num_epochs:
        print(f"already trained for {cfg.num_epochs} epochs; nothing to do")
        return 0

    per_epoch = approx_num_batches(info, "train", cfg.batch_size, cfg.mix)
    if cfg.max_steps_per_epoch:
        per_epoch = min(per_epoch, cfg.max_steps_per_epoch)
    interactive = sys.stderr.isatty()
    nonfinite = 0
    t_start = time.time()

    for epoch in range(start_epoch, cfg.num_epochs):
        model.train()
        loader_rng = np.random.default_rng([cfg.seed, epoch])
        aug_rng = random.Random(cfg.seed * 100_003 + epoch)
        t_epoch, step0 = time.time(), step
        batches = iterate_batches(cfg.data_path, "train", cfg.batch_size, shuffle=True, rng=loader_rng, mix=cfg.mix,
                                  max_batches=cfg.max_steps_per_epoch)
        for x, _ in tqdm(batches, total=per_epoch, desc=f"epoch {epoch}", disable=not interactive):
            x = x.to(device, non_blocking=True).long()
            if cfg.augment:
                x = augment(x, aug_rng)
            beta = kl_warmup(step, cfg.max_beta, cfg.warmup_steps)
            with autocast(device, cfg.amp_dtype):
                out, mu, log_var, z = model(x)
            loss, recon, kl = vae_objective(model, out, x, mu, log_var, z, beta, cfg.free_bits, weights)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            step += 1

            if not torch.isfinite(loss):
                nonfinite += 1
                if nonfinite > 200:
                    raise SystemExit(f"loss non-finite for {nonfinite} steps (step {step}); stopping")
            else:
                nonfinite = 0
            if step % cfg.log_every == 0:
                history["train"].append({"step": step, "loss": loss.item(), "recon": recon.item(), "kl": kl.item(),
                                         "beta": beta})
            if step % cfg.print_every == 0:
                done = step - step0
                rate = done / (time.time() - t_epoch)
                left = (per_epoch - done + (cfg.num_epochs - epoch - 1) * per_epoch) / max(rate, 1e-9)
                print(f"epoch {epoch} step {step} | loss {loss.item():.0f} recon {recon.item():.0f} "
                      f"kl {kl.item():.0f} beta {beta:.3f} | {rate:.1f} it/s, ~{left / 60:.0f} min left", flush=True)

        val, _, _ = evaluate_recon(model, cfg, "val", weights, device)
        val.update(epoch=epoch, step=step, minutes=round((time.time() - t_epoch) / 60, 2))
        history["val"].append(val)
        print("val", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in val.items()}), flush=True)

        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                 "history": history, "epoch": epoch, "step": step, "config": cfg.to_dict(),
                 "torch_rng": torch.get_rng_state()}
        if device.type == "cuda":
            state["cuda_rng"] = torch.cuda.get_rng_state()
        atomic_torch_save(state, ckpt_path)
        if cfg.save_epoch_weights:
            atomic_torch_save({"model": model.state_dict(), "epoch": epoch, "step": step},
                              run_dir / f"model_epoch{epoch:02d}.pt")
        write_json(run_dir / "history.json", history)

    print(f"done: {step} steps in {(time.time() - t_start) / 60:.1f} min -> {ckpt_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
