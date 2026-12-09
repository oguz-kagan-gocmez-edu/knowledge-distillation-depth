#!/usr/bin/env python3
"""
Fine-tune the teacher on the few labeled images, then cache its depth for the students.

Question: instead of a frozen teacher that only gives relative depth, what if the teacher is first
fine-tuned to metric depth on the same few labeled images? This gives two things to compare with
the main results:

  1. the fine-tuned teacher on its own (a big model, 24.8M parameters, trained on the labels);
  2. a student distilled from it (scripts/fewlabel_v2.py --teacher-file NAME), either with the usual
     scale-and-shift free teacher loss (better shape only) or with --teacher-metric (the teacher
     also sets the scale).

Steps:
  - Depth Anything V2 Small gets a metric head (sigmoid x 10 m) and is trained with the SILog loss
    on the first N labeled pool images (the same images the students use), at --input-size.
  - The checkpoint with the lowest validation AbsRel is kept (validation = held-out rooms, the same
    1,000 images as the students, scored at 256x192). The test set is never used.
  - Its depth for every pool and validation image is written into the pool cache as
    disp_<NAME>.npy (meters), next to Depth Anything's own output.

Run from the repository root (Colab, GPU):
  python scripts/finetune_teacher.py --data data/nyu_data.zip --pool -1 --labeled 1%
  python scripts/fewlabel_v2.py --data data/nyu_data.zip --pool -1 --labeled 1% \\
      --recipes semi_edge --steps 24000 --eval-every 1000 \\
      --teacher-file ft-small-lab462 --teacher-metric
Smoke test on synthetic data (tiny random model, no download):
  python scripts/finetune_teacher.py --data dummy --pool 32 --n-val 16 --labeled 8 --steps 6
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import kd_depth.core as fz  # noqa: E402
from kd_depth.core import MAX_D, MIN_D, H, W  # noqa: E402
from kd_depth.runinfo import run_info  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_fewlabel():
    spec = importlib.util.spec_from_file_location("fewlabel_v2", ROOT / "scripts" / "fewlabel_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_model(size, dummy):
    """Depth Anything V2 with a metric head: sigmoid x 10 m. Only the last 1x1 conv of the head is
    new; it starts near 2.5 m everywhere, so the sigmoid is not saturated at the start."""
    from transformers import (
        AutoModelForDepthEstimation,
        DepthAnythingConfig,
        DepthAnythingForDepthEstimation,
        Dinov2Config,
    )

    if dummy:                                       # tiny random model for tests, no download
        bb = Dinov2Config(hidden_size=32, num_hidden_layers=4, num_attention_heads=2, intermediate_size=64,
                          patch_size=14, image_size=126, reshape_hidden_states=False,
                          out_features=["stage1", "stage2", "stage3", "stage4"])
        cfg = DepthAnythingConfig(backbone_config=bb, reassemble_hidden_size=32,
                                  neck_hidden_sizes=[16, 16, 32, 32], fusion_hidden_size=16,
                                  head_hidden_size=8, depth_estimation_type="metric", max_depth=int(MAX_D))
        model = DepthAnythingForDepthEstimation(cfg)
    else:
        model = AutoModelForDepthEstimation.from_pretrained(
            fz.DepthAnythingTeacher.IDS[size], depth_estimation_type="metric", max_depth=int(MAX_D))
    conv = model.head.conv3
    torch.nn.init.normal_(conv.weight, std=1e-3)
    torch.nn.init.constant_(conv.bias, float(np.log(0.25 / 0.75)))    # sigmoid -> 0.25 x 10 m
    return model


def to_input(pils, size):
    """PIL images -> uint8 array (N, h, w, 3) at the model's input size."""
    h, w = size
    return np.stack([np.asarray(p.resize((w, h), Image.BICUBIC)) for p in pils])


def normalize(x_uint8, device):
    x = torch.from_numpy(x_uint8).permute(0, 3, 1, 2).float().div(255)
    return ((x - MEAN) / STD).to(device)


class FineTunedTeacher:
    """The fine-tuned model as a teacher for kd_depth.poolcache: depth in meters at 256x192."""

    def __init__(self, model, size, device, name):
        self.model, self.size, self.device, self.name = model.eval(), size, device, name
        self.params = sum(p.numel() for p in model.parameters())

    @torch.no_grad()
    def __call__(self, pils, affinity=False):
        if affinity:
            raise ValueError("a fine-tuned teacher has no cached region affinity")
        return predict(self.model, to_input(pils, self.size), self.device)


@torch.no_grad()
def predict(model, x_uint8, device, bs=16):
    """Depth in meters at 256x192 for images already at the model's input size."""
    model.eval()
    out = []
    for i in range(0, len(x_uint8), bs):
        with autocast(device):
            d = model(pixel_values=normalize(x_uint8[i:i + bs], device)).predicted_depth
        d = F.interpolate(d.float().unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False)
        out.append(d[:, 0].clamp(MIN_D, MAX_D).cpu().numpy())
    return np.concatenate(out)


def autocast(device):
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16)


# above this many bytes the labeled images go to files on disk instead of memory: with all NYU labels
# (46,248 images at 392x518) they take ~47 GB, more than a Colab machine has
MAX_IN_MEMORY = 8e9


def images_bytes(n, size):
    """Bytes of n labeled images and their depth at the input size (uint8 RGB + float16 depth)."""
    return n * size[0] * size[1] * (3 + 2)


def load_images(src, positions, size, small=True, store=None):
    """Images at the input size, depth at the input size (for training) and, with small=True, at
    256x192 (for scoring; None otherwise), for the given positions of a source, in that order.
    With store (a folder), the arrays are .npy files there, read from disk as needed."""
    order = [int(i) for i in positions]
    slot, last = {p: j for j, p in enumerate(order)}, max(order)
    h, w = size

    def array(name, shape, dtype):
        if store is None:
            return np.empty(shape, dtype)
        Path(store).mkdir(parents=True, exist_ok=True)
        return np.lib.format.open_memmap(Path(store) / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)

    n = len(order)
    rgbs = array("rgb", (n, h, w, 3), np.uint8)
    depths = array("depth", (n, h, w), np.float16)
    smalls = np.empty((n, H, W), np.float32) if small else None
    found, t0 = 0, time.perf_counter()
    for i, (im, dep) in enumerate(src()):
        j = slot.get(i)
        if j is not None:
            rgbs[j] = to_input([im], size)[0]
            depths[j] = np.asarray(Image.fromarray(dep).resize((w, h), Image.NEAREST), np.float16)
            if small:
                smalls[j] = np.asarray(Image.fromarray(dep).resize((W, H), Image.NEAREST), np.float32)
            found += 1
            if found % 5000 == 0:
                print(f"    {found}/{n} images ({time.perf_counter() - t0:.0f}s)", flush=True)
        if i >= last:
            break
    if found != n:
        raise SystemExit(f"expected {n} images, found {found}")
    return rgbs, depths, smalls


def train(model, lab, val, args, device, ckpt):
    """SILog on the labeled images; keeps the weights with the lowest validation AbsRel."""
    x_lab, d_lab, _ = lab
    x_val, _, d_val = val
    torch.manual_seed(args.train_seed)
    gen = torch.Generator().manual_seed(args.train_seed)
    model.to(device)
    enc = [p for n, p in model.named_parameters() if n.startswith("backbone.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    lrs = [args.lr * args.enc_lr, args.lr]
    opt = torch.optim.AdamW([{"params": enc, "lr": lrs[0]}, {"params": rest, "lr": lrs[1]}],
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lrs, total_steps=args.steps,
                                                pct_start=max(0.1, 3 / args.steps))
    best, best_state, hist, losses = None, None, [], []
    n, t0 = len(x_lab), time.perf_counter()
    for step in range(1, args.steps + 1):
        model.train()
        idx = torch.randint(0, n, (args.batch_size,), generator=gen).numpy()
        x = normalize(x_lab[idx], device)
        d = torch.from_numpy(d_lab[idx].astype(np.float32)).to(device)
        flip = (torch.rand(len(idx), generator=gen) < 0.5).to(device)
        x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
        d = torch.where(flip.view(-1, 1, 1), d.flip(-1), d)
        with autocast(device):
            pred = model(pixel_values=x).predicted_depth
        pred = pred.float().clamp(min=MIN_D)
        mask = (d > MIN_D) & (d < MAX_D)
        loss = fz.silog_loss(pred, d, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if step == 50:
            print(f"    ~{(time.perf_counter() - t0) / 50 * args.steps / 60:.0f} min of training")
        if step % args.eval_every == 0 or step == args.steps:
            p = predict(model, x_val, device)
            m = fz.depth_metrics(p, d_val)
            m["step"], m["train_silog"] = step, float(np.mean(losses[-args.eval_every:]))
            hist.append(m)
            if best is None or m["AbsRel"] < best["AbsRel"]:
                best = dict(m)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"    step {step:>5}  train SILog {m['train_silog']:.3f}  | val AbsRel {m['AbsRel']:.3f}  "
                  f"RMSE {m['RMSE']:.3f}  d1 {m['delta1']:.3f}", flush=True)
    model.load_state_dict(best_state)
    seconds = time.perf_counter() - t0
    if ckpt is not None:
        tmp = ckpt.with_suffix(".tmp")
        torch.save({"signature": signature(args), "best": best, "history": hist, "seconds": seconds,
                    "state": best_state}, tmp)
        os.replace(tmp, ckpt)
    return best, hist, seconds


def signature(args):
    keys = ("data", "pool", "n_val", "val_scene_frac", "seed", "teacher", "n_lab", "label_subset",
            "input_size", "steps", "eval_every", "batch_size", "lr", "enc_lr", "weight_decay", "clip",
            "train_seed")
    return {k: getattr(args, k) for k in keys}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/nyu_data", help="DenseDepth zip/folder, or 'dummy'")
    ap.add_argument("--pool", type=int, default=-1, help="pool size as in fewlabel_v2.py; -1 = all")
    ap.add_argument("--labeled", default="1%", help="labeled images: count or percent of the pool")
    ap.add_argument("--label-subset", type=int, default=0, help="as in fewlabel_v2.py")
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--val-scene-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0, help="seed for the data split (as the students)")
    ap.add_argument("--train-seed", type=int, default=0)
    ap.add_argument("--teacher", choices=["small"], default="small",
                    help="only Small: Base and Large are non-commercial")
    ap.add_argument("--input-size", default="392x518", help="model input, height x width, multiples of 14")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5, help="learning rate of the head and decoder")
    ap.add_argument("--enc-lr", type=float, default=0.1, help="encoder learning rate as a fraction of --lr")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--teacher-batch", type=int, default=16, help="batch size when caching the depth")
    ap.add_argument("--name", default=None, help="name of the cached output (default ft-<size>-lab<N>)")
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--ckpt-dir", default="checkpoints/finetune_teacher")
    ap.add_argument("--out", default="results/finetune_teacher")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-cache-pool", action="store_true", help="train and score only, cache nothing")
    args = ap.parse_args()

    fl = load_fewlabel()
    dummy = args.data == "dummy"
    h, w = (int(v) for v in args.input_size.lower().split("x"))
    if h % 14 or w % 14:
        raise SystemExit("--input-size: height and width must be multiples of 14")
    size = (h, w)
    device = fz.pick_device(args.device)

    # the same split and pool order as fewlabel_v2.py
    src = argparse.Namespace(data=args.data, pool=args.pool, n_val=args.n_val,
                             val_scene_frac=args.val_scene_frac, seed=args.seed)
    tag, n_pool, n_val, meta, pool_src, val_src, _, _ = fl.data_sources(src)
    n_lab = fl.parse_budgets(args.labeled, n_pool)
    if len(n_lab) != 1:
        raise SystemExit("--labeled: one label budget per run")
    args.n_lab = n_lab[0]
    name = args.name or f"ft-{args.teacher}-lab{args.n_lab}" + (f"-sub{args.label_subset}"
                                                               if args.label_subset else "")
    print(f"Device: {device} | {name}: {args.n_lab} labeled of {n_pool}, validation {n_val}, "
          f"input {h}x{w}, {args.steps} steps")

    ckpt = None
    if args.ckpt_dir:
        Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
        ckpt = Path(args.ckpt_dir) / f"{name}.done.pt"
    model = build_model(args.teacher, dummy)

    print("\n[1/3] Labeled and validation images")
    lab_pos = fl.labeled_indices(args.n_lab, n_pool, args.label_subset).numpy()
    val_imgs = load_images(val_src, np.arange(n_val), size)

    print("\n[2/3] Fine-tuning")
    if ckpt is not None and ckpt.exists():
        c = torch.load(ckpt, weights_only=False, map_location="cpu")
        if c["signature"] != signature(args):
            raise SystemExit(f"{ckpt} was made with other settings; use another --ckpt-dir or --name")
        model.load_state_dict(c["state"])
        model.to(device)
        best, hist, seconds = c["best"], c["history"], c["seconds"]
        print(f"    already fine-tuned (from {ckpt.name})")
    else:
        store = None
        if images_bytes(len(lab_pos), size) > MAX_IN_MEMORY:
            store = Path(args.cache_dir) / f"tmp_{name}"
            print(f"    {len(lab_pos)} images take ~{images_bytes(len(lab_pos), size) / 1e9:.0f} GB: "
                  f"kept on disk in {store}")
        lab = load_images(pool_src, lab_pos, size, small=False, store=store)
        best, hist, seconds = train(model, lab, val_imgs, args, device, ckpt)
        del lab
        if store is not None:
            shutil.rmtree(store)
    print(f"  best: step {best['step']}, val AbsRel {best['AbsRel']:.3f}, RMSE {best['RMSE']:.3f}, "
          f"d1 {best['delta1']:.3f}")

    out = Path(args.out) / name
    out.mkdir(parents=True, exist_ok=True)
    report = {"run": run_info(), "config": vars(args) | {"device": str(device), "name": name},
              "data": meta, "best": best, "history": hist, "minutes": seconds / 60}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(f"Saved: {out / 'report.json'}")
    if args.no_cache_pool:
        return

    print(f"\n[3/3] Depth of every pool and validation image -> disp_{name}.npy in the pool cache")
    del val_imgs
    ns = argparse.Namespace(data=args.data, pool=args.pool, n_val=args.n_val,
                            val_scene_frac=args.val_scene_frac, seed=args.seed, cache_dir=args.cache_dir,
                            teacher="small", teacher_file=name, teacher_batch=args.teacher_batch,
                            no_cache=False, recipes="gt", lambda_f=0.0)
    Path(args.cache_dir).mkdir(parents=True, exist_ok=True)
    fl.build_data(ns, device, teacher_factory=lambda: FineTunedTeacher(model, size, device, name))
    print(f"\nNow train students with:  scripts/fewlabel_v2.py --teacher-file {name} "
          f"[--teacher-metric] --labeled {args.n_lab} ...")


if __name__ == "__main__":
    main()
