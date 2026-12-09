#!/usr/bin/env python3
"""
Evaluate finished runs on the 654-image NYU Depth V2 test set (Eigen split).

Reads the .done.pt files that scripts/fewlabel_v2.py writes into --ckpt-dir. Each holds the
best-on-validation model (best_state) and the final-step model (final_state).

Protocol (the usual one for NYU): the student predicts at 256x192, the prediction is upsampled
to 640x480, and metrics are computed inside the Eigen crop on pixels with 0.001 m < depth < 10 m.
Three views of the same predictions:
  raw      metric depth as predicted (what the report uses)
  aligned  each prediction scaled by median(real) / median(predicted): structure only, no scale
  ranges   AbsRel and RMSE for near (< 3 m), middle (3-6 m) and far (> 6 m) pixels

Run from the repository root, e.g.
  python scripts/evaluate_test.py --ckpt-dir checkpoints/main_1_5 --out results/test_main_1_5
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import kd_depth.core as fz  # noqa: E402
from kd_depth.core import MAX_D, MIN_D  # noqa: E402
from kd_depth.runinfo import run_info  # noqa: E402

_spec = importlib.util.spec_from_file_location("fewlabel_v2", Path(__file__).with_name("fewlabel_v2.py"))
fl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fl)

CROP = (slice(45, 471), slice(41, 601))        # Eigen crop on 480x640
RANGES = {"near": (0.0, 3.0), "mid": (3.0, 6.0), "far": (6.0, MAX_D)}
METRICS = ("AbsRel", "RMSE", "delta1", "delta2", "delta3", "log10")


def load_test(path):
    """RGB at the student's input size (uint8) and real depth at full size inside the crop (meters)."""
    rows, read, resolve = fl.open_densedepth(path, "nyu2_test.csv")
    rgb = np.zeros((len(rows), fz.H, fz.W, 3), np.uint8)
    depth = []
    for i, (rp, dp) in enumerate(rows):
        im = Image.open(io.BytesIO(read(resolve(rp)))).convert("RGB")
        rgb[i] = np.asarray(im.resize((fz.W, fz.H), Image.BILINEAR))
        d = fz.to_meters(np.array(Image.open(io.BytesIO(read(resolve(dp))))))
        if d.shape != (480, 640):
            raise SystemExit(f"{dp}: expected 480x640 depth, got {d.shape}")
        depth.append(d[CROP].astype(np.float32))
    return rgb, np.stack(depth)


def teacher_preds(path, size, device, bs=8):
    """Depth Anything V2 on the full-size test images, each aligned to its real depth.

    The teacher predicts relative inverse depth. As for the validation reference, scale and shift
    are fitted per image to the real depth inside the crop (least squares on inverse depth), so
    this is an optimistic upper bound that no student can reach without the real depth.
    Yields (aligned depth inside the crop, real depth inside the crop) per image.
    """
    rows, read, resolve = fl.open_densedepth(path, "nyu2_test.csv")
    teacher = fz.DepthAnythingTeacher(size, device)
    for i in range(0, len(rows), bs):
        pils, gts = [], []
        for rp, dp in rows[i:i + bs]:
            pils.append(Image.open(io.BytesIO(read(resolve(rp)))).convert("RGB"))
            gts.append(fz.to_meters(np.array(Image.open(io.BytesIO(read(resolve(dp))))))[CROP])
        with torch.no_grad():
            inputs = teacher.proc(images=pils, return_tensors="pt").to(device)
            disp = teacher.model(**inputs).predicted_depth.float().unsqueeze(1)
        disp = F.interpolate(disp, size=(480, 640), mode="bilinear", align_corners=False)
        for d, g in zip(disp[:, 0, CROP[0], CROP[1]].cpu().numpy(), gts):
            yield fz.align_teacher(d, g)[0], g.astype(np.float32)


def image_metrics(p, g):
    """Metrics of one image; p and g are depth maps of the same size, already cropped."""
    v = (g > MIN_D) & (g < MAX_D)
    p, g = np.clip(p[v], MIN_D, MAX_D), g[v]
    out = {}
    for name, q in (("raw", p), ("aligned", np.clip(p * np.median(g) / np.median(p), MIN_D, MAX_D))):
        ratio = np.maximum(q / g, g / q)
        out[name] = {"AbsRel": np.mean(np.abs(q - g) / g), "RMSE": np.sqrt(np.mean((q - g) ** 2)),
                     "delta1": np.mean(ratio < 1.25), "delta2": np.mean(ratio < 1.25 ** 2),
                     "delta3": np.mean(ratio < 1.25 ** 3),
                     "log10": np.mean(np.abs(np.log10(q) - np.log10(g)))}
    for name, (lo, hi) in RANGES.items():
        m = (g >= lo) & (g < hi)
        if m.any():
            out[name] = {"AbsRel": np.mean(np.abs(p[m] - g[m]) / g[m]),
                         "RMSE": np.sqrt(np.mean((p[m] - g[m]) ** 2)), "pixels": int(m.sum())}
    return out


@torch.no_grad()
def evaluate(model, rgb, depth, device, bs=16, flip=False):
    """Per-image metrics averaged over the test set (ranges: over images that have such pixels).
    flip=True averages each prediction with that of the mirror image (test-time flip)."""
    model.eval()
    acc = {}
    for i in range(0, len(rgb), bs):
        x = torch.from_numpy(np.array(rgb[i:i + bs])).permute(0, 3, 1, 2).float().div(255).to(device)
        pred = model(x).float()
        if flip:
            pred = (pred + model(x.flip(-1)).float().flip(-1)) / 2
        pred = pred.unsqueeze(1)
        pred = F.interpolate(pred, size=(480, 640), mode="bilinear", align_corners=False)
        pred = pred[:, 0, CROP[0], CROP[1]].cpu().numpy()
        for p, g in zip(pred, depth[i:i + bs]):
            for view, ms in image_metrics(p, g).items():
                for k, v in ms.items():
                    acc.setdefault(view, {}).setdefault(k, []).append(float(v))
    return {view: {k: (float(np.sum(v)) if k == "pixels" else float(np.mean(v))) for k, v in ms.items()}
            for view, ms in acc.items()}


def run_group(r):
    """Run folder (e.g. fix_1_short) of a checkpoint; settings like --aug are only told apart by it."""
    return r.get("group") or Path(r["file"]).parent.name


def summarize(runs):
    """Mean +- std over seeds for each run folder and setting; prints the table and returns it."""
    groups = {}
    for r in runs:
        key = (run_group(r), r["student"], r["steps"], r["teacher_decay"], r["n_lab"], r["recipe"],
               r["model"])
        groups.setdefault(key, []).append(r)
    summary = []
    line = "-" * 120
    print(f"\n{line}\nTEST SET (654 images, Eigen crop, cap 10 m); mean ± std over seeds\n{line}")
    print(f"{'group':<16}{'student':<8}{'steps':>7}{'labeled':>9}  {'recipe':<13}{'model':<7}{'n':>3}"
          f"{'AbsRel':>15}{'RMSE':>8}{'d1':>7}{'aligned':>9}{'far RMSE':>10}")
    for key in sorted(groups, key=lambda k: (k[1], k[2], k[4], k[0], k[6], k[5])):
        rs = groups[key]
        agg = {view: {k: [float(np.mean([r["metrics"][view][k] for r in rs])),
                          float(np.std([r["metrics"][view][k] for r in rs]))]
                      for k in rs[0]["metrics"][view] if k != "pixels"}
               for view in rs[0]["metrics"] if all(view in r["metrics"] for r in rs)}
        summary.append({"group": key[0], "student": key[1], "steps": key[2], "teacher_decay": key[3],
                        "n_lab": key[4], "recipe": key[5], "model": key[6],
                        "seeds": sorted(r["seed"] for r in rs), "metrics": agg})
        raw = agg["raw"]
        far = f"{agg['far']['RMSE'][0]:.3f}" if "far" in agg else "-"
        exp = fl.RECIPES[key[5]]["exp"] + " " + key[5]
        print(f"{key[0]:<16}{key[1]:<8}{key[2]:>7}{key[4]:>9}  {exp:<13}{key[6]:<7}{len(rs):>3}"
              f"{raw['AbsRel'][0]:>9.3f}±{raw['AbsRel'][1]:.3f}{raw['RMSE'][0]:>8.3f}"
              f"{raw['delta1'][0]:>7.3f}{agg['aligned']['AbsRel'][0]:>9.3f}{far:>10}")
    print(line)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/nyu_data", help="DenseDepth zip or folder (with nyu2_test.csv)")
    ap.add_argument("--ckpt-dir", nargs="+", help="folder(s) with .done.pt files")
    ap.add_argument("--which", default="best,final", help="best and/or final model of each run")
    ap.add_argument("--flip", action="store_true",
                    help="average each prediction with that of the mirror image (test-time flip)")
    ap.add_argument("--out", default="results/test")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--teacher", choices=["small", "base", "large"],
                    help="evaluate this teacher instead (aligned per image to the real depth)")
    ap.add_argument("--resummarize", metavar="REPORT",
                    help="rebuild the summary of an existing report.json without evaluating again")
    args = ap.parse_args()
    if args.resummarize:
        path = Path(args.resummarize)
        report = json.loads(path.read_text())
        report["summary"] = summarize(report["runs"])
        path.write_text(json.dumps(report, indent=1))
        print(f"Saved: {path}")
        return
    device = fz.pick_device(args.device)
    if args.teacher:
        print(f"Device: {device}\nTeacher {args.teacher} on the test set from {args.data} ...")
        acc = {}
        for p, g in teacher_preds(args.data, args.teacher, device):
            for view, ms in image_metrics(p, g).items():
                for k, v in ms.items():
                    acc.setdefault(view, {}).setdefault(k, []).append(float(v))
        m = {view: {k: (float(np.sum(v)) if k == "pixels" else float(np.mean(v))) for k, v in ms.items()}
             for view, ms in acc.items()}
        raw = m["raw"]
        print(f"  {len(acc['raw']['AbsRel'])} images  AbsRel {raw['AbsRel']:.3f}  RMSE {raw['RMSE']:.3f}  "
              f"d1 {raw['delta1']:.3f}  (teacher aligned per image: optimistic upper bound)")
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps({
            "run": run_info(), "config": vars(args), "teacher": fz.DepthAnythingTeacher.IDS[args.teacher],
            "alignment": "scale and shift on inverse depth, fitted per image to the real depth in the crop",
            "metrics": m}, indent=1))
        print(f"Saved: {out / 'report.json'}")
        return
    if not args.ckpt_dir:
        ap.error("--ckpt-dir or --teacher is required")
    which = [w.strip() for w in args.which.split(",")]

    print(f"Device: {device}\nLoading the test set from {args.data} ...")
    rgb, depth = load_test(args.data)
    print(f"  {len(rgb)} test images")

    runs, skipped = [], []
    for cdir in args.ckpt_dir:
        for f in sorted(Path(cdir).glob("*.done.pt")):
            r = torch.load(f, weights_only=False, map_location="cpu")
            sig = r["signature"]
            for w in which:
                state = r.get(f"{w}_state")
                if state is None:
                    skipped.append(f"{f.name} ({w})")
                    continue
                model = fz.Student(sig["student"], pretrained=False).to(device)
                model.load_state_dict(state)
                m = evaluate(model, rgb, depth, device, flip=args.flip)
                runs.append({"file": str(f), "group": f.parent.name, "model": w, "recipe": sig["recipe"],
                             "n_lab": sig["n_lab"],
                             "seed": sig["train_seed"], "student": sig["student"],
                             "label_subset": sig.get("label_subset", 0),
                             "teacher_decay": sig.get("teacher_decay", 0.0), "steps": sig["steps"],
                             "flip": args.flip, "metrics": m})
                print(f"  {f.parent.name}/{f.name} [{w}]  AbsRel {m['raw']['AbsRel']:.3f}  "
                      f"RMSE {m['raw']['RMSE']:.3f}  d1 {m['raw']['delta1']:.3f}  "
                      f"(aligned AbsRel {m['aligned']['AbsRel']:.3f})")
    if skipped:
        print(f"  no weights saved (finished before weights were kept), skipped: {', '.join(skipped)}")
    if not runs:
        raise SystemExit("nothing to evaluate")

    summary = summarize(runs)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"run": run_info(), "config": vars(args), "protocol": {
        "test_images": len(rgb), "crop": "Eigen [45:471, 41:601] on 480x640", "max_depth": MAX_D,
        "upsampling": "bilinear from 256x192", "ranges_m": RANGES}, "summary": summary, "runs": runs,
        "skipped": skipped}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(f"Saved: {out / 'report.json'}")


if __name__ == "__main__":
    main()
