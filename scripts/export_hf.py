"""Export trained students to a folder ready to upload to Hugging Face.

Reads the .done.pt files that scripts/fewlabel_v2.py writes into --ckpt-dir, takes the
best-on-validation weights (best_state), and writes

    <out>/<variant>.safetensors   one file per model
    <out>/config.json             student size and metadata per variant
    <out>/modeling.py, README.md  copied from hf/

Each export is checked: the saved weights are loaded into hf/modeling.py's Student and must give
the same output as the project's own Student.

    python scripts/export_hf.py --out hf_export \\
        --model small-1pct=checkpoints/fix_1_short/semi_edge_lab462_seed0.done.pt \\
        --model small-5pct=checkpoints/gtmask_decay/semi_edge_lab2312_seed0.done.pt \\
        --model small-25pct=checkpoints/gtmask_decay/semi_edge_lab11562_seed0.done.pt

Upload (from your own account):  hf upload <user>/<repo> hf_export .

Licenses: students trained with the Depth Anything V2 Base or Large teacher (CC BY-NC 4.0) inherit that
license. They are only exported with --card nc, into their own folder and their own Hugging Face repo,
with the CC BY-NC 4.0 model card and LICENSE from hf_nc/. The default card (hf/, MIT) refuses them, and
one folder never mixes the two.
"""
import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kd_depth.core import H, Student, W  # noqa: E402

HF_DIR = ROOT / "hf"
CARDS = {"mit": HF_DIR, "nc": ROOT / "hf_nc"}
NC_TEACHERS = {"base", "large"}               # Depth Anything V2 Base and Large: CC BY-NC 4.0


def load_modeling():
    spec = importlib.util.spec_from_file_location("kd_hf_modeling", HF_DIR / "modeling.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def infer_size(state):
    """The student size from the weights: the encoder's first conv width and depth tell them apart."""
    for size in Student.HF_SIZES:
        ref = Student(size, pretrained=False).state_dict()
        if ref.keys() == state.keys() and all(ref[k].shape == state[k].shape for k in ref):
            return size
    raise SystemExit("weights do not match any student the Hugging Face loader knows "
                     f"({', '.join(Student.HF_SIZES)}); timm students such as tinyvit are not exported")


def teacher_of(done):
    """The Depth Anything teacher a run learned from, or None for labels-only runs (E1)."""
    sig = done.get("signature") or {}
    if sig.get("recipe") == "gt":
        return None
    if sig.get("teacher_file"):
        return sig["teacher_file"]                # fine-tuned from the Small teacher (Apache-2.0)
    return sig.get("teacher", "small")


def license_of(done):
    return "cc-by-nc-4.0" if teacher_of(done) in NC_TEACHERS else "mit"


def export_one(name, done_path, out, modeling):
    from safetensors.torch import load_file, save_file

    d = torch.load(done_path, weights_only=False, map_location="cpu")
    state = {k: v.contiguous() for k, v in d["best_state"].items()}
    size = infer_size(state)
    save_file(state, str(out / f"{name}.safetensors"))

    # the project's model and the standalone copy must agree on the saved weights
    ref = Student(size, pretrained=False).eval()
    ref.load_state_dict(state)
    hub = modeling.Student(size).eval()
    hub.load_state_dict(load_file(str(out / f"{name}.safetensors")))
    x = torch.rand(2, 3, H, W)
    with torch.no_grad():
        diff = (ref(x) - hub(x)).abs().max().item()
    if diff > 1e-5:
        raise SystemExit(f"{name}: standalone model differs from the project's ({diff:.2e})")

    params = sum(p.numel() for p in ref.parameters())
    best = d.get("best") or {}
    return {"size": size, "parameters": params, "source": Path(done_path).name,
            "teacher": teacher_of(d), "license": license_of(d),
            "best_step": best.get("step"),
            "val": {k: round(float(best[k]), 4) for k in ("AbsRel", "RMSE", "delta1") if k in best}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, metavar="NAME=PATH",
                    help="variant name and its .done.pt file; repeat for several models")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--card", choices=list(CARDS), default="mit",
                    help="mit: hf/ (students of the Small teacher or of none); nc: hf_nc/, CC BY-NC 4.0 "
                         "(students of the Base or Large teacher), for a separate repository")
    args = ap.parse_args(argv)
    card_dir = CARDS[args.card]
    want = "cc-by-nc-4.0" if args.card == "nc" else "mit"
    if "TBD" in (card_dir / "README.md").read_text():
        raise SystemExit(f"{card_dir / 'README.md'} still has TBD values: fill in the results first")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    modeling = load_modeling()
    cfg_path = out / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    cfg.setdefault("input", {"height": H, "width": W, "range": "RGB in [0, 1]"})
    cfg.setdefault("output", {"unit": "m", "min": 1e-3, "max": 10.0})
    cfg.setdefault("variants", {})

    for spec in args.model:
        name, _, path = spec.partition("=")
        if not name or not path:
            ap.error(f"--model needs NAME=PATH, got {spec!r}")
        d = torch.load(path, weights_only=False, map_location="cpu")
        if license_of(d) != want:
            other = "nc" if args.card == "mit" else "mit"
            raise SystemExit(f"{name}: trained with the {teacher_of(d)} teacher, so its license is "
                             f"{license_of(d)}; export it with --card {other} into its own folder")
        mixed = [v for v, i in cfg["variants"].items() if i.get("license", "mit") != want]
        if mixed:
            raise SystemExit(f"{out} already holds {', '.join(mixed)} under another license; "
                             "use a separate --out folder")
        info = export_one(name, path, out, modeling)
        cfg["variants"][name] = info
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
        print(f"{name}: {info['size']} student, {info['parameters'] / 1e6:.2f}M parameters, "
              f"validation {info['val']} -> {out / (name + '.safetensors')}")

    shutil.copy(HF_DIR / "modeling.py", out / "modeling.py")
    shutil.copy(card_dir / "README.md", out / "README.md")
    if (card_dir / "LICENSE").exists():
        shutil.copy(card_dir / "LICENSE", out / "LICENSE")
    print(f"done: {out}")


if __name__ == "__main__":
    main()
