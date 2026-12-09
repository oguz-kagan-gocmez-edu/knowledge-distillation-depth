"""Checks for scripts/fewlabel_v2.py on tiny synthetic data (CPU, no downloads)."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "fewlabel_v2.py"
BASE = ["--data", "dummy", "--device", "cpu", "--student", "tiny", "--pool", "32", "--n-val", "16",
        "--labeled", "25%", "--recipes", "gt,semi_edge", "--steps", "8", "--eval-every", "4",
        "--batch-size", "2"]


def run(tmp, *extra):
    subprocess.run([sys.executable, str(SCRIPT), *BASE, "--cache-dir", str(tmp / "cache"), *extra],
                   check=True, capture_output=True, text=True)


def results(path):
    return json.loads((path / "report.json").read_text())["results"]


@pytest.fixture(scope="module")
def fewlabel():
    spec = importlib.util.spec_from_file_location("fewlabel_v2", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_budgets(fewlabel):
    assert fewlabel.parse_budgets("250", 5000) == [250]
    assert fewlabel.parse_budgets("1%,5%,250", 5000) == [50, 250]
    assert fewlabel.parse_budgets("100%", 300) == [300]
    assert fewlabel.parse_budgets("0.1%", 300) == [1]


def test_resume_gives_same_result_as_uninterrupted_run(tmp_path):
    run(tmp_path, "--out", str(tmp_path / "a"), "--ckpt-dir", str(tmp_path / "ck_a"))
    # stop in the middle of the first run, then start again with the same arguments
    run(tmp_path, "--out", str(tmp_path / "b"), "--ckpt-dir", str(tmp_path / "ck_b"), "--stop-after", "5")
    assert (tmp_path / "ck_b" / "gt_lab8_seed0.pt").exists()
    run(tmp_path, "--out", str(tmp_path / "b"), "--ckpt-dir", str(tmp_path / "ck_b"))
    a, b = results(tmp_path / "a"), results(tmp_path / "b")
    assert a.keys() == b.keys()
    for k in a:
        assert a[k]["runs"][0]["history"] == b[k]["runs"][0]["history"], k


def test_finished_runs_are_skipped(tmp_path):
    run(tmp_path, "--out", str(tmp_path / "a"), "--ckpt-dir", str(tmp_path / "ck"))
    run(tmp_path, "--out", str(tmp_path / "c"), "--ckpt-dir", str(tmp_path / "ck"))
    a, c = results(tmp_path / "a"), results(tmp_path / "c")
    assert all(a[k]["mean"] == c[k]["mean"] for k in a)
    done = torch.load(tmp_path / "ck" / "gt_lab8_seed0.done.pt", weights_only=False)
    assert done["best_state"].keys() == done["final_state"].keys()      # weights kept for the test set


def test_teacher_file_is_reused(tmp_path):
    run(tmp_path, "--out", str(tmp_path / "a"))
    pool = next((tmp_path / "cache").glob("dummy_pool32_*")) / "pool"
    rgb = np.load(pool / "rgb.npy")
    disp_mtime = (pool / "disp_small.npy").stat().st_mtime_ns
    (pool / "rgb.npy").unlink()
    (pool / "depth.npy").unlink()
    run(tmp_path, "--out", str(tmp_path / "b"))
    assert np.array_equal(np.load(pool / "rgb.npy"), rgb)
    assert (pool / "disp_small.npy").stat().st_mtime_ns == disp_mtime   # teacher not run again
    a, b = results(tmp_path / "a"), results(tmp_path / "b")
    assert all(a[k]["runs"][0]["history"] == b[k]["runs"][0]["history"] for k in a)


def test_changing_val_size_keeps_pool_teacher(tmp_path):
    run(tmp_path, "--out", str(tmp_path / "a"))
    pool = tmp_path / "cache" / "dummy_pool32_seed0" / "pool"
    disp_mtime = (pool / "disp_small.npy").stat().st_mtime_ns
    run(tmp_path, "--out", str(tmp_path / "b"), "--n-val", "24")
    assert (pool / "disp_small.npy").stat().st_mtime_ns == disp_mtime
    assert (tmp_path / "cache" / "dummy_pool32_seed0" / "val24" / "disp_small.npy").exists()


def test_old_cache_layout_is_still_used(tmp_path):
    run(tmp_path, "--out", str(tmp_path / "a"))
    new = tmp_path / "cache" / "dummy_pool32_seed0"
    old = tmp_path / "cache" / "dummy_pool32_val16_seed0"
    old.mkdir()
    (new / "pool").rename(old / "pool")
    (new / "val16").rename(old / "val")
    new.rmdir()
    run(tmp_path, "--out", str(tmp_path / "b"))
    assert not new.exists()                      # nothing rebuilt in the new layout
    a, b = results(tmp_path / "a"), results(tmp_path / "b")
    assert all(a[k]["runs"][0]["history"] == b[k]["runs"][0]["history"] for k in a)


def test_label_subsets(fewlabel):
    assert fewlabel.labeled_indices(5, 100, 0).tolist() == [0, 1, 2, 3, 4]
    a1, a5 = fewlabel.labeled_indices(10, 1000, 1), fewlabel.labeled_indices(50, 1000, 1)
    assert set(a1.tolist()) <= set(a5.tolist())                       # 1% inside 5%
    assert set(a1.tolist()) != set(fewlabel.labeled_indices(10, 1000, 2).tolist())


def test_teacher_weight(fewlabel):
    w = lambda step, decay: fewlabel.teacher_weight(step, 100, 0.3, decay)
    assert w(15, 0) == 0.5 and w(30, 0) == 1.0 and w(100, 0) == 1.0
    assert w(50, 0.5) == 1.0 and w(75, 0.5) == 0.5 and w(100, 0.5) == 0.0
    f = lambda step: fewlabel.teacher_weight(step, 100, 0.3, 0.5, 0.25)    # falls to 0.25, not 0
    assert f(15) == 0.5 and f(50) == 1.0 and f(75) == 0.625 and f(100) == 0.25


def test_teacher_floor_keeps_old_signatures(fewlabel):
    import argparse
    keys = ("student", "teacher", "steps", "eval_every", "batch_size", "lr", "lambda_t", "lambda_e",
            "ramp", "clip", "no_pretrained", "data", "n_val", "val_scene_frac", "seed")
    old = argparse.Namespace(**{k: 0 for k in keys}, teacher_decay=0.5)
    new = argparse.Namespace(**{k: 0 for k in keys}, teacher_decay=0.5, teacher_floor=0.0)
    assert fewlabel.run_signature("gt", 4, 0, 32, new) == fewlabel.run_signature("gt", 4, 0, 32, old)
    new.teacher_floor = 0.25
    assert fewlabel.run_signature("gt", 4, 0, 32, new)["teacher_floor"] == 0.25


def test_val_silog(fewlabel):
    import numpy as np
    g = np.full((1, 4, 4), 2.0, dtype=np.float32)
    assert fewlabel.val_silog(g, g) < 1e-3
    d = np.log(1.5)                                           # lambda 0.85: a scale costs sqrt(0.15) d
    assert abs(fewlabel.val_silog(g * 1.5, g) - np.sqrt(0.15) * d) < 1e-4
    p = g.copy()
    p[0, :2] = 4.0                                            # a wrong shape costs more
    assert fewlabel.val_silog(p, g) > fewlabel.val_silog(g * 1.5, g)


def test_new_options_keep_old_signatures(fewlabel):
    import argparse
    keys = ("student", "teacher", "steps", "eval_every", "batch_size", "lr", "lambda_t", "lambda_e",
            "ramp", "clip", "no_pretrained", "data", "n_val", "val_scene_frac", "seed")
    args = argparse.Namespace(**{k: 0 for k in keys}, teacher_decay=0.0, label_subset=0)
    assert "teacher_decay" not in fewlabel.run_signature("gt", 4, 0, 32, args)   # old checkpoints resume
    args.label_subset = 2
    assert fewlabel.run_signature("gt", 4, 0, 32, args)["label_subset"] == 2
    # regularization options: defaults leave the signature unchanged, other values are stored
    args = argparse.Namespace(**{k: 0 for k in keys}, teacher_decay=0.0, label_subset=0,
                              aug=False, aug_scale=1.25, weight_decay=1e-4, dropout=0.0)
    old = argparse.Namespace(**{k: 0 for k in keys}, teacher_decay=0.0, label_subset=0)
    assert fewlabel.run_signature("gt", 4, 0, 32, args) == fewlabel.run_signature("gt", 4, 0, 32, old)
    args.aug, args.weight_decay, args.dropout = True, 0.01, 0.2
    sig = fewlabel.run_signature("gt", 4, 0, 32, args)
    assert (sig["aug"], sig["aug_scale"], sig["weight_decay"], sig["dropout"]) == (True, 1.25, 0.01, 0.2)


def test_augment(fewlabel):
    g = lambda: torch.Generator().manual_seed(0)
    x = torch.rand(4, 3, 24, 32)
    d = torch.full((4, 24, 32), 2.0)
    d[:, :, :8] = 0                                                    # unlabeled pixels
    t = torch.rand(4, 24, 32)
    xa, da, ta = fewlabel.augment(x, d, t, g())
    assert xa.shape == x.shape and da.shape == d.shape and ta.shape == t.shape
    assert 0 <= xa.min() and xa.max() <= 1
    valid = da[da > 0]
    assert valid.min() >= 2.0 / 1.25 - 1e-5 and valid.max() <= 2.0 + 1e-5  # depth / zoom
    assert (da == 0).any()                                             # no label stays no label
    xb, db, tb = fewlabel.augment(x, d, t, g())                        # same seed, same result
    assert torch.equal(xa, xb) and torch.equal(da, db) and torch.equal(ta, tb)
    _, d1, t1 = fewlabel.augment(x, d, t, g(), max_scale=1.0)          # no zoom: geometry unchanged
    assert torch.allclose(d1, d) and torch.allclose(t1, t, atol=1e-5)


def test_dropout_keeps_weight_names():
    from kd_depth.core import Student
    a, b = Student("tiny", pretrained=False), Student("tiny", pretrained=False, dropout=0.2)
    assert a.state_dict().keys() == b.state_dict().keys()             # old weights still load
    b.load_state_dict(a.state_dict())
    b.eval()
    x = torch.rand(1, 3, 192, 256)
    assert torch.equal(a.eval()(x), b(x))                              # no dropout at test time


def test_regularization_options_run(tmp_path):
    run(tmp_path, "--out", str(tmp_path / "r"), "--ckpt-dir", str(tmp_path / "ck"),
        "--aug", "--weight-decay", "0.01", "--dropout", "0.2")
    done = torch.load(tmp_path / "ck" / "semi_edge_lab8_seed0.done.pt", weights_only=False)
    assert done["signature"]["aug"] and done["signature"]["dropout"] == 0.2


def test_teacher_weight_per_image(fewlabel):
    torch.manual_seed(0)
    pred, t = torch.rand(4, 24, 32) + 0.5, torch.rand(4, 24, 32)
    base = fewlabel.teacher_terms(pred, t, True)
    ones = fewlabel.teacher_terms(pred, t, True, w=torch.ones(4))
    assert all(torch.allclose(x, y) for x, y in zip(base, ones))    # weight 1 = old loss
    half = fewlabel.teacher_terms(pred, t, True, w=torch.tensor([0.0, 0.0, 1.0, 1.0]))
    last = fewlabel.teacher_terms(pred[2:], t[2:], True)
    assert all(torch.allclose(2 * x, y) for x, y in zip(half, last))  # weight 0 drops the image


def test_pool_gt_options(fewlabel, tmp_path):
    import argparse
    keys = ("student", "teacher", "steps", "eval_every", "batch_size", "lr", "lambda_t", "lambda_e",
            "ramp", "clip", "no_pretrained", "data", "n_val", "val_scene_frac", "seed")
    old = argparse.Namespace(**{k: 0 for k in keys})
    new = argparse.Namespace(**{k: 0 for k in keys}, pool_gt=False, lambda_t_lab=1.0)
    assert fewlabel.run_signature("gt", 4, 0, 32, new) == fewlabel.run_signature("gt", 4, 0, 32, old)
    run(tmp_path, "--out", str(tmp_path / "r"), "--ckpt-dir", str(tmp_path / "ck"),
        "--labeled", "100%", "--pool-gt", "--lambda-t-lab", "0")
    done = torch.load(tmp_path / "ck" / "semi_edge_lab32_seed0.done.pt", weights_only=False)
    assert done["signature"]["pool_gt"] and done["signature"]["lambda_t_lab"] == 0


def test_evaluate_test_set(tmp_path):
    from PIL import Image
    test = tmp_path / "nyu" / "data" / "nyu2_test"
    test.mkdir(parents=True)
    rows, rng = [], np.random.default_rng(0)
    for i in range(3):
        Image.fromarray(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)).save(test / f"{i}_colors.png")
        Image.fromarray(rng.integers(500, 9000, (480, 640)).astype(np.uint16)).save(test / f"{i}_depth.png")
        rows.append(f"data/nyu2_test/{i}_colors.png,data/nyu2_test/{i}_depth.png")
    (tmp_path / "nyu" / "data" / "nyu2_test.csv").write_text("\n".join(rows) + "\n")
    run(tmp_path, "--out", str(tmp_path / "a"), "--ckpt-dir", str(tmp_path / "ck"))
    cmd = [sys.executable, str(ROOT / "scripts" / "evaluate_test.py"), "--data", str(tmp_path / "nyu"),
           "--ckpt-dir", str(tmp_path / "ck"), "--device", "cpu", "--out", str(tmp_path / "t")]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    rep = json.loads((tmp_path / "t" / "report.json").read_text())
    assert rep["protocol"]["test_images"] == 3
    assert {(s["recipe"], s["model"]) for s in rep["summary"]} == {
        (r, m) for r in ("gt", "semi_edge") for m in ("best", "final")}
    assert {"raw", "aligned"} <= set(rep["summary"][0]["metrics"])
    assert {s["group"] for s in rep["summary"]} == {"ck"}
    # reports written before runs kept their folder: the group comes from the file path
    for r in rep["runs"]:
        del r["group"]
    rep["summary"] = []
    (tmp_path / "t" / "report.json").write_text(json.dumps(rep))
    subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate_test.py"), "--resummarize",
                    str(tmp_path / "t" / "report.json")], check=True, capture_output=True, text=True)
    again = json.loads((tmp_path / "t" / "report.json").read_text())
    assert len(again["summary"]) == 4 and {s["group"] for s in again["summary"]} == {"ck"}
    # qualitative figure from the same checkpoints (no teacher: no download)
    ck = sorted((tmp_path / "ck").glob("*.done.pt"))
    subprocess.run([sys.executable, str(ROOT / "scripts" / "qualitative.py"), "--data", str(tmp_path / "nyu"),
                    "--ckpt", f"A={ck[0]}", f"B={ck[1]}", "--teacher", "none", "--rows", "1",
                    "--device", "cpu",
                    "--out", str(tmp_path / "fig")], check=True, capture_output=True, text=True)
    assert (tmp_path / "fig" / "qualitative.png").exists()


def test_make_figures(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_figures.py"), "--out", str(tmp_path)],
                   check=True, capture_output=True, text=True)
    for name in ("val_curves", "epochs", "test_budget", "test_checks_1", "test_errors"):
        assert (tmp_path / f"{name}.png").stat().st_size > 0 and (tmp_path / f"{name}.pdf").exists()


def test_measure_speed(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "scripts" / "measure_speed.py"), "--no-teacher",
                    "--device", "cpu",
                    "--runs", "5", "--out", str(tmp_path)], check=True, capture_output=True, text=True)
    rows = json.loads((tmp_path / "report.json").read_text())["rows"]
    assert [r["model"] for r in rows] == ["Student tiny", "Student small", "Student base"]
    assert abs(rows[1]["params_M"] - 3.15) < 0.01


@pytest.mark.parametrize("size,params", [("b2", 8.08), ("b3", 11.28), ("v2s", 20.70)])
def test_larger_students_build_and_match_the_hf_loader(size, params):
    from kd_depth.core import H, Student, W

    m = Student(size, pretrained=False).eval()
    assert abs(sum(p.numel() for p in m.parameters()) / 1e6 - params) < 0.01
    spec = importlib.util.spec_from_file_location("modeling", ROOT / "hf" / "modeling.py")
    modeling = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modeling)
    h = modeling.Student(size).eval()
    h.load_state_dict(m.state_dict())
    x = torch.rand(1, 3, H, W)
    with torch.no_grad():
        assert m(x).shape == (1, H, W)
        assert torch.allclose(m(x), h(x))


def test_ema_enc_lr_strong_aug_keep_old_signatures(fewlabel):
    import argparse
    keys = ("student", "teacher", "steps", "eval_every", "batch_size", "lr", "lambda_t", "lambda_e",
            "ramp", "clip", "no_pretrained", "data", "n_val", "val_scene_frac", "seed")
    old = argparse.Namespace(**{k: 0 for k in keys})
    new = argparse.Namespace(**{k: 0 for k in keys}, ema=0.0, enc_lr=1.0, strong_aug=False)
    assert fewlabel.run_signature("gt", 4, 0, 32, new) == fewlabel.run_signature("gt", 4, 0, 32, old)
    new.ema, new.enc_lr, new.strong_aug = 0.999, 0.1, True
    sig = fewlabel.run_signature("gt", 4, 0, 32, new)
    assert (sig["ema"], sig["enc_lr"], sig["strong_aug"]) == (0.999, 0.1, True)


def test_strong_perturb(fewlabel):
    gen = torch.Generator().manual_seed(0)
    x = torch.rand(6, 3, 24, 32)
    which = torch.tensor([False, True, False, True, True, True])
    y = fewlabel.strong_perturb(x, which, gen)
    assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1
    assert torch.equal(y[~which], x[~which])                 # images with real depth stay clean
    assert all(not torch.allclose(y[i], x[i]) for i in torch.nonzero(which)[:, 0])
    y2 = fewlabel.strong_perturb(x, which, torch.Generator().manual_seed(0))
    assert torch.equal(y, y2)                                 # reproducible from the generator
    assert torch.equal(fewlabel.strong_perturb(x, torch.zeros(6, dtype=torch.bool), gen), x)


def test_ema_options_resume_like_an_uninterrupted_run(tmp_path):
    opts = ("--recipes", "semi_edge", "--ema", "0.9", "--enc-lr", "0.1", "--strong-aug")
    run(tmp_path, "--out", str(tmp_path / "a"), "--ckpt-dir", str(tmp_path / "ck_a"), *opts)
    run(tmp_path, "--out", str(tmp_path / "b"), "--ckpt-dir", str(tmp_path / "ck_b"), *opts,
        "--stop-after", "5")
    run(tmp_path, "--out", str(tmp_path / "b"), "--ckpt-dir", str(tmp_path / "ck_b"), *opts)
    a, b = results(tmp_path / "a"), results(tmp_path / "b")
    for k in a:
        assert a[k]["runs"][0]["history"] == b[k]["runs"][0]["history"], k
    # the averaged weights are what is evaluated: without --ema the same run scores differently
    run(tmp_path, "--out", str(tmp_path / "c"), *opts[:2], "--enc-lr", "0.1", "--strong-aug")
    c = results(tmp_path / "c")
    assert any(a[k]["runs"][0]["history"] != c[k]["runs"][0]["history"] for k in a)


def _fake_places(tmp):
    """A Places365-like layout: 4 classes (2 indoor), 3 images each, mixed aspect ratios."""
    from PIL import Image
    imgs = tmp / "val_large"
    imgs.mkdir()
    cats = ["/a/attic", "/b/beach", "/k/kitchen", "/m/mountain"]
    io_flags = [1, 2, 1, 2]
    rng = np.random.RandomState(0)
    lines = []
    for c in range(4):
        for j in range(3):
            name = f"Places365_val_{c * 3 + j:08d}.jpg"
            w, h = [(683, 512), (512, 768), (512, 512)][j]
            Image.fromarray(rng.randint(0, 255, (h, w, 3), dtype=np.uint8)).save(imgs / name)
            lines.append(f"{name} {c}")
    (tmp / "val.txt").write_text("\n".join(lines) + "\n")
    (tmp / "cats.txt").write_text("\n".join(f"{n} {i}" for i, n in enumerate(cats)) + "\n")
    (tmp / "io.txt").write_text("\n".join(f"{n} {f}" for n, f in zip(cats, io_flags)) + "\n")
    return ["--images", str(imgs), "--list", str(tmp / "val.txt"), "--categories",
            str(tmp / "cats.txt"), "--io", str(tmp / "io.txt")]


def _prepare_places():
    spec = importlib.util.spec_from_file_location("prepare_places", ROOT / "scripts" / "prepare_places.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_prepare_places_keeps_indoor_images_at_4_3(tmp_path):
    import io as _io
    import zipfile

    from PIL import Image
    pp = _prepare_places()
    out = tmp_path / "indoor.zip"
    pp.main([*_fake_places(tmp_path), "--out", str(out)])
    z = zipfile.ZipFile(out)
    rows = [r.split("\t") for r in z.read("list.txt").decode().split("\n") if r]
    assert len(rows) == 6 and {c for _, c in rows} == {"/a/attic", "/k/kitchen"}
    for name, _ in rows:
        assert Image.open(_io.BytesIO(z.read(name))).size == (pp.OUT_W, pp.OUT_H)
    (tmp_path / "x").mkdir()
    pp.main([*_fake_places(tmp_path / "x"), "--out", str(tmp_path / "two.zip"), "--per-class", "2"])
    assert len(zipfile.ZipFile(tmp_path / "two.zip").read("list.txt").decode().split()) == 2 * 2 * 2


def test_gather_reads_extra_images_without_depth(fewlabel):
    pool = {"rgb": np.full((4, 2, 3, 3), 1, np.uint8), "depth": np.full((4, 2, 3), 2.0, np.float32),
            "disp": np.full((4, 2, 3), 3.0, np.float16)}
    extra = {"rgb": np.full((2, 2, 3, 3), 7, np.uint8), "disp": np.full((2, 2, 3), 9.0, np.float16)}
    rgb, depth, disp = fewlabel.gather(pool, extra, np.array([0, 5, 3, 4]))
    assert rgb[:, 0, 0, 0].tolist() == [1, 7, 1, 7]
    assert depth[:, 0, 0].tolist() == [2, 0, 2, 0]                    # extra images: no label
    assert disp[:, 0, 0].tolist() == [3, 9, 3, 9]
    same = fewlabel.gather(pool, extra, np.array([1, 2]))
    assert all(np.array_equal(a, pool[k][[1, 2]]) for a, k in zip(same, ("rgb", "depth", "disp")))


def test_extra_pool_runs_and_changes_only_e3_e4(tmp_path):
    zp = tmp_path / "indoor.zip"
    _prepare_places().main([*_fake_places(tmp_path), "--out", str(zp)])
    run(tmp_path, "--out", str(tmp_path / "a"), "--ckpt-dir", str(tmp_path / "ck_a"))
    run(tmp_path, "--out", str(tmp_path / "b"), "--ckpt-dir", str(tmp_path / "ck_b"), "--extra-pool", str(zp))
    rep = json.loads((tmp_path / "b" / "report.json").read_text())
    assert rep["data"]["extra"] == 6
    cdir = next((tmp_path / "cache").glob("extra6_*"))
    assert (cdir / "disp_small.npy").exists() and not (cdir / "depth.npy").exists()
    a, b = results(tmp_path / "a"), results(tmp_path / "b")
    assert a["8/gt"]["runs"][0]["history"] == b["8/gt"]["runs"][0]["history"]   # E1 ignores them
    assert a["8/semi_edge"]["runs"][0]["history"] != b["8/semi_edge"]["runs"][0]["history"]
    sig = torch.load(tmp_path / "ck_b" / "semi_edge_lab8_seed0.done.pt", weights_only=False)["signature"]
    assert sig["extra"]["n"] == 6
    gt_sig = torch.load(tmp_path / "ck_b" / "gt_lab8_seed0.done.pt", weights_only=False)["signature"]
    assert "extra" not in gt_sig
    # resume with the extra pool gives the same run as without interruption
    run(tmp_path, "--out", str(tmp_path / "c"), "--ckpt-dir", str(tmp_path / "ck_c"), "--extra-pool", str(zp),
        "--stop-after", "5")
    run(tmp_path, "--out", str(tmp_path / "c"), "--ckpt-dir", str(tmp_path / "ck_c"), "--extra-pool", str(zp))
    c = results(tmp_path / "c")
    assert all(b[k]["runs"][0]["history"] == c[k]["runs"][0]["history"] for k in b)


def test_region_affinity():
    from kd_depth.core import NODES, pack_affinity, region_affinity
    torch.manual_seed(0)
    n = NODES[0] * NODES[1]
    f = torch.randn(2, 8, *NODES)
    a = region_affinity(f)
    assert a.shape == (2, n, n) and a.abs().max() <= 1 + 1e-5
    assert torch.allclose(a, a.transpose(1, 2), atol=1e-6)
    assert torch.allclose(a.diagonal(dim1=1, dim2=2), torch.ones(2, n), atol=1e-5)
    shift = torch.randn(2, 8, 1, 1)                               # only the differences between regions count
    assert torch.allclose(region_affinity(3 * f + shift), a, atol=1e-4)
    assert region_affinity(torch.randn(2, 5, 37, 49)).shape == (2, n, n)      # any channels, any grid
    packed = pack_affinity(a)
    assert packed.dtype == np.int8 and np.abs(packed / 127 - a.numpy()).max() <= 0.5 / 127 + 1e-5


def test_flip_affinity_matches_flipped_features(fewlabel):
    from kd_depth.core import NODES, region_affinity
    torch.manual_seed(0)
    f = torch.randn(3, 8, *NODES)
    flip = torch.tensor([True, False, True])
    g = f.clone()
    g[flip] = g[flip].flip(-1)
    assert torch.allclose(fewlabel.flip_affinity(region_affinity(f), flip), region_affinity(g), atol=1e-5)
    none = torch.zeros(3, dtype=torch.bool)
    assert torch.equal(fewlabel.flip_affinity(region_affinity(f), none), region_affinity(f))


def test_feature_term(fewlabel):
    from kd_depth.core import NODES, region_affinity
    torch.manual_seed(0)
    teacher = region_affinity(torch.randn(4, 16, *NODES))
    f = torch.randn(4, 8, *NODES, requires_grad=True)
    assert fewlabel.feature_term(f, region_affinity(f).detach()) < 1e-10
    loss = fewlabel.feature_term(f, teacher)
    loss.backward()
    assert loss > 0 and f.grad.isfinite().all() and f.grad.abs().sum() > 0
    assert torch.allclose(fewlabel.feature_term(f, teacher, w=torch.ones(4)), loss)
    half = fewlabel.feature_term(f, teacher, w=torch.tensor([0.0, 0.0, 1.0, 1.0]))
    assert torch.allclose(2 * half, fewlabel.feature_term(f[2:], teacher[2:]))    # weight 0 drops the image


def test_student_features_do_not_change_the_prediction():
    from kd_depth.core import NODES, Student
    m = Student("tiny", pretrained=False).eval()
    x = torch.rand(2, 3, 192, 256)
    with torch.no_grad():
        depth, feat = m(x, features=True)
        assert torch.equal(depth, m(x))
    assert feat.shape[0] == 2 and tuple(feat.shape[-2:]) == NODES


def test_teacher_affinity_comes_from_the_last_encoder_layer():
    from types import SimpleNamespace

    from kd_depth.core import DepthAnythingTeacher, H, W, pack_affinity, region_affinity

    layers = [torch.randn(2, 1 + 14 * 18, 6) for _ in range(4)]               # class token + 14 x 18 patches

    class Neck(torch.nn.Module):
        def forward(self, hidden, rows, cols):
            return hidden

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.neck = Neck()

        def forward(self, pixel_values):
            self.neck(layers, 14, 18)
            return SimpleNamespace(predicted_depth=torch.ones(2, 28, 36))

    class Inputs(dict):
        def to(self, device):
            return self

    t = DepthAnythingTeacher.__new__(DepthAnythingTeacher)                     # no download
    t.device, t.model = torch.device("cpu"), Model()
    t.proc = lambda images, return_tensors: Inputs(pixel_values=torch.zeros(2, 3, 196, 252))
    disp, aff = t([None, None], affinity=True)
    want = layers[-1][:, 1:].transpose(1, 2).reshape(2, 6, 14, 18)
    assert disp.shape == (2, H, W) and np.array_equal(aff, pack_affinity(region_affinity(want)))
    assert np.array_equal(t([None, None]), disp) and not t.model.neck._forward_pre_hooks


def test_lambda_f_keeps_old_signatures(fewlabel):
    import argparse
    keys = ("student", "teacher", "steps", "eval_every", "batch_size", "lr", "lambda_t", "lambda_e",
            "ramp", "clip", "no_pretrained", "data", "n_val", "val_scene_frac", "seed")
    old = argparse.Namespace(**{k: 0 for k in keys})
    new = argparse.Namespace(**{k: 0 for k in keys}, lambda_f=0.0)
    assert fewlabel.run_signature("gt", 4, 0, 32, new) == fewlabel.run_signature("gt", 4, 0, 32, old)
    new.lambda_f = 1.0
    assert fewlabel.run_signature("gt", 4, 0, 32, new)["lambda_f"] == 1.0


def test_feature_distillation_adds_to_an_existing_cache(tmp_path):
    run(tmp_path, "--out", str(tmp_path / "a"))
    pool = tmp_path / "cache" / "dummy_pool32_seed0" / "pool"
    assert not (pool / "aff_small.npy").exists()                               # only built when needed
    before = {f.name: f.stat().st_mtime_ns for f in pool.glob("*.npy")}
    run(tmp_path, "--out", str(tmp_path / "b"), "--lambda-f", "1")
    assert np.load(pool / "aff_small.npy", mmap_mode="r").dtype == np.int8
    assert all((pool / k).stat().st_mtime_ns == v for k, v in before.items())  # nothing else is rebuilt
    a, b = results(tmp_path / "a"), results(tmp_path / "b")
    assert a["8/gt"]["runs"][0]["history"] == b["8/gt"]["runs"][0]["history"]  # E1 has no teacher
    assert a["8/semi_edge"]["runs"][0]["history"] != b["8/semi_edge"]["runs"][0]["history"]


def test_feature_distillation_resumes_and_works_with_extra_images(tmp_path):
    zp = tmp_path / "indoor.zip"
    _prepare_places().main([*_fake_places(tmp_path), "--out", str(zp)])
    opts = ("--recipes", "semi_edge", "--lambda-f", "1", "--strong-aug", "--teacher-decay", "0.5",
            "--pool-gt", "--lambda-t-lab", "0", "--extra-pool", str(zp))
    run(tmp_path, "--out", str(tmp_path / "a"), "--ckpt-dir", str(tmp_path / "ck_a"), *opts)
    assert (next((tmp_path / "cache").glob("extra6_*")) / "aff_small.npy").exists()
    run(tmp_path, "--out", str(tmp_path / "b"), "--ckpt-dir", str(tmp_path / "ck_b"), *opts,
        "--stop-after", "5")
    run(tmp_path, "--out", str(tmp_path / "b"), "--ckpt-dir", str(tmp_path / "ck_b"), *opts)
    a, b = results(tmp_path / "a"), results(tmp_path / "b")
    assert all(a[k]["runs"][0]["history"] == b[k]["runs"][0]["history"] for k in a)


def test_gather_affinity_reads_pool_and_extra(fewlabel):
    aff = np.arange(4, dtype=np.int8)[:, None, None] * np.ones((1, 2, 2), np.int8)
    pool = {"rgb": np.zeros((4, 1)), "aff": aff}
    extra = {"aff": np.full((2, 2, 2), 9, np.int8)}
    assert fewlabel.gather_affinity(pool, extra, np.array([3, 5, 1]))[:, 0, 0].tolist() == [3, 9, 1]
    assert fewlabel.gather_affinity(pool, None, np.array([2, 0]))[:, 0, 0].tolist() == [2, 0]


def test_feature_distillation_refuses_zoom_augmentation(tmp_path):
    with pytest.raises(subprocess.CalledProcessError) as e:
        run(tmp_path, "--out", str(tmp_path / "a"), "--lambda-f", "1", "--aug")
    assert "--lambda-f cannot be used with --aug" in e.value.stderr


def test_metric_teacher_terms(fewlabel):
    t = torch.rand(2, 16, 16) * 5 + 0.5
    l_t, l_e = fewlabel.metric_teacher_terms(t.clone(), t, with_edge=True)
    assert l_t.item() < 1e-6 and l_e.item() < 1e-6
    l_t, l_e = fewlabel.metric_teacher_terms(2 * t, t, with_edge=True)      # twice as far
    assert abs(l_t.item() - np.log(2)) < 1e-5 and l_e.item() < 1e-5            # wrong scale, right shape


def test_finetuned_teacher_feeds_students(tmp_path):
    ft = ROOT / "scripts" / "finetune_teacher.py"
    args = [sys.executable, str(ft), "--data", "dummy", "--device", "cpu", "--pool", "32", "--n-val", "16",
            "--labeled", "25%", "--steps", "4", "--eval-every", "2", "--input-size", "98x126",
            "--cache-dir", str(tmp_path / "cache"), "--ckpt-dir", str(tmp_path / "ck"),
            "--out", str(tmp_path / "ft")]
    subprocess.run(args, check=True, capture_output=True, text=True)
    pool = tmp_path / "cache" / "dummy_pool32_seed0" / "pool"
    d = np.load(pool / "disp_ft-small-lab8.npy")
    assert d.shape == (32, 192, 256) and d.min() >= 1e-3 and d.max() <= 10.0      # meters
    again = subprocess.run(args, check=True, capture_output=True, text=True)
    assert "already fine-tuned" in again.stdout

    for extra in ([], ["--teacher-metric"]):
        out = tmp_path / f"st{len(extra)}"
        run(tmp_path, "--out", str(out), "--teacher-file", "ft-small-lab8", *extra)
        ref = json.loads((out / "report.json").read_text())["reference"]
        assert "teacher_metric" in ref
    # Depth Anything's own output is still there and still used without --teacher-file
    assert not (pool / "disp_small.npy").exists()
    bad = subprocess.run([sys.executable, str(SCRIPT), *BASE, "--cache-dir", str(tmp_path / "cache"),
                          "--out", str(tmp_path / "x"), "--teacher-metric"], capture_output=True, text=True)
    assert bad.returncode != 0 and "--teacher-file" in bad.stderr + bad.stdout


def test_vit_student_builds_and_gives_decoder_features():
    pytest.importorskip("timm")
    from kd_depth.core import NODES, H, Student, W
    m = Student("tinyvit", pretrained=False).eval()
    assert abs(sum(p.numel() for p in m.parameters()) / 1e6 - 5.19) < 0.01
    x = torch.rand(2, 3, H, W)
    with torch.no_grad():
        depth, feat = m(x, features=True)
        assert depth.shape == (2, H, W) and torch.equal(depth, m(x))
    assert tuple(feat.shape[-2:]) == NODES                         # works with --lambda-f
    parts = ("enc.net.", "bottleneck.", "ups.", "head.", "mean", "std")
    assert all(k.startswith(parts) for k in m.state_dict())


@pytest.mark.parametrize("size,params,strides", [("tinyvit11", 10.90, (4, 8, 16, 32)),
                                                  ("mvitv2", 4.58, (2, 4, 8, 16, 32))])
def test_more_vit_students_build(size, params, strides):
    pytest.importorskip("timm")
    from kd_depth.core import NODES, H, Student, W
    m = Student(size, pretrained=False).eval()
    assert abs(sum(p.numel() for p in m.parameters()) / 1e6 - params) < 0.01
    assert tuple(m.enc.strides) == strides                         # MobileViTv2 feeds the stride-2 skip too
    with torch.no_grad():
        depth, feat = m(torch.rand(1, 3, H, W), features=True)
    assert depth.shape == (1, H, W) and tuple(feat.shape[-2:]) == NODES


def test_vit_student_trains_and_resumes(tmp_path):
    pytest.importorskip("timm")
    opts = ("--student", "tinyvit", "--recipes", "gt,semi_edge", "--lambda-f", "1")
    run(tmp_path, "--out", str(tmp_path / "a"), "--ckpt-dir", str(tmp_path / "ck_a"), *opts)
    run(tmp_path, "--out", str(tmp_path / "b"), "--ckpt-dir", str(tmp_path / "ck_b"), *opts,
        "--stop-after", "5")
    run(tmp_path, "--out", str(tmp_path / "b"), "--ckpt-dir", str(tmp_path / "ck_b"), *opts)
    a, b = results(tmp_path / "a"), results(tmp_path / "b")
    assert a.keys() == b.keys() == {"8/gt", "8/semi_edge"}                     # E4 with --lambda-f runs too
    # TinyViT is not bit-for-bit reproducible on the CPU: two uninterrupted E1 runs already differ by
    # ~5e-6, and with the teacher terms the random-init student grows that to ~3e-4 in 8 steps. Resuming is
    # checked bit for bit on the torchvision students; here E1 is compared with a tolerance.
    ha, hb = a["8/gt"]["runs"][0]["history"], b["8/gt"]["runs"][0]["history"]
    assert [m["step"] for m in ha] == [m["step"] for m in hb]
    assert all(abs(x["AbsRel"] - y["AbsRel"]) < 1e-4 for x, y in zip(ha, hb))


def test_export_refuses_timm_students(tmp_path):
    pytest.importorskip("timm")
    spec = importlib.util.spec_from_file_location("export_hf", ROOT / "scripts" / "export_hf.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from kd_depth.core import Student
    assert mod.infer_size(Student("base", pretrained=False).state_dict()) == "base"
    with pytest.raises(SystemExit, match="timm students"):
        mod.infer_size(Student("tinyvit", pretrained=False).state_dict())


def test_flip_eval_is_mirror_consistent_and_changes_validation(tmp_path):
    from kd_depth.core import H, Student, W, predict
    m = Student("small", pretrained=False)
    rgb = (np.random.default_rng(0).random((2, H, W, 3)) * 255).astype(np.uint8)
    plain, flipped = predict(m, rgb, "cpu"), predict(m, rgb, "cpu", flip=True)
    mirrored = predict(m, rgb[:, :, ::-1].copy(), "cpu", flip=True)
    assert not np.allclose(plain, flipped)
    assert np.allclose(flipped, mirrored[:, :, ::-1], atol=1e-5)      # the average is mirror-symmetric

    run(tmp_path, "--out", str(tmp_path / "a"), "--recipes", "gt")
    run(tmp_path, "--out", str(tmp_path / "b"), "--recipes", "gt", "--flip-eval")
    a, b = results(tmp_path / "a"), results(tmp_path / "b")
    assert a.keys() == b.keys() == {"8/gt"}
    assert a["8/gt"]["mean"]["AbsRel"] != b["8/gt"]["mean"]["AbsRel"]


def test_finetune_images_on_disk_match_memory(tmp_path):
    from kd_depth.core import iter_dummy
    path = ROOT / "scripts" / "finetune_teacher.py"
    spec = importlib.util.spec_from_file_location("finetune_teacher", path)
    ft = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ft)
    src, pos, size = (lambda: iter_dummy("train", 12, 0)), np.array([7, 2, 9]), (28, 42)
    x_mem, d_mem, s_mem = ft.load_images(src, pos, size)
    x_disk, d_disk, s_disk = ft.load_images(src, pos, size, small=False, store=tmp_path / "tmp")
    assert isinstance(x_disk, np.memmap) and s_disk is None and s_mem.shape == (3, 192, 256)
    assert np.array_equal(x_mem, x_disk) and np.array_equal(d_mem, d_disk)
    assert x_mem.shape == (3, 28, 42, 3) and not np.array_equal(x_mem[0], x_mem[1])
    # all NYU labels at 392x518 must not be held in memory
    assert ft.images_bytes(46248, (392, 518)) > ft.MAX_IN_MEMORY > ft.images_bytes(2312, (392, 518))
