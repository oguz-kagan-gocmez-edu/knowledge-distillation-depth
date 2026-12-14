"""scripts/run_beat.sh (beat runs outside Colab) must run what the notebook's presets run."""
import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def notebook_presets():
    nb = json.loads((ROOT / "notebooks" / "colab_run.ipynb").read_text())
    src = "".join(nb["cells"][1]["source"])
    common = re.search(r'^COMMON = "(.*)"', src, re.M).group(1)
    return {k: v.replace("{COMMON}", common) for k, v in re.findall(r'^\s+"(\w+)":\s+f?"(.*)",', src, re.M)}


def test_run_beat_matches_the_notebook(tmp_path):
    env = dict(os.environ, DATA="nyu.zip", WORK=str(tmp_path), DRY_RUN="1")
    out = subprocess.run(["bash", str(ROOT / "scripts" / "run_beat.sh"), "teacher", "small_long_100",
                          "small_ftm_100", "v2s_long_100", "v2s_ftm_100", "test"],
                         env=env, capture_output=True, text=True, check=True).stdout
    lines = dict(re.findall(r"^===== (\w+): (.*)$", out, re.M))
    presets = notebook_presets()
    for name in ("small_long_100", "small_ftm_100", "v2s_long_100", "v2s_ftm_100"):
        args = lines[name].split("scripts/fewlabel_v2.py ", 1)[1]
        assert args.startswith(presets[name] + " --data nyu.zip ")
        assert f"--ckpt-dir {tmp_path}/checkpoints/{name} " in args
    # the notebook fine-tunes the teacher for all labels with these extra settings
    assert "--labeled 46248 --steps 24000 --eval-every 1000 " in lines["teacher"]
    assert lines["test"].endswith("--which best") and lines["test_flip"].endswith("--which best --flip")
    assert not (tmp_path / "logs").exists()                       # DRY_RUN ran nothing
    bad = subprocess.run(["bash", str(ROOT / "scripts" / "run_beat.sh"), "nope"], env=env,
                         capture_output=True, text=True)
    assert bad.returncode == 2 and "unknown step" in bad.stderr
