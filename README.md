# Small and Fast Depth Estimation with Few Labels

[![CI](https://github.com/oguz-kagan-gocmez-edu/knowledge-distillation-depth/actions/workflows/ci.yml/badge.svg)](https://github.com/oguz-kagan-gocmez-edu/knowledge-distillation-depth/actions/workflows/ci.yml)

CS466 Deep Learning (Fall 2026) term project, Özyeğin University. Author: Oğuz Kağan Göçmez.

## What this is

**The task.** Given one ordinary photo of a room, predict how far away every pixel is, in meters.

**The problem.** A network learns this from photos with measured depth ("labels"), and those are slow
and expensive to collect. Large networks that need few labels exist, but they are slow.

**The idea.** Use a large, already trained network as a **teacher**. It looks at thousands of photos
that have no labels, and a small network, the **student**, learns to imitate it. A few labeled photos
then teach the student real distances. This is called *knowledge distillation*.

**The question.** When does the teacher really help, and when does it not?

![A photo, the teacher's depth and the depth predicted by six students](figures/example.png)

*One photo, the teacher's depth and six students (bright = near, dark = far). The number in a name is
the share of labeled photos used: `small-1pct` had 1%. This photo was picked because the small
students do well on it; [photos that were not picked](results/README.md#examples-test) look worse on
average. The dark areas in `b3-5pct` and `v2s-5pct` are mistakes: that door is about 3 m away.*

## Main result

**With labels for only 1% of the photos, the teacher cuts the student's error by 13%. With many labels
it stops helping.** The student is 8× smaller than the teacher. It is also 5× faster when
each model gets its own input size (8.5 ms at 256×192 against 45 ms at 686×518, on an Apple M4 Pro
GPU). With a teacher input of 252×196, close to the student's, the difference is only 1.2× (10.1 ms).

Average error on the 654 test photos (AbsRel: 0.15 means about 15% off; lower is better):

| Labeled photos | Student alone | Student + teacher | Change |
|---|---|---|---|
| 1% (462) | 0.195 | **0.169** | **−13%** |
| 5% (2,312) | 0.166 | **0.158** | −5% |
| 25% (11,562) | 0.154 | **0.151** | −2% |
| 100% (46,248) | **0.150** | 0.151 | none |

Each row shows the best of three ways to use the teacher, because the best one depends on how many
labels there are ([all of them](results/README.md#test-set)). The 1%, 5% and 25% rows are averages
of three runs; the 100% row is one run.

What else the study found:

- The teacher mostly improves the **shape** of the depth map. Real distances still have to come from
  the labels.
- The gain comes from the teacher's answers on the **unlabeled** photos.
- Fading the teacher out during training, and ignoring it on labeled photos, removes most of the harm
  it does when there are many labels.
- Larger students are more accurate and gain less from the teacher. A larger teacher does not help.

The full story is in the [report (PDF)](docs/report/report.pdf).

## Try a trained model

No dataset, training or GPU needed, and no need to clone this repository.

```bash
pip install torch torchvision safetensors huggingface_hub pillow matplotlib
```

Put a photo of a room next to the script as `room.jpg` and run:

```python
import importlib.util

import matplotlib.pyplot as plt
from huggingface_hub import hf_hub_download
from PIL import Image

REPO = "oguzkagangocmez/kd-depth-students"
spec = importlib.util.spec_from_file_location("modeling", hf_hub_download(REPO, "modeling.py"))
modeling = importlib.util.module_from_spec(spec)
spec.loader.exec_module(modeling)

model = modeling.load_student("small-5pct", repo_id=REPO)
depth = modeling.predict(model, Image.open("room.jpg"))   # one distance per pixel, in meters

print(f"nearest {depth.min():.1f} m, farthest {depth.max():.1f} m")
plt.imsave("depth.png", depth, cmap="inferno_r")          # bright = near, dark = far
```

| Model | Size | Labels used | Checked on |
|---|---|---|---|
| `small-1pct`, `small-5pct`, `small-25pct` | 3.15M parameters | 1%, 5%, 25% | test photos |
| `b3-5pct` | 11.3M | 5% | validation photos only |
| `v2s-5pct`, `v2s-100pct` | 20.7M | 5%, 100% | validation photos only |

The models only know indoor rooms up to 10 m, and distances can be off with a different camera. Scores
and limits are in the [model card](https://huggingface.co/oguzkagangocmez/kd-depth-students).

## How it works

The teacher is Depth Anything V2 Small (24.8M parameters). It knows which things are nearer or
farther, but not the distance in meters. The main student is a MobileNetV3-Large network with 3.15M
parameters. The photos come from NYU Depth V2, a public set of indoor scenes with measured depth.

The same student is trained in four ways. These names are used all over the code and the results:

| Name | In the code | The student learns from |
|---|---|---|
| **E1** | `gt` | labels only (the baseline) |
| **E2** | `gt_t` | labels + teacher, on the labeled photos only |
| **E3** | `semi` | labels + teacher, on all photos |
| **E4** | `semi_edge` | E3 + an extra term for sharp object edges |

Comparing E1 with E4 shows what the teacher adds.

### Words you will meet

| Word | Meaning |
|---|---|
| label, ground truth (GT) | the measured depth of a photo |
| AbsRel | average error as a fraction of the real distance; lower is better |
| RMSE | typical error in meters, large mistakes count more; lower is better |
| δ1 | share of pixels within 25% of the real distance; higher is better |
| validation set | 1,000 photos from rooms kept out of training, used to choose settings |
| test set | 654 other photos, used only for the final scores |
| seed | the starting random number; "3 seeds" means the run was repeated three times |
| teacher decay | the teacher's influence fades to zero in the second half of training |
| GT mask | the teacher is ignored on photos that have a label |
| strong perturbation | the student sees unlabeled photos with changed colors and blur |
| EMA | the final model is a running average of the weights during training |
| aligned | a prediction rescaled to fit the real depth before scoring; it measures shape only |

Validation and test scores are measured differently, so do not compare one with the other.

## Run it yourself

### 1. Install

Needs **Python 3.12 or newer**.

```bash
git clone https://github.com/oguz-kagan-gocmez-edu/knowledge-distillation-depth.git
cd knowledge-distillation-depth
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,vit]"
```

### 2. Check that it works (no dataset needed)

```bash
make smoke PY=python
```

This runs the training scripts on small made-up images, in 1–2 minutes on a laptop.

### 3. Get the dataset

Download [NYU Depth V2 from Kaggle](https://www.kaggle.com/datasets/soumikrakshit/nyu-depth-v2)
(4.4 GB, free account). It is the version prepared by the DenseDepth authors, with 50,688 training and
654 test photos; their own download link no longer works.

Unzip it into `data/`, so that this file exists: `data/nyu_data/data/nyu2_train.csv`. Or keep it
zipped and add `--data path/to/the.zip` to the commands below.

### 4. Train

```bash
python scripts/fewlabel_v2.py --quick     # a first try, ~3 min
python scripts/fewlabel_v2.py             # E1 to E4, 5,000 photos, 5% labeled, ~40 min on an M4 Pro
```

The first run also computes the teacher's answers and keeps them in `cache/`. The scores are printed
and saved in `results/fewlabel_v2/`.

### 5. Reproduce the report

Those runs use all 46,248 photos and a GPU. Open
[`notebooks/colab_run.ipynb`](notebooks/colab_run.ipynb) in Google Colab and follow the steps at its
top. Every run is listed in [docs/official_runs.md](docs/official_runs.md).

To do it on your own machine, for example E1 and E4 with 1% labels and three seeds:

```bash
python scripts/fewlabel_v2.py --pool -1 --labeled 1% --recipes gt,semi_edge --seeds 0,1,2 \
  --steps 24000 --eval-every 3000 --ckpt-dir checkpoints/my_run --out results/my_run
python scripts/evaluate_test.py --ckpt-dir checkpoints/my_run --out results/test_my_run
```

If it stops, run the same command again: it continues from the last checkpoint.

## Where to find things

Read in this order, and stop when you know enough:

1. This page
2. [The report](docs/report/report.pdf): the whole study in 15 pages, with a short
   [supplement](docs/report/supplementary.pdf)
3. [results/README.md](results/README.md): every run and every number. It is long; use it to look
   things up
4. [docs/official_runs.md](docs/official_runs.md): why each run was made

| Folder | What is in it |
|---|---|
| `scripts/` | the programs you run; start with `fewlabel_v2.py` (training) |
| `src/kd_depth/` | code shared by the scripts: data, teacher, student, losses, scores |
| `notebooks/` | the Colab notebook for long runs |
| `results/` | one folder per run; what each name means is in `results/README.md` |
| `figures/` | the figures of the report |
| `docs/` | the proposal, the report and the list of runs |
| `tests/` | automatic tests (`make test`, about 4 min) |
| `papers/` | where the published scores we compare with come from |
| `hf/`, `hf_nc/` | model cards and licenses for Hugging Face |

<details>
<summary>All scripts</summary>

| Script | What it does |
|---|---|
| `fewlabel_v2.py` | trains the students (E1 to E4) |
| `evaluate_test.py` | scores finished runs on the test photos |
| `finetune_teacher.py` | trains the teacher on the labeled photos first |
| `measure_speed.py` | size and speed of the teacher and the students |
| `make_figures.py` | the report's figures, from `results/` |
| `qualitative.py`, `example_figure.py` | the example pictures |
| `prepare_places.py` | packs extra unlabeled photos from Places365 |
| `export_hf.py` | prepares trained models for Hugging Face |
| `run_beat.sh` | the longest runs, on your own GPU instead of Colab |
| `feasibility.py` | the first test of the idea, with speed and cost estimates |
| `fewlabel_v1.py` | an old version of `fewlabel_v2.py`, kept for reproducibility |

Every script explains its options with `--help`, except `run_beat.sh`, which explains them at its top.

</details>

## Contributing, citations and license

How experiments are tracked and models are released is in [CONTRIBUTING.md](CONTRIBUTING.md). The
models, data and methods this work builds on are in [CITATIONS.md](CITATIONS.md).

The code and the released models are under the [MIT License](LICENSE). NYU Depth V2 and Depth Anything
V2 have their own licenses; check them before any commercial use.
