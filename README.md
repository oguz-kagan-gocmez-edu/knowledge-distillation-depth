# Small and Fast Depth Estimation with Few Labels

[![CI](https://github.com/oguz-kagan-gocmez-edu/knowledge-distillation-depth/actions/workflows/ci.yml/badge.svg)](https://github.com/oguz-kagan-gocmez-edu/knowledge-distillation-depth/actions/workflows/ci.yml)

CS466 Deep Learning (Fall 2026) term project, Özyeğin University. Author: Oğuz Kağan Göçmez.

The goal is to predict the distance of every pixel, in meters, from one photo of a room. Training this
needs photos with measured depth ("labels"), which are slow to collect. So a small network, the
**student**, also learns from a large pretrained network, the **teacher** (Depth Anything V2), on photos
without labels. The question is when the teacher really helps, and when it does not.

**[Report (PDF)](docs/report/report.pdf)** · [Supplement (LaTeX)](docs/report/supplementary.tex) ·
[All results](results/README.md) · [Trained models](https://huggingface.co/oguzkagangocmez/kd-depth-students)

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

The teacher mostly improves the **shape** of the depth map, and the gain comes from the **unlabeled**
photos. Real distances still have to come from the labels.

## The four recipes

The student (MobileNetV3-Large, 3.15M parameters) is trained on NYU Depth V2 in four ways:

| Name | In the code | The student learns from |
|---|---|---|
| **E1** | `gt` | labels only (the baseline) |
| **E2** | `gt_t` | labels + teacher, on the labeled photos only |
| **E3** | `semi` | labels + teacher, on all photos |
| **E4** | `semi_edge` | E3 + an extra term for sharp object edges |

Two changes help when there are more labels: *teacher decay* (the teacher fades out in the second half
of training) and *GT mask* (the teacher is ignored on photos that have a label).

## Try a trained model

No dataset or GPU needed.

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

The models only know indoor rooms up to 10 m. All six models and their scores are in the
[model card](https://huggingface.co/oguzkagangocmez/kd-depth-students).

## Run the code

Needs Python 3.12 or newer.

```bash
git clone https://github.com/oguz-kagan-gocmez-edu/knowledge-distillation-depth.git
cd knowledge-distillation-depth
pip install -e ".[dev,vit]"
make smoke      # runs the training scripts on small made-up images, no dataset needed
```

For real training, download [NYU Depth V2 from Kaggle](https://www.kaggle.com/datasets/soumikrakshit/nyu-depth-v2)
(4.4 GB) and unzip it into `data/`, so that `data/nyu_data/data/nyu2_train.csv` exists. Then:

```bash
python scripts/fewlabel_v2.py --quick     # a first try, ~3 min
python scripts/fewlabel_v2.py             # E1 to E4, 5,000 photos, 5% labeled, ~40 min on an M4 Pro
```

The runs of the report use all 46,248 photos and a GPU. They were made with
[`notebooks/colab_run.ipynb`](notebooks/colab_run.ipynb) and are listed in
[docs/official_runs.md](docs/official_runs.md). For example, E1 and E4 with 1% labels and three seeds:

```bash
python scripts/fewlabel_v2.py --pool -1 --labeled 1% --recipes gt,semi_edge --seeds 0,1,2 \
  --steps 24000 --eval-every 3000 --ckpt-dir checkpoints/my_run --out results/my_run
python scripts/evaluate_test.py --ckpt-dir checkpoints/my_run --out results/test_my_run
```

Settings are chosen on the validation rooms only, never on the 654 test photos.

## Folders

| Folder | What is in it |
|---|---|
| `scripts/` | the programs: `fewlabel_v2.py` trains, `evaluate_test.py` tests, `finetune_teacher.py` fine-tunes the teacher, `make_figures.py` draws the figures (`--help` explains the rest) |
| `src/kd_depth/` | shared code: data, teacher, student, losses, metrics |
| `notebooks/` | the Colab notebook for long runs |
| `results/` | one folder per run, each with a `report.json` |
| `figures/`, `docs/` | figures, proposal, report, slides and the list of runs |
| `tests/` | automatic tests (`make test`, about 4 min) |
| `papers/`, `hf/` | sources of the published scores, and the Hugging Face model card |

## Citations and license

The models, data and methods this work builds on are in [CITATIONS.md](CITATIONS.md). The code and the
released models are under the [MIT License](LICENSE). NYU Depth V2 and Depth Anything V2 have their own
licenses.
