---
license: mit
library_name: pytorch
pipeline_tag: depth-estimation
tags:
  - depth-estimation
  - monocular-depth
  - knowledge-distillation
  - semi-supervised
  - nyu-depth-v2
datasets:
  - nyu-depth-v2
metrics:
  - abs_rel
  - rmse
---

# Compact depth students distilled from Depth Anything V2 with few labels

Networks for **metric** monocular depth on indoor scenes, trained on NYU Depth V2 with few real
depth labels and Depth Anything V2 Small as the teacher on the unlabeled images. Three small
students (3.15M parameters) were evaluated on the test set; three larger ones (11.3M and 20.7M),
added later, only on validation (see [Larger students](#larger-students-validation-only)). They
come from a CS466 Deep Learning term project (Özyeğin University, Fall 2026); code, logs and the
report are in the [project repository](https://github.com/oguz-kagan-gocmez-edu/knowledge-distillation-depth).

| Variant | Real depth labels | Recipe | Test AbsRel ↓ | Test RMSE ↓ | Test δ1 ↑ | Same student, labels only |
|---|---|---|---|---|---|---|
| `small-1pct` | 1% (462 images) | teacher on all images + edge loss (E4) | 0.166 | 0.581 | 0.753 | 0.195 |
| `small-5pct` | 5% (2,312) | E4, teacher fades out, kept off labeled images | 0.155 | 0.553 | 0.778 | 0.166 |
| `small-25pct` | 25% (11,562) | same as `small-5pct` | 0.151 | 0.542 | 0.788 | 0.154 |

The test set is the 654 NYU Depth V2 test images, Eigen crop, 0.001–10 m, raw metric depth (no
per-image scaling). The prediction at 256×192 is upsampled to 640×480. The last column is the same
student trained on the same labels without the teacher (mean of three seeds). All three models are
seed 0, chosen on validation (1,000 images from 25 held-out rooms) before the single test run.
At 5% seed 0 was the best of three seeds; the 3-seed mean is 0.158.

For reference, the same student with all labels gets 0.150. The teacher, after its scale and
shift are fitted to each test image's real depth, gets 0.062. That number needs the real depth
at test time, so it is only an upper bound.

## Larger students (validation only)

Trained after the single test run, so they were **never evaluated on the test set**. The numbers
below are on the validation set (1,000 images from 25 held-out rooms, 256×192, no crop), which is
harder than the test set: `small-5pct` gets 0.159 there against 0.155 on test. Do not compare them
with the test table above.

| Variant | Student | Real depth labels | Recipe | Val AbsRel ↓ | Val RMSE ↓ | Val δ1 ↑ | Same student, labels only |
|---|---|---|---|---|---|---|---|
| `b3-5pct` | EfficientNet-B3, 11.28M | 5% (2,312) | as `small-5pct` + strong perturbation | 0.147 | 0.570 | 0.802 | 0.152 (3 seeds) |
| `v2s-5pct` | EfficientNetV2-S, 20.70M | 5% (2,312) | as `b3-5pct` | 0.142 | 0.568 | 0.806 | 0.145 (1 seed) |
| `v2s-100pct` | EfficientNetV2-S, 20.70M | 100% (46,248) | labels only, no teacher | 0.136 | 0.540 | 0.827 | 0.136 (this model) |

On the same validation set the small student gets 0.159 with 5% labels and 0.153 with all labels,
so `v2s-5pct` is better than the small student trained on all labels. With three seeds the
`b3-5pct` recipe gives 0.149 ± 0.002; seed 0, shared here, is the best of the three. "Strong
perturbation" means color changes and blur on the student's input for the unlabeled images, while
the teacher's target comes from the clean image, as in Depth Anything (Yang et al., CVPR 2024).

## Which variant

| Variant | Use it when |
|---|---|
| `small-1pct`, `small-5pct`, `small-25pct` | speed matters most (8.5 ms); tested results |
| `b3-5pct` | a middle ground (16.7 ms) |
| `v2s-5pct` | best accuracy with a teacher and few labels (20.7 ms) |
| `v2s-100pct` | best accuracy overall (20.7 ms); trained on all labels, no teacher |

All six have the same interface; only the name passed to `load_student` changes.

## Use

Requires `torch`, `torchvision`, `safetensors` and `huggingface_hub`.

```python
from huggingface_hub import hf_hub_download
import importlib.util

REPO = "<user>/<repo>"                     # this repository
path = hf_hub_download(REPO, "modeling.py")
spec = importlib.util.spec_from_file_location("modeling", path)
modeling = importlib.util.module_from_spec(spec)
spec.loader.exec_module(modeling)

model = modeling.load_student("small-1pct", repo_id=REPO)   # or "v2s-5pct", "b3-5pct", ...

from PIL import Image
depth = modeling.predict(model, Image.open("room.jpg"))   # HxW numpy array, meters

import matplotlib.pyplot as plt
plt.imsave("depth.png", depth, cmap="inferno_r")            # near = bright, far = dark
print(f"depth {depth.min():.2f}-{depth.max():.2f} m")
```

`model(x)` takes a `(B, 3, 192, 256)` RGB tensor in [0, 1] and returns `(B, 192, 256)` depth in
meters (0.001–10 m). `predict` resizes to 256×192 and back. `config.json` lists each variant's
student size, parameter count and validation metrics.

## Model

- **Student:** FastDepth-style encoder–decoder. The encoder is an ImageNet-pretrained backbone:
  MobileNetV3-Large for `small-*`, EfficientNet-B3 for `b3-*`, EfficientNetV2-S for `v2s-*`. The
  decoder (32 channels for `small-*`, 64 for the others) concatenates skips at strides 16, 8, 4 and
  2, each followed by a depthwise-separable conv. The output is a sigmoid scaled to 0.001–10 m.
- **Size and cost** at 256×192, batch 1, Apple M4 Pro GPU (the teacher: 24.8M parameters, 45 ms at
  its own input size):

  | Student | Parameters | GFLOPs | Latency |
  |---|---|---|---|
  | `small-*` | 3.15M | 0.74 | 8.5 ms |
  | `b3-*` | 11.28M | 2.95 | 16.7 ms |
  | `v2s-*` | 20.70M | 6.66 | 20.7 ms |
- **Training:**
  - Losses: the scale-invariant log loss (SILog) of Eigen et al. (2014) on labeled images; on all
    images, the scale- and shift-invariant L1 to the teacher's inverse depth and the multi-scale
    gradient-matching edge loss, both from MiDaS (Ranftl et al., 2022).
  - Schedule: 24k steps, batch 8, AdamW with a one-cycle schedule.
  - `small-5pct`, `small-25pct`, `b3-5pct` and `v2s-5pct`: the teacher's weight falls to 0 over
    the second half, and the teacher is off on labeled images.
  - `v2s-100pct`: real depth only, no teacher.

## Limitations

- Trained and tested only on NYU Depth V2 (indoor, Kinect, depth up to 10 m). The metric scale is
  learned from that camera and setting, so it will not transfer outdoors or to other cameras
  without fine-tuning.
- The error grows with distance; beyond about 6 m it is much higher than at close range.
- One seed per model; seed-to-seed differences are about 0.001–0.004 AbsRel.
- The `b3-*` and `v2s-*` models have validation results only.
- Not meant for safety-critical use.

## License and terms

- These weights and the code are released under the MIT license (`LICENSE`).
- The MIT license covers this work only. The data and weights it was built from keep their own
  terms, so check them before any commercial use:
  - **Teacher:** Depth Anything V2 Small, Apache-2.0. It was not modified or redistributed; its
    relative depth on the training images was the training target.
  - **Data:** NYU Depth V2 (Silberman et al.), in the DenseDepth copy of the training set
    (Alhashim and Wonka). The dataset has no explicit license and is intended for research.
  - **ImageNet initialization:** the backbone starts from the torchvision ImageNet weights.
    ImageNet's terms of access limit the images to non-commercial research.
  - `v2s-100pct` was trained without any teacher.
- The Base and Large Depth Anything V2 teachers (CC-BY-NC-4.0) were **not** used for these weights.

## Citation

These models build on the following papers: [Depth Anything V2](https://arxiv.org/abs/2406.09414), [Depth Anything](https://arxiv.org/abs/2401.10891), [MiDaS](https://arxiv.org/abs/1907.01341), [Eigen et al.](https://arxiv.org/abs/1406.2283), [FastDepth](https://arxiv.org/abs/1903.03273), [DenseDepth](https://arxiv.org/abs/1812.11941), [MobileNetV3](https://arxiv.org/abs/1905.02244), [EfficientNet](https://arxiv.org/abs/1905.11946), [EfficientNetV2](https://arxiv.org/abs/2104.00298). NYU Depth V2 (Silberman et al., ECCV 2012) is not on arXiv.

If you use these models, please cite the works they build on:

```bibtex
@inproceedings{yang2024depthanythingv2,
  title     = {Depth Anything V2},
  author    = {Yang, Lihe and Kang, Bingyi and Huang, Zilong and Zhao, Zhen and Xu, Xiaogang and Feng, Jiashi and Zhao, Hengshuang},
  booktitle = {NeurIPS},
  year      = {2024}
}
@inproceedings{eigen2014depth,
  title     = {Depth Map Prediction from a Single Image using a Multi-Scale Deep Network},
  author    = {Eigen, David and Puhrsch, Christian and Fergus, Rob},
  booktitle = {NeurIPS},
  year      = {2014}
}
@article{ranftl2022midas,
  title     = {Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-Shot Cross-Dataset Transfer},
  author    = {Ranftl, Ren{\'e} and Lasinger, Katrin and Hafner, David and Schindler, Konrad and Koltun, Vladlen},
  journal   = {IEEE TPAMI},
  year      = {2022}
}
@inproceedings{yang2024depthanything,
  title     = {Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data},
  author    = {Yang, Lihe and Kang, Bingyi and Huang, Zilong and Xu, Xiaogang and Feng, Jiashi and Zhao, Hengshuang},
  booktitle = {CVPR},
  year      = {2024}
}
@inproceedings{silberman2012nyu,
  title     = {Indoor Segmentation and Support Inference from {RGBD} Images},
  author    = {Silberman, Nathan and Hoiem, Derek and Kohli, Pushmeet and Fergus, Rob},
  booktitle = {ECCV},
  year      = {2012}
}
@article{alhashim2018densedepth,
  title     = {High Quality Monocular Depth Estimation via Transfer Learning},
  author    = {Alhashim, Ibraheem and Wonka, Peter},
  journal   = {arXiv:1812.11941},
  year      = {2018}
}
@inproceedings{howard2019mobilenetv3,
  title     = {Searching for {MobileNetV3}},
  author    = {Howard, Andrew and Sandler, Mark and Chu, Grace and Chen, Liang-Chieh and Chen, Bo and Tan, Mingxing and Wang, Weijun and Zhu, Yukun and Pang, Ruoming and Vasudevan, Vijay and Le, Quoc V. and Adam, Hartwig},
  booktitle = {ICCV},
  year      = {2019}
}
@inproceedings{tan2019efficientnet,
  title     = {{EfficientNet}: Rethinking Model Scaling for Convolutional Neural Networks},
  author    = {Tan, Mingxing and Le, Quoc V.},
  booktitle = {ICML},
  year      = {2019}
}
@inproceedings{tan2021efficientnetv2,
  title     = {{EfficientNetV2}: Smaller Models and Faster Training},
  author    = {Tan, Mingxing and Le, Quoc V.},
  booktitle = {ICML},
  year      = {2021}
}
@inproceedings{wofk2019fastdepth,
  title     = {{FastDepth}: Fast Monocular Depth Estimation on Embedded Systems},
  author    = {Wofk, Diana and Ma, Fangchang and Yang, Tien-Ju and Karaman, Sertac and Sze, Vivienne},
  booktitle = {ICRA},
  year      = {2019}
}
```
