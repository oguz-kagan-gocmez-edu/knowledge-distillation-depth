---
license: cc-by-nc-4.0
library_name: pytorch
pipeline_tag: depth-estimation
tags:
  - depth-estimation
  - monocular-depth
  - knowledge-distillation
  - semi-supervised
  - nyu-depth-v2
  - non-commercial
datasets:
  - nyu-depth-v2
metrics:
  - abs_rel
  - rmse
---

# Depth students distilled from Depth Anything V2 Base (non-commercial)

> **Non-commercial use only.** These weights were trained with
> [Depth Anything V2 Base](https://huggingface.co/depth-anything/Depth-Anything-V2-Base) as the teacher,
> which is licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The weights in
> this repository are therefore released under the same license, CC BY-NC 4.0 (full text in `LICENSE`).
> For commercial use, see the MIT-licensed students trained with the Apache-2.0 Small teacher in
> [oguzkagangocmez/kd-depth-students](https://huggingface.co/oguzkagangocmez/kd-depth-students).

Networks for **metric** monocular depth on indoor scenes, trained on NYU Depth V2 with few real depth
labels and Depth Anything V2 Base as the teacher on the unlabeled images. They come from a CS466 Deep
Learning term project (Özyeğin University, Fall 2026); code, logs and the report are in the
[project repository](https://github.com/oguz-kagan-gocmez-edu/knowledge-distillation-depth).
They were trained after the project's single test-set evaluation, so they have **validation results
only**.

| Variant | Student | Real depth labels | Recipe | Val AbsRel ↓ | Val RMSE ↓ | Val δ1 ↑ | Same student, Small teacher |
|---|---|---|---|---|---|---|---|
| `v2s-5pct-tbase` | EfficientNetV2-S, 20.70M | 5% (2,312) | teacher fades out, off on labeled images, strong perturbation | TBD | TBD | TBD | 0.142 |

Validation: 1,000 images from 25 rooms held out of training, 256×192, raw metric depth (no per-image
scaling). Lower AbsRel is better. Training is the same as in the MIT repository: the scale-invariant
log loss of Eigen et al. (2014) on labeled images, and the scale- and shift-invariant and
gradient-matching losses of MiDaS (Ranftl et al., 2022) to the teacher. Strong perturbation, as in
Depth Anything (Yang et al., CVPR 2024), means color changes and blur on the student's input for the
unlabeled images, while the teacher's target comes from the clean image.

## Use

Same interface as the MIT repository; only the repository id and the variant name change.

```python
from huggingface_hub import hf_hub_download
import importlib.util

REPO = "oguzkagangocmez/kd-depth-students-nc"                  # this repository
path = hf_hub_download(REPO, "modeling.py")
spec = importlib.util.spec_from_file_location("modeling", path)
modeling = importlib.util.module_from_spec(spec)
spec.loader.exec_module(modeling)

model = modeling.load_student("v2s-5pct-tbase", repo_id=REPO)

from PIL import Image
depth = modeling.predict(model, Image.open("room.jpg"))   # HxW numpy array, meters
```

## License and attribution

- **Weights:** [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (`LICENSE`). Non-commercial
  use only; if you share them or models adapted from them, keep this notice and the license.
- **Code** (`modeling.py`): MIT, as in the project repository.
- **Teacher, attributed as required by CC BY-NC 4.0:** *Depth Anything V2 Base* by Lihe Yang, Bingyi Kang,
  Zilong Huang, Zhen Zhao, Xiaogang Xu, Jiashi Feng and Hengshuang Zhao (HKU and TikTok),
  <https://huggingface.co/depth-anything/Depth-Anything-V2-Base>, licensed under CC BY-NC 4.0, provided
  "as is" without warranties (see Section 5 of the license).
- **What was changed:** the teacher was not modified or redistributed. Its relative depth on NYU Depth V2
  training images was used as a training target for a different, smaller network (an EfficientNetV2-S
  encoder with a FastDepth-style decoder), which also learned metric depth from real labels. Because the
  student was trained to reproduce the teacher's outputs, these weights are treated as adapted from it
  and carry its license.
- **No endorsement:** the authors of Depth Anything V2 have not reviewed or endorsed these models.
- **Other inherited terms:** NYU Depth V2 (Silberman et al.), in the DenseDepth copy of the training set
  (Alhashim and Wonka), has no explicit license and is intended for research; the encoder starts from
  torchvision's ImageNet weights, whose images ImageNet's terms of access limit to non-commercial research.
- **No warranty:** provided as is, for research and teaching. Not meant for safety-critical use.

## Limitations

- Trained and evaluated only on NYU Depth V2 (indoor, Kinect, up to 10 m); the metric scale will not
  transfer to other cameras or outdoor scenes without fine-tuning.
- Validation results only, one seed.

## Citation

These models build on the following papers: [Depth Anything V2](https://arxiv.org/abs/2406.09414), [Depth Anything](https://arxiv.org/abs/2401.10891), [MiDaS](https://arxiv.org/abs/1907.01341), [Eigen et al.](https://arxiv.org/abs/1406.2283), [FastDepth](https://arxiv.org/abs/1903.03273), [DenseDepth](https://arxiv.org/abs/1812.11941), [EfficientNetV2](https://arxiv.org/abs/2104.00298). NYU Depth V2 (Silberman et al., ECCV 2012) is not on arXiv.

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
@inproceedings{tan2021efficientnetv2,
  title     = {{EfficientNetV2}: Smaller Models and Faster Training},
  author    = {Tan, Mingxing and Le, Quoc V.},
  booktitle = {ICML},
  year      = {2021}
}
```
