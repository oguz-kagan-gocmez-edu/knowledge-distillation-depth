# Citations: code, models and data used

The code in this repository is written for this project. It builds on the following
models, libraries, datasets and methods, which must be cited in the report.

## Models and weights

- **Depth Anything V2** (teacher), loaded through Hugging Face `transformers`
  (`depth-anything/Depth-Anything-V2-{Small,Base,Large}-hf`).
  L. Yang et al., "Depth Anything V2", NeurIPS 2024.
- **MobileNetV3** encoder (ImageNet weights from `torchvision`).
  A. Howard et al., "Searching for MobileNetV3", ICCV 2019.
- **EfficientNet-B0** and **EfficientNet-B3** encoders of the `base` and `b3` students (ImageNet weights from `torchvision`).
  M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks", ICML 2019.
- **EfficientNetV2-S** encoder of the `v2s` student (ImageNet weights from `torchvision`).
  M. Tan and Q. V. Le, "EfficientNetV2: Smaller models and faster training", ICML 2021.
- **TinyViT-5M** and **TinyViT-11M** encoders of the `tinyvit` and `tinyvit11` students (ImageNet weights from `timm`).
  K. Wu et al., "TinyViT: Fast pretraining distillation for small vision transformers", ECCV 2022.
- **MobileViTv2-1.0** encoder of the `mvitv2` student (ImageNet weights from `timm`).
  S. Mehta and M. Rastegari, "Separable self-attention for mobile vision transformers", TMLR 2023.

## Data

- **NYU Depth V2**. N. Silberman et al., "Indoor segmentation and support inference from RGBD images", ECCV 2012.
- **DenseDepth training subset** (50,688 images) and its test split.
  I. Alhashim and P. Wonka, "High quality monocular depth estimation via transfer learning", arXiv:1812.11941, 2018.
- **Places365** indoor validation images (extra unlabeled images for `--extra-pool`; not redistributed here).
  B. Zhou et al., "Places: A 10 million image database for scene recognition", TPAMI 2018.
- Hugging Face parquet copy `sayakpaul/nyu_depth_v2` (only for the streaming option in `scripts/feasibility.py`).

## Methods re-implemented

- Scale-invariant log loss: D. Eigen et al., NeurIPS 2014; the factor 0.85 follows J. H. Lee et al.,
  "From big to small: Multi-scale local planar guidance for monocular depth estimation" (BTS), arXiv:1907.10326, 2019.
- Scale-and-shift-invariant loss and multi-scale gradient matching: R. Ranftl et al. (MiDaS), TPAMI 2022.
- Depthwise-separable decoder in the style of FastDepth: D. Wofk et al., ICRA 2019.
- Knowledge distillation: G. Hinton et al., arXiv:1503.02531, 2015.
- Pairwise feature distillation (`--lambda-f`): Y. Liu et al., "Structured knowledge distillation for
  semantic segmentation", CVPR 2019 (arXiv:1903.04197).
- Weight averaging (`--ema`): A. Tarvainen and H. Valpola, "Mean teachers are better role models", NeurIPS 2017.
- Strong perturbation of the student's input on unlabeled images (`--strong-aug`): Q. Xie et al.,
  "Self-training with Noisy Student improves ImageNet classification", CVPR 2020, as used in
  L. Yang et al., "Depth Anything: Unleashing the power of large-scale unlabeled data", CVPR 2024.

## Published results compared with

Only their numbers are used, read from each paper's own tables (see `papers/README.md`); none of their code is.

- D. Eigen and R. Fergus, "Predicting depth, surface normals and semantic labels with a common multi-scale
  convolutional architecture", ICCV 2015.
- I. Laina et al., "Deeper depth prediction with fully convolutional residual networks", 3DV 2016.
- H. Fu et al., "Deep ordinal regression network for monocular depth estimation" (DORN), CVPR 2018.
- J. Hu et al., "Boosting light-weight depth estimation via knowledge distillation", arXiv:2105.06143, 2021.
- F. Xue et al., "DepthART: Scaling foundation monocular depth to tiny models", ACM Multimedia 2026
  (arXiv:2607.17099).
- Eigen et al. 2014, DenseDepth, FastDepth and Depth Anything, listed above.

## Libraries

- **timm** (PyTorch Image Models), R. Wightman, https://github.com/huggingface/pytorch-image-models

PyTorch, torchvision, Hugging Face `transformers` and `datasets`, NumPy, Pillow, Matplotlib.
