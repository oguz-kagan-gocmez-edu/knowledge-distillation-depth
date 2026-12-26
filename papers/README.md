# Papers behind the published-model comparison

These are the papers whose NYU Depth V2 numbers are compared with this project's students (report,
Section 5.15 and Table 7). Every number below was read from the paper's own table, so it can be
checked against the source.

The PDFs are **not** in the repository. Five of the six are under arXiv's default license, which only
lets arXiv distribute them; the Hu et al. paper is CC BY 4.0. Run `papers/fetch.sh` to download all
six into this folder (`papers/*.pdf` is ignored by git).

| Paper | arXiv | License | Taken from |
|---|---|---|---|
| Eigen et al., NeurIPS 2014 | [1406.2283](https://arxiv.org/abs/1406.2283) | arXiv default | Table 1 (NYU) |
| DenseDepth, Alhashim and Wonka, 2018 | [1812.11941](https://arxiv.org/abs/1812.11941) | arXiv default | Table 1; also the numbers it quotes for Eigen and Fergus, Laina et al. and DORN |
| FastDepth, Wofk et al., ICRA 2019 | [1903.03273](https://arxiv.org/abs/1903.03273) | arXiv default | Table I |
| Hu et al., knowledge distillation, 2021 | [2105.06143](https://arxiv.org/abs/2105.06143) | CC BY 4.0 | Tables 2 and 3 |
| Depth Anything, Yang et al., CVPR 2024 | [2401.10891](https://arxiv.org/abs/2401.10891) | arXiv default | Table 3 (fine-tuned on NYU) |
| DepthART, Xue et al., 2026 | [2607.17099](https://arxiv.org/abs/2607.17099) | arXiv default | Table 2 (metric, fine-tuned on NYU) |

## Numbers on the NYU Depth V2 test set

Metric depth, no per-image scaling, as reported by each paper. Resolution, crop and how RMSE is
averaged differ between papers (this project averages RMSE per image), so the comparison is not
strict.

| Model | Parameters | Training data | AbsRel ↓ | RMSE ↓ | δ1 ↑ |
|---|---|---|---|---|---|
| Eigen et al. 2014 (coarse + fine) | – | all NYU labels | 0.215 | 0.907 | 0.611 |
| Eigen and Fergus 2015 | – | all NYU labels | 0.158 | 0.641 | 0.769 |
| FastDepth (MobileNet) | 3.9M | all NYU labels | – | 0.604 | 0.771 |
| Laina et al. 2016 (ResNet-50) | 60.6M | all NYU labels | 0.127 | 0.573 | 0.811 |
| DenseDepth (DenseNet-169) | 42.6M | all NYU labels | 0.123 | 0.465 | 0.846 |
| Hu et al. 2021 (MobileNetV2 student) | 1.7M | all NYU labels + unlabeled ScanNet | 0.131 | 0.482 | 0.837 |
| DORN (ResNet-101) | 110M | all NYU labels | 0.115 | 0.509 | 0.828 |
| DepthART-S | 6.0M | large-scale distillation, then NYU fine-tuning | – | 0.340 | 0.924 |
| Depth Anything, ViT-L fine-tuned on NYU | ~335M | large-scale pretraining, then NYU fine-tuning | 0.056 | 0.206 | 0.984 |
| **This project, small student (E1)** | 3.15M | all NYU labels | 0.150 | 0.526 | 0.794 |
| **This project, small student (E4)** | 3.15M | 1% of NYU labels + Depth Anything V2 Small teacher | 0.169 | 0.580 | 0.754 |

Parameter counts: DenseDepth from its own paper; FastDepth, Laina et al. and DORN as reported in Hu et al., Tables 2 and 3.
