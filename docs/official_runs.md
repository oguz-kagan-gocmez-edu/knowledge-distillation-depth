# Official runs

The plan for the runs that go into the report. It follows the proposal (E1–E6, 63k steps,
3 seeds for the main comparison). One change comes from the pilot (`results/long_e1_e3`):
**1% labels is a second main comparison point, also with 3 seeds.** In the pilot the teacher
helped by ~11% at 0.5% and 1%, but not at 5%. So the report needs both points to show where
distillation helps and where it stops helping.

## Shared settings

- Full pool (46,248 images), validation **1,000** images from 25 held-out rooms. The pilot used
  300, and its numbers moved by ±0.01 between evaluations.
- 24,000 steps (63,000 for `main_1_5`), evaluation every 3,000 steps, checkpoint every 1,000.
- Every report has the best checkpoint (`mean`) and the final step (`mean_last`), with AbsRel,
  RMSE, δ1–δ3 and log10.
- Model selection: the best checkpoint on validation is the main model (early stopping), and
  the final-step model is reported next to it. Both are kept in `.done.pt` since PR #10.
- The 654-image test set is used once, at the end, on both models. Validation numbers are only
  used to compare recipes and pick checkpoints.

## Runs (Colab L4, one notebook run per group)

Each group is a preset in `notebooks/colab_run.ipynb`: set `RUN_NAME` to it and **Run all**.
From `main_5_short` on, every group uses **24k steps** (see "Why `fix_1`" below). At ~0.07 s/step
a 24k-step E4 run takes ~30 min and an E1 run ~20 min (the base student takes longer). Two
notebooks with **different** `RUN_NAME`s can run at the same time on two L4 sessions.

| `RUN_NAME` | What | Steps | Runs | ~Hours | Status |
|---|---|---|---|---|---|
| `main_1_5` | E1 vs E4 at 1% and 5%, seeds 0,1,2 (4 runs rerun to keep weights) | 63k | 12 | 15 | done (`results/main_1_5`) |
| `fix_1_short` | E1 vs E4 at 1%, seeds 0,1,2 | 24k | 6 | 2.5 | done |
| `main_5_short` | E1 vs E4 at 5%, seeds 0,1,2 (same schedule as `fix_1_short`) | 24k | 6 | 2.5 | done |
| `subsets_1_k1`, `subsets_1_k2` | E1 vs E4 at 1% on two other labeled subsets (`--label-subset`) | 24k | 4 | 2 | done |
| `ablation_1_5` | E2, E3 at 1% and 5% | 24k | 4 | 2 | done |
| `budgets_25_100` | E5: E1 vs E4 at 25% and 100% | 24k | 4 | 2 | done |
| `students_1_tiny`, `students_1_base` | E6: E1 vs E4 at 1% with ~1M and ~4M students | 24k | 4 | 2.5 | done |
| `fix_1_decay` | optional: E4 at 1%, teacher weight falls to 0 over the second half | 63k | 3 | 4 | done after the test set, validation only: worse (best 0.178 ± 0.007, final 0.220 ± 0.026) |
| `decay_1_5_25` | E4 at 1%, 5% and 25% with `--teacher-decay 0.5`: does the decay remove the harm with many labels? | 24k | 3 | 1.5 | done |
| `decay_100` | E4 at 100% with `--teacher-decay 0.5`, to complete the budget table | 24k | 1 | 0.5 | done |
| `gtmask_decay` | E4 + decay at 1–100% with `--pool-gt --lambda-t-lab 0`: real depth on every labeled image in the batch, teacher only on unlabeled ones | 24k | 4 | 1.5 | done |
| `gtmask_seeds` | `gtmask_decay` at 5% and 25% with seeds 1 and 2 | 24k | 4 | 1.5 | done |
| `e1_25_seeds` | E1 at 25% with seeds 1 and 2, the baseline for `gtmask_seeds` at 25% | 24k | 2 | 0.7 | done |
| `floor_1_5` | E4 + decay at 1% and 5%, teacher weight falls to 0.25 instead of 0 (`--teacher-floor 0.25`); validation only | 24k | 2 | 1 | done (not on the test set) |
| `student_base_100` | E1 at 100% with the base student (EfficientNet-B0, 4.23M); validation only | 24k | 1 | 0.5 | done (not on the test set) |
| `student_base_25` | E4 + decay + GT mask at 25% with the base student; validation only | 24k | 1 | 0.5 | done (not on the test set) |
| `teacher_base_1_5` | E4 at 1% and 5% with Depth Anything V2 Base (97.5M) as the teacher; validation only | 24k | 2 | 1.5 (+ teacher pass) | done (not on the test set) |
| `teacher_large_1_5` | E4 at 1% and 5% with Depth Anything V2 Large (335M) as the teacher; validation only | 24k | 2 | 1.5 (+ teacher pass) | done (not on the test set) |
| `ema_1_5` | E4 at 1% and 5% with an average of the weights (`--ema 0.999`) and a 10× lower encoder learning rate (`--enc-lr 0.1`); validation only | 24k | 2 | 1.5 | done: worse (0.194 at 1%, 0.186 at 5%) |
| `strongaug_1_5` | E4 at 1% and 5% with strong color perturbation and blur on the student's input for unlabeled images (`--strong-aug`); validation only | 24k | 2 | 1.5 | done: 0.176 at 1% (same), 0.164 at 5% (better) |
| `ema_only_1_5` | as `ema_1_5` but with the normal encoder learning rate, to see EMA on its own; validation only | 24k | 2 | 1.5 | done: 0.176 at 1% (same), 0.166 at 5% (better) |
| `strongaug_decay_5` | `gtmask_decay` at 5% with `--strong-aug`, seeds 0, 1, 2; validation only | 24k | 3 | 2.5 | done: 0.159±0.001 (about −2% vs `gtmask_decay`) |
| `places_1_5` | E4 at 1% and 5% with ~16K extra unlabeled indoor images from Places365 (`--extra-pool`, made by `scripts/prepare_places.py`); validation only | 24k | 2 | 1.5 (+ teacher pass on the extra images) | done: 0.177 at 1% (same), 0.164 at 5% (better) |
| `places_decay_5` | `strongaug_decay_5` with the Places365 images of `places_1_5` (`--extra-pool`), seeds 0, 1, 2; validation only | 24k | 3 | 2.5 | done: 0.159 ± 0.001 (same as `strongaug_decay_5`) |
| `b3_e1_100`, `v2s_e1_100` | E1 at 100% with the b3 (EfficientNet-B3, 11.3M) and v2s (EfficientNetV2-S, 20.7M) students: the students' own ceiling; validation only | 24k | 2 | 1.5–2 | done: 0.144 and 0.136 (small student 0.153) |
| `b3_e4_1_5_tsmall`, `v2s_e4_1_5_tsmall` | E4 at 1% and 5% with the b3 and v2s students, Small teacher; validation only | 24k | 4 | 3–4 | done: b3 0.165 and 0.160, v2s 0.161 and 0.151 (small student 0.176, 0.170) |
| `b3_e4_1_5_tbase`, `v2s_e4_1_5_tbase` | as above with Depth Anything V2 Base (97.5M) as the teacher; validation only | 24k | 4 | 3–4 | dropped (see the outcome below) |
| `b3_e1_1_5` | E1 at 1% and 5% with the b3 student, the baseline for its E4 runs; validation only | 24k | 2 | 1–1.5 | done: 0.183 and 0.154 |
| `b3_best_5` | `strongaug_decay_5` with the b3 student, seed 0; validation only | 24k | 1 | 0.7 | done: 0.147 (small student 0.159) |
| `b3_best_5_seeds`, `b3_e1_5_seeds` | `b3_best_5` and E1 at 5% with b3, seeds 1 and 2; validation only | 24k | 4 | 2.5 | done: with seed 0, best recipe 0.149 ± 0.002 and E1 0.152 ± 0.001 (−2%) |
| `v2s_best_5`, `v2s_e1_1_5` | the best 5% recipe, and E1 at 1% and 5%, with the v2s student; validation only | 24k | 3 | 2.5 | done: best recipe 0.142; E1 0.175 and 0.145 |
| `hp_lt_025`, `hp_lt_05`, `hp_lt_2` | E4 at 1% with teacher weight λ_t 0.25, 0.5 and 2 instead of 1; validation only | 24k | 3 | 1–1.5 | done: 0.195, 0.185, 0.180 (λ_t 1: 0.177) |
| `hp_lr_2e4`, `hp_lr_1e3` | E1 and E4 at 1% with peak learning rate 2e-4 and 1e-3 instead of 5e-4; validation only | 24k | 4 | 1.5–2 | done: E1 0.207 and 0.198, E4 0.181 and 0.175 (5e-4: 0.198, 0.177) |
| `hp_le_1` | E4 at 1% with edge weight λ_e 1 instead of 0.5; validation only | 24k | 1 | 0.5 | done: 0.179 (λ_e 0.5: 0.177) |
| `feat5_1_5`, `feat20_1_5` | E4 at 1% and 5% with feature distillation (`--lambda-f` 5 and 20); validation only | 24k | 4 | 2–3 (+ one teacher pass) | done: 0.175 and 0.177 at 1%, 0.169 and 0.165 at 5% (E4: 0.176, 0.170) |
| `feat20_5_seeds` | `feat20_1_5` at 5% with seeds 1 and 2; validation only | 24k | 2 | 1 | done: 0.166 ± 0.001 over seeds 0–2 |
| `tinyvit_1_5`, `base_5` | E1 and E4 at 1% and 5% with a vision transformer student (TinyViT-5M, 5.2M), and E1 and E4 at 5% with the base student (EfficientNet-B0, 4.2M); validation only | 24k | 6 | 3–4 | done: TinyViT E1 0.174 and 0.147, E4 0.162 and 0.155; base at 5%: E1 0.159, E4 0.166 |
| `vit_reg` | TinyViT E4 at 1% with `--ema 0.999` (`tinyvit_ema_1`), and the best 5% recipe with TinyViT (`tinyvit_best_5`); validation only | 24k | 2 | 1 | done: 0.162 (final 0.164, without EMA 0.178) and 0.142 |
| `vit_seeds` | `tinyvit_best_5` and TinyViT E1 at 5% with seeds 1 and 2 (`tinyvit_best_5_seeds`, `tinyvit_e1_5_seeds`); validation only | 24k | 4 | 2 | done: best recipe 0.140 ± 0.001, E1 0.147 ± 0.001 over seeds 0–2 |
| `vit_1_final` | TinyViT at 1%: E4 + EMA and E1 with seeds 1 and 2 (`tinyvit_ema_1_seeds`, `tinyvit_e1_1_seeds`), and E4 + EMA with the fine-tuned metric teacher (`tinyvit_ftm_ema_1`); validation only | 6k + 24k | 5 | ~3 (incl. one fine-tuning and one pass over the pool) | done: E4 + EMA 0.163 ± 0.001 (final 0.165), E1 0.174 ± 0.001 over seeds 0–2; with the fine-tuned metric teacher 0.145 (final 0.145) |
| `vit11` | TinyViT-11M (`--student tinyvit11`, 10.9M, the size of b3): E1 at 1% and 5% (`tinyvit11_e1_1_5`), E4 + EMA at 1% (`tinyvit11_ema_1`) and the best 5% recipe (`tinyvit11_best_5`); validation only | 24k | 4 | ~4–5 | cancelled: no GPU time left |
| `mvit` | MobileViTv2-1.0 (`--student mvitv2`, 4.6M, the size of TinyViT-5M): the same four runs (`mvitv2_e1_1_5`, `mvitv2_ema_1`, `mvitv2_best_5`); validation only | 24k | 4 | ~3–4 | cancelled: no GPU time left |
| `beat_small` | the small student with all labels, 48k steps, EMA and mirror-image validation (`--flip-eval`): labels only (`small_long_100`) and E4 from the teacher fine-tuned on all labels, in meters (`small_ftm_100`); validation only | 24k + 48k | 1 + 2 | ~3 (incl. fine-tuning the teacher on all labels and one pass over the pool) | done: teacher itself 0.090; `small_long_100` 0.152 (repeat 0.153), `small_ftm_100` 0.148 |
| `beat_small_seeds` | both runs of `beat_small` with seeds 1 and 2 (`small_long_100_seeds`, `small_ftm_100_seeds`), to check the small gain of the teacher at seed 0; validation only | 48k | 4 | ~9–12 | done: over seeds 0–2 E1 0.149 ± 0.002, E4 with the metric teacher 0.149 ± 0.001, no gain |
| `beat_v2s` | the same two runs with the v2s student (`v2s_long_100`, `v2s_ftm_100`); validation only | 48k | 2 | ~4 | done: `v2s_long_100` 0.135, `v2s_ftm_100` 0.132 (one seed) |
| `finetuned` | the teacher fine-tuned to metric depth on the same 1% and 5% labels (`scripts/finetune_teacher.py`), then E4 from it with the teacher in meters (`ftm_*`) or shape only (`fts_*`); validation only | 6k + 24k | 2 + 4 | 3–4 (+ two passes over the pool) | done: `ftm` 0.162 and 0.155, `fts` 0.166 and 0.155 (E4: 0.176, 0.170) |
| `tbase_v2s` | the v2s student with the Base teacher: the best 5% recipe (`v2s_best_5_tbase`) and E4 at 1% and 5% (`v2s_e4_1_5_tbase`); validation only | 24k | 3 | 2.5–3 | done: best recipe 0.142, E4 0.162 and 0.151 (Small teacher: 0.142, 0.161, 0.151); not released |
| `reg_1_aug` | E1 vs E4 at 1% with `--aug` (random zoom-in crop with depth divided by the zoom, color jitter) | 24k | 2 | 1 | done |
| `reg_1_wd` | E1 vs E4 at 1% with weight decay 0.01 instead of 1e-4 | 24k | 2 | 1 | done |
| `reg_1_drop` | E1 vs E4 at 1% with channel dropout 0.2 before the decoder head | 24k | 2 | 1 | done |

The main table of the report uses `fix_1_short` (1%) and `main_5_short` (5%). `main_1_5` stays in
the report as the long-training result that shows the late degradation.

**Why `fix_1`:** in `main_1_5`, E4 at 1% reached 0.181–0.184 AbsRel by 12k–45k steps on every
seed, but two seeds then got worse (final 0.199 and 0.212) while the predicted scale drifted.
`fix_1` checks whether lowering the teacher weight late in training, or stopping earlier, keeps
the gain until the end. If one of them works, the remaining groups use it.
Result (`fix_1_short`, 3 seeds): E1 at 24k is the same as at 63k (best 0.199, final 0.200 ± 0.001),
while E4 at 24k gives best 0.176 / RMSE 0.705 / δ1 0.725 and final 0.181 ± 0.003 (63k: 0.182 and
0.196 ± 0.011). With the same schedule the teacher lowers AbsRel by 11.2% (best) and 9.5% (final step).
So shorter training fixes the late degradation of E4 without helping E1, and the remaining groups
use 24k steps.

**Why `subsets_1`:** the three seeds of `main_1_5` share the same labeled images, so their spread
only measures training noise. Other subsets show how much the choice of labeled images matters.

## Test set

At the end, set `RUN_NAME = None` and `EVAL_RUNS` to the groups for the report, then **Run all**.
`scripts/evaluate_test.py` evaluates the best and the final model of every run on the 654 test
images (Eigen crop, 10 m cap). It reports raw metrics, metrics after median scaling (structure
only) and AbsRel/RMSE by distance (< 3 m, 3–6 m, > 6 m).

## Order

1. `main_5_short`
2. `subsets_1_k1`, `subsets_1_k2`
3. `ablation_1_5`, `budgets_25_100`, `students_1_tiny`, `students_1_base`
4. `fix_1_decay` if there is time
5. Test set: done once after all training groups (`results/test_final`), then for the two seed
   groups (`results/test_seeds`)
6. Analysis: AbsRel against epochs over the labeled images, from the validation curves (no new runs)

After each group: copy `results/<RUN_NAME>/` from Drive into the repo, open a PR,
and add the summary to the group's experiment issue. Keep `checkpoints/` on Drive.

**Why `reg_1`:** at 1% labels E1 memorizes its 462 images (training SILog ~0.05 while validation
stops improving). These groups compare the usual regularizers with the teacher, one at a time, so
the report can show how much each one helps and whether they add to the teacher's gain. Compare
with `fix_1_short` seed 0. `--aug` follows Eigen et al. (2014) for the zoom and Depth Anything for
perturbing only the student's input; rotation is left out because it would leave empty corners in
the teacher target. All three options keep the old run signatures when left at their defaults.

**Why `gtmask_decay`:** in E3/E4 the batch is 4 labeled images plus 4 drawn from the whole pool.
Until now the real depth of pool images was not used even when they were labeled, and the teacher
loss was applied to every image. So at 100% labels E4 saw 4 labeled images per step against 8 for
E1, and the teacher pulled against the real depth on every labeled pixel. `--pool-gt` uses the
real depth of every labeled image in the batch and `--lambda-t-lab 0` turns the teacher off on
them (Hu et al. use 0.1 there). Compare with `decay_1_5_25` and `decay_100`. At 100% every image
is labeled, so the teacher is off entirely and the run should match E1: a sanity check.

**Why `gtmask_seeds`:** `gtmask_decay` gave the best 5% and 25% results (0.159 and 0.154), but
with one seed and 1–3% below E4 + decay. Seeds 1 and 2 give a 3-seed mean to compare with E1 at
5% (`main_5_short`, 0.166 ± 0.001). The labeled subset stays the same (it depends on `--seed`, not
`--seeds`), as in `main_5_short`. Run after the test set (`test_final`), with settings fixed
before it; evaluated on the test set in `test_seeds`.

**Why `e1_25_seeds`:** at 100% labels `gtmask_decay` turns the teacher off on every image, so it
trains like E1: the training loss matches E1 to the third decimal at every evaluation and the
teacher loss stays at 0. Its validation AbsRel still ends at 0.157 against 0.153 for E1, only
because the batches come in another order. So one seed can move AbsRel by ~0.003 (~2%) at 25–100%,
and the 25% results (E1 0.156, E4 + decay 0.159, GT mask 0.154) cannot be told apart yet. E1 at 25%
has one seed; these two runs give it a 3-seed mean next to `gtmask_seeds`. The two groups can run at
the same time on two sessions. Run after the test set, like `gtmask_seeds`.

**Why `floor_1_5`:** with `--teacher-decay 0.5` the teacher weight falls to 0, and at 1% the
student starts to memorize again once the teacher is gone (training SILog 0.162 → 0.098, validation
AbsRel 0.175 → 0.183 at the last step). This run asks whether the harm comes from removing the
teacher completely or from lowering its weight: the weight falls from 1 to 0.25 over the second half
and stays there. Baselines on validation (best checkpoint, seed 0 or 3-seed mean): E4 0.176 at 1% and
0.170 at 5% (`fix_1_short`, `main_5_short`), E4 + decay 0.175 and 0.163 (`decay_1_5_25`). Compare
the best and the last-step validation AbsRel, and the training SILog, teacher loss and validation
SILog in the log. Run after the test set and decided on validation only; it is not evaluated on the
test set. If it helps, check 0.1 and 0.5 before drawing a conclusion.

**Why `student_base_100` and `student_base_25`:** at 1% the base student is barely better than the
small one (E4 0.174 vs 0.176), since there the limit is the labels, not the model. With many labels
capacity may matter more. These two runs use the best setting per budget (E1 at 100%, E4 + decay +
GT mask at 25%) with the base student; compare with the small student on validation (E1 0.153 at
100%, `budgets_25_100`; 0.155 ± 0.001 at 25%, `gtmask_decay` and `gtmask_seeds`; seed 0: 0.154).

**Why `teacher_base_1_5` and `teacher_large_1_5`:** does a larger teacher teach the small student
more? Same E4 setting as `fix_1_short` and `main_5_short` (small teacher, seed 0), with only
`--teacher` changed. The first run of each preset computes the teacher's outputs for the pool and
validation once (about 5 GB on Drive per teacher; Large takes the longest). The summary's
"teacher (opt.)" line gives each teacher's aligned validation reference (small: 0.110). Base and
Large are CC-BY-NC-4.0 (Small is Apache-2.0): students trained from them should be shared for
non-commercial use only.

These four presets run after the test set and are decided on validation. If a model from them is
shared or reported with test numbers, say that it was evaluated after the main test, with settings
fixed before.

**Outcome:** neither change moves the student beyond seed noise. Small, Base and Large teachers give
0.176/0.176/0.178 at 1% and 0.170/0.169/0.166 at 5%; the base student gives 0.152 at 25% (small:
0.155) and 0.153 at 100% (small: 0.153). Details in `results/README.md`.

**Why `ema_1_5` and `strongaug_1_5`:** at 1% the student memorizes its 462 labeled images, and
the usual regularizers (augmentation, weight decay, dropout) did not stop it. These are the two
untried methods from the literature that cost no extra training time. `--ema 0.999` evaluates
and keeps an exponential moving average of the weights, which smooths the late overfitting.
`--enc-lr 0.1` lets the ImageNet encoder move ten times more slowly than the new decoder.
`--strong-aug` is Depth Anything's perturbed student: the unlabeled images reach the student with
strong color changes and blur, while the teacher's targets come from the clean image; images with
real depth stay clean. Baselines on validation (seed 0, E4): 0.176 at 1% (`fix_1_short`) and 0.170
at 5% (`main_5_short`); seed spread about ±0.002. A change counts only if it is clearly larger than
that, and if one helps, it is checked with seeds 1 and 2 before any claim. Run after the test set
and decided on validation only.

**Outcome of `ema_1_5` and why `ema_only_1_5`:** `ema_1_5` was clearly worse: 0.194 at 1% and
0.186 at 5%, against 0.176 and 0.170. The student underfit rather than memorized. At step 24k its
training losses at 1% were gt 0.156 and teacher 0.268, against 0.132 and 0.217 for the same recipe
in `teacher_base_1_5`, and the best checkpoint was the last one. The logged training loss comes
from the trained weights, not the average, so the slow encoder is the likely cause: the ImageNet
encoder has to adapt to depth. The run changed two things at once, so `ema_only_1_5` keeps the
average of the weights and drops `--enc-lr`.

**Outcome of `strongaug_1_5` and why `strongaug_decay_5`:** at 1% the strong perturbation changed
nothing (0.176, as the baseline); it touches only unlabeled images, while the student memorizes the
labeled ones. At 5% it lowered E4 from 0.170 (3 seeds, ±0.000) to 0.164, below E1 (0.166), so E4 no
longer loses to labels alone. The best 5% recipe so far is `gtmask_decay` (about 0.162 on validation
over seeds 0–2), so `strongaug_decay_5` adds `--strong-aug` to that recipe with three seeds to see
whether the two gains add up.

**Why `places_1_5`:** the student learns the shape of a scene from the teacher, but only on 46K
frames of 249 rooms, many of them nearly the same, while validation is 25 unseen rooms. Depth
Anything got its students from tens of millions of varied unlabeled images. `places_1_5` adds the
indoor validation images of Places365 (161 indoor classes, ~16K images, center-cropped to 4:3) to
the unlabeled half of each E4 batch. They have no real depth, so the metric scale still comes from
the NYU labels only; the question is whether more varied views of indoor scenes improve the shape
on unseen rooms. Baselines: 0.176 at 1% (`fix_1_short`) and 0.170 at 5% (`main_5_short`). Places365
is for non-commercial research and education and must not be redistributed, so neither the images
nor the zip are in this repository, and models trained with them are not part of the Hugging Face
release. Run after the test set and decided on validation only.

**Outcome of `strongaug_decay_5` and `places_1_5`, and why `places_decay_5`:** with `--strong-aug`,
`gtmask_decay` at 5% reached 0.159±0.001 over seeds 0–2 (last step 0.161±0.001), about 2% below
its ~0.162 without it, with a smaller spread between seeds. `places_1_5` left 1% unchanged (0.177
vs 0.176) and lowered 5% from 0.170 to 0.164 (one seed), the same gain as `strongaug_1_5`. As with
strong perturbation, more unlabeled images do not help at 1%, where the student memorizes the 462
labeled images. `places_decay_5` adds the Places365 images to the best 5% recipe so far
(`strongaug_decay_5`) with three seeds; `--pool-gt` only uses real depth for NYU pool images that
are labeled, so the Places365 images always count as unlabeled. Only a clear drop below 0.159
would justify a larger Places365 subset from the training archive.

**Why the larger students:** a larger teacher did not help the small student (`teacher_base_1_5`:
0.176 at 1%, 0.169 at 5%, the same as with the Small teacher), and the base student (4.23M) gained
at most 2%. The question is whether a larger student can use what a larger teacher knows. The new
students keep the decoder and swap the encoder: b3 (EfficientNet-B3, 11.3M parameters, 16.7 ms on
an M4 Pro GPU) and v2s (EfficientNetV2-S, 20.7M, 20.7 ms), against 3.15M and 8.5 ms for the small
student, 45 ms for the Small teacher and 115 ms for the Base teacher (`results/speed`). First `b3_e1_100` and `v2s_e1_100` (E1, all
labels) measure the students' own ceiling against 0.153 for the small and the base student
(`budgets_25_100`, `student_base_100`); if neither gets clearly below that (about 0.145), student
size is not the limit and the E4 runs are not needed. Otherwise the four E4 runs give a 2×2 design,
student {b3, v2s} × teacher {Small, Base}, at 1% and 5%; the small-student cells are `fix_1_short`,
`main_5_short` and `teacher_base_1_5`. The Base teacher's outputs are already cached from
`teacher_base_1_5`. Students trained with the Base teacher (CC-BY-NC-4.0) are for non-commercial
use only and are not part of the Hugging Face release. Run after the test set and decided on
validation only.

**Outcome of `b3_e1_100`:** 0.144, 6% below the small and the base student (0.153), so it passes the
bar set above (about 0.145) and student size does limit the result when labels are plentiful. The b3
E4 runs are worth doing.

**Outcome of the larger students so far:** `v2s_e1_100` gets 0.136, clearly below b3, so its E4 runs were
done too. With E4, b3 gets 0.165 at 1% and 0.160 at 5%, and v2s 0.161 and 0.151 (one seed each). Two
runs were added that the first plan missed. `b3_e1_1_5` is the baseline without a teacher, since
otherwise the gain of the teacher cannot be separated from the gain of the larger student: the teacher
gives b3 −10% at 1% and +4% at 5%, the same pattern as for the small student. `b3_best_5` uses the best
5% recipe and gets 0.147, below the small student with all labels. The last group
(`RUN_NAME = "larger_final"`) repeats the two b3 runs at 5% with seeds 1 and 2 and fills the missing
v2s cells. The Base-teacher runs (`*_tbase`) are dropped: the Base teacher did not help the small
student, its license keeps the models out of the release, and the seeds matter more.

**Outcome of `larger_final`:** with 3 seeds at 5%, b3 gets 0.149 ± 0.002 with the best recipe and
0.152 ± 0.001 with E1, a gain of 2% instead of the 5% of seed 0 alone. v2s gets 0.142 with the best
recipe and 0.145 with E1 at 5% (−2%), and 0.175 with E1 at 1%, so E4 gives v2s −8% at 1%. The teacher
helps all three students, and less as the student grows: −11%, −10%, −8% at 1% and −4%, −2%, −2% at 5%
with the best recipe (small, b3, v2s). v2s with 5% labels and the best recipe (0.142) is better than
b3 (0.144) and the small student (0.153) with all labels. No more larger-student runs are planned.

Names of these runs: `<student>_<recipe>_<labels>_<teacher>`, e.g. `v2s_e4_1_5_tbase` is the v2s
student with E4 at 1% and 5% labels and the Base teacher; `e1` runs have no teacher. The student
called `base` (EfficientNet-B0) and the Base teacher (Depth Anything V2 Base) are unrelated.

**Why the `hp_*` runs:** the report must show how the hyperparameters change the student, and the
three that matter most in the loss and the optimizer were never varied: the learning rate, λ_t and
λ_e. Each run changes one of them at 1% labels (seed 0, small student, Small teacher), where the
teacher matters most. The middle points already exist: seed 0 of `fix_1_short` (E1 0.198, E4 0.177)
has the defaults lr 5e-4, λ_t 1 and λ_e 0.5, and E3 in `ablation_1_5` (0.177) is λ_e 0. The learning
rate is varied for E1 too, so that the gain of the teacher is compared at equal settings. The
seed-to-seed spread of E4 at 1% is about 0.001–0.003, so smaller differences are noise. The runs
describe the sensitivity; they do not replace the settings used for the test set. Run after the
test set, validation only. `RUN_NAME = "hp_1"` in the notebook runs all six presets in one go.

**Outcome of the `hp_*` runs:** the teacher weight is the one that matters. Below 1 the student
memorizes the labeled images again (0.185 at 0.5, 0.195 at 0.25). λ_e from 0 to 1 and the learning
rate from 5e-4 to 1e-3 change E4 by 0.003 or less, and 2e-4 is slightly worse (0.181). The gain from
the teacher is −10% to −13% at every learning rate. The defaults stay. Tables are in
`results/README.md`.

**Why `feat5_1_5` and `feat20_1_5`:** so far the student only learns from the teacher's output. These
runs add feature distillation to E4: the image is divided into 12×16 regions, and the similarity of
every pair of regions in the student's decoder (stride 16) must match that in the teacher (pairwise
distillation, Liu et al., CVPR 2019). On NYU with a 2.7M student they found that the pairwise loss
helps (AbsRel 0.181 → 0.175) while copying the teacher pixel by pixel does not. The similarity matrix
does not depend on the number of channels, so a ViT teacher and a CNN student can be compared
without extra layers, and the student's size and speed stay the same.

Two choices were measured on NYU training images before any training run. The features come from the
last layer of the teacher's encoder, not from its depth decoder: the decoder's region similarity
mostly repeats the predicted depth (correlation about 0.8 with "on the same side of the mean depth",
against 0.35 for the encoder), which the student already learns from the output. And the mean feature
of each image is subtracted first, since otherwise the teacher's regions all look alike (mean
similarity about 0.8 in its decoder). The weights were chosen from gradient sizes in the shared
layers after a 300-step run: with λ_f 1 the feature loss pulls about 5 times less than the real-depth loss, so 5 is
about equal to it and 20 is clearly stronger.

Baselines on validation (E4): 0.176 at 1% (`fix_1_short`) and 0.170 at 5% (`main_5_short`), seed
spread about ±0.002. A change counts only if it is clearly larger than that, and is then checked with
seeds 1 and 2. The feature weight follows the same ramp as the other teacher terms. The first run
makes one more teacher pass over the pool and adds about 1.7 GB to the teacher cache on Drive.
`--lambda-f` cannot be combined with `--aug`, because the cached similarities are of the whole image.
`RUN_NAME = "feat_1_5"` in the notebook runs both presets.

**Outcome of the `feat*` runs:** no change at 1%. At 5%, λ_f 20 was better by enough to check it with
seeds 1 and 2 (`feat20_5_seeds`): 0.166 ± 0.001 over three seeds against 0.170 ± 0.001 for E4, lower for
each seed. The gain is real but small; E1 also gets 0.166 and `strongaug_decay_5` gets 0.159.

**Why the `finetuned` runs:** the obvious alternative to distilling a frozen teacher is to fine-tune the
teacher itself on the few labels. Two questions: how good is Depth Anything V2 Small after fine-tuning
on 462 or 2,312 labeled images (24.8M parameters, 45 ms), and does a student learn more from it than
from the frozen teacher? `scripts/finetune_teacher.py` gives the teacher a metric head (sigmoid × 10 m;
only the last 1×1 conv is new), trains it with SILog on the same labeled images as the students
(6k steps, batch 4, input 392×518, decoder lr 5e-5, encoder 5e-6), keeps the step with the lowest
validation AbsRel and writes its depth for every pool and validation image into the cache
(`disp_ft-small-lab<N>.npy`, in meters). Its own validation scores go to
`results/finetune_teacher/<name>/report.json`. Then E4 is trained from it in two ways: `ftm_*` compares
log depth in meters (`--teacher-metric`), so the teacher also sets the scale; `fts_*` keeps the usual
scale-and-shift free loss, so only a better shape can help. Baselines: E4 0.176 at 1% and 0.170 at 5%,
E1 0.199 and 0.166, best 5% recipe 0.159. `RUN_NAME = "finetuned"` in the notebook fine-tunes both
teachers first (the "Fine-tuned teacher" cell), then trains the four students. Run after the test set
and decided on validation only; the test set is not used.

*Outcome:* the fine-tuned teacher helps. E4 from it reaches 0.162 at 1% with the metric loss (`ftm_1`)
and 0.166 with the shape-only loss (`fts_1`), against 0.176 from the frozen teacher; at 5% both reach
0.155, against 0.170 (and 0.159 for the best 5% recipe). No extra labels are used: the teacher is
fine-tuned on the same labeled images. The fine-tuned teacher itself scores 0.106 at 1% and 0.098 at 5%
as it is (no per-image scaling), so the 3.15M student still keeps only part of what it knows. One seed.

**Why `tbase_v2s`:** the Base teacher did not help the small student (E4 0.176 and 0.169 against 0.176
and 0.170 with the Small teacher), but a 20.7M student may be able to use a better teacher where a
3.15M one could not. Baselines with the Small teacher (v2s): E4 0.161 at 1% and 0.151 at 5%, best 5%
recipe 0.142. The Base teacher's outputs are already cached from `teacher_base_1_5`. If the best 5%
recipe is clearly better than 0.142, it is released, but only under CC BY-NC 4.0, the Base teacher's
license: `scripts/export_hf.py --card nc` into its own folder, uploaded to a separate repository
(`kd-depth-students-nc`), with the card and license text in `hf_nc/`. Fill the TBD values of that card
first; the export refuses a card that still has them.

*Outcome:* no gain, so nothing is released. With the Base teacher the v2s student gets 0.142 with the
best 5% recipe, and 0.162 and 0.151 with E4 at 1% and 5%: the same as with the Small teacher (0.142,
0.161, 0.151), although the Base teacher itself is slightly better (0.106 against 0.110 with per-image
scaling). A larger student does not change the earlier finding that a larger teacher does not help.
The separate card (`hf_nc/`) and the `--card nc` option were removed later, as nothing was released;
`scripts/export_hf.py` still refuses students of the Base or Large teacher.

**Why `tinyvit_1_5` and `base_5`:** every student so far is a CNN, while the teacher is a ViT. Feature
imitation from a ViT into a CNN is known to be hard (DisDepth), but our teacher term uses only the
teacher's depth map, so the question is whether a ViT student gains more from the same teacher. The
`tinyvit` student puts TinyViT-5M (ImageNet weights from timm) under the same depthwise-separable
decoder; its first feature map is at stride 4, so the decoder's stride-2 block has no skip connection.
It has 5.19M parameters and 3.34 GFLOPs at 256×192, against 4.23M and 1.08 GFLOPs for the base
student, and runs about as fast on an M4 Pro GPU (8.4 ms against 9.2 ms; `measure_speed.py`).
The comparison is with the base student, the CNN of about the same size: at 1% its E1 and E4 are
0.190 and 0.174 (`students_1_base`, seed 0); `base_5` adds the same two recipes at 5%, which were
never run with it. Seed 0, decided on validation. TinyViT needs `timm` (the notebook installs it if
Colab lacks it). It is not bit-for-bit reproducible on the CPU, so its resume test uses a tolerance,
and it is not part of the Hugging Face release, whose loader needs only torchvision.
`RUN_NAME = "vit_1_5"` in the notebook runs both presets.

**Outcome of `tinyvit_1_5` and `base_5`, and why `vit_reg`:** TinyViT is the best student of its size
at both budgets. At 1% its E1 reaches 0.174 (base 0.190, small 0.199) and its E4 0.162, the best 1%
result so far; at 5% its E1 reaches 0.147 (base 0.159). As with the CNNs, plain E4 loses to E1 at 5%
(0.155 against 0.147; base 0.166 against 0.159). E1 at 1% memorizes its 462 images (training loss
0.041), but validation moves only from 0.174 to 0.179 after the best step. The E4 curves behave
differently: AbsRel swings between 0.162 and 0.178 from one evaluation to the next while SILog stays
at 0.200–0.202 and the predicted scale moves between ×0.96 and ×1.05. So late in training E4 keeps
the shape and loses the global scale, which only the four labeled images of each batch set. Its best
value is therefore partly a lucky evaluation, and the final value (0.178) belongs in the report too.
`tinyvit_ema_1` averages the weights (`--ema 0.999`), which smoothed the late swings of the small
student (`ema_only_1_5`). `tinyvit_best_5` uses the best 5% recipe (`strongaug_decay_5`), where real
depth sets the scale at the end of training; compare with E1 0.147. Seed 0, decided on validation.
`RUN_NAME = "vit_reg"` runs both.

**Outcome of `vit_reg`, and why `vit_seeds`:** weight averaging removes the swings without changing
the best value: `tinyvit_ema_1` reaches 0.162 at 18k and stays at 0.162–0.164 from 12k on, with the
scale at ×0.99–×1.01, so its final value is 0.164 instead of 0.178. This confirms that the late
degradation of E4 at 1% was the global scale, not memorization. `tinyvit_best_5` reaches 0.142 and is
still improving at 24k: the teacher now helps at 5% (E1 0.147, plain E4 0.155), and the 5.2M TinyViT
matches the 20.7M v2s student with the same recipe (0.142; b3 0.147). The gain over E1 (3.4%) is
close to the noise of one seed, so `vit_seeds` repeats both with seeds 1 and 2 before the report uses
it. `RUN_NAME = "vit_seeds"` runs both.

**Outcome of `vit_seeds`:** over seeds 0–2, the best 5% recipe with TinyViT gives 0.140 ± 0.001
(0.142, 0.139, 0.138) and E1 0.147 ± 0.001 (0.147, 0.145, 0.148): 4.8% lower AbsRel, and the worst
seed of the recipe is better than the best seed of E1. At the final step the gap is the same (0.140
against 0.148). So with TinyViT the teacher helps at 5% too, once real depth sets the scale at the end
of training. For the small student the same recipe gives 0.159 ± 0.001 (`strongaug_decay_5`).

**Why `vit_1_final`:** the TinyViT results at 1% (E1 0.174, E4 0.162, E4 + EMA 0.162 with final
0.164) have one seed, while 1% is the budget the report is built on. `tinyvit_ema_1_seeds` and
`tinyvit_e1_1_seeds` give three-seed means for both, so the 1% column of the larger-student table and
the EMA finding rest on the same evidence as the 5% one. `tinyvit_ftm_ema_1` stacks the three changes
that helped separately: the strongest student, the fine-tuned metric teacher (−8% for the small
student at 1%, `ftm_1`) and EMA. The metric teacher also gives the scale, the part that E4 loses late
in training, so this tests whether the gains add up. The notebook fine-tunes the teacher first
(~10 min) and writes its depth for the pool (~12 min) when `ft-small-lab462` is not on Drive yet.
`RUN_NAME = "vit_1_final"` runs all three.

**Outcome of `vit_1_final`:** over seeds 0–2, TinyViT E4 + EMA at 1% gives 0.163 ± 0.001 (final
0.165 ± 0.001) and E1 0.174 ± 0.001 (final 0.178 ± 0.002), so the teacher helps by 6% at 1% with all
three seeds below every E1 seed. EMA keeps the final model close to the best one for every seed
(gap ≤ 0.002, against 0.016 for plain E4 at seed 0). Stacking the fine-tuned metric teacher on top
gives 0.145 (one seed), 16% below E1 and 11% below E4 + EMA with the frozen teacher. The error falls
until the last step and the final model is the best one, as the teacher in meters also fixes the
scale (x0.99 throughout). With 462 labels this matches TinyViT E1 with five times as many labels
(0.147 ± 0.001 at 5%) and v2s E1 at 5% (0.145). The fine-tuned teacher itself is still better
(0.106 as is).

**Cancelled runs:** `vit11` and `mvit` were not run for lack of GPU time. `small_ftm_100` and `beat_v2s`
were cancelled for the same reason at first, but ran later (outcome below). The second test evaluation
planned below for `beat_small` and `beat_v2s` has not been run, so the test set stays as used in
`test_final`, `test_seeds` and `test_teacher`. The presets and `scripts/run_beat.sh` are kept, and the
report lists the two new students as future work. The reasons and plans
below are kept as written before the cancellation.

**Why `vit11` and `mvit`:** TinyViT-5M is the strongest student of its size, but the only
transformer, and it is compared with CNNs two to four times larger. `vit11` puts a transformer next
to b3 at the same size (10.9M against 11.3M, both with a 64-wide decoder), so Table 4 of the report shows whether
the transformer advantage and the smaller teacher gain hold at equal size. `mvit` asks whether the
advantage comes from attention or from TinyViT itself: MobileViTv2 mixes convolutions with linear
attention, has a stride-2 feature map that feeds the decoder's last skip (TinyViT has none), and was
pretrained on ImageNet-1k only, while TinyViT was distilled from a model trained on ImageNet-22k. Both
groups use the TinyViT recipes, so their results line up with `tinyvit_1_5`, `vit_1_final` and
`tinyvit_best_5` (seed 0). The two groups can run at the same time on two L4 sessions.

**Why `beat_small` and `beat_v2s`:** the published small models we compare with train differently from
our runs, not on other NYU images (see `papers/README.md`). Hu et al.'s 1.7M student reaches δ1 0.802
with NYU labels alone, close to our small student's 0.794; it gets to 0.837 through a teacher trained
on NYU in meters and 204K extra ScanNet images. DenseDepth (0.846) trains for about 160 epochs at
640×480 with a 42.6M model and averages each test prediction with that of the mirror image. With all
labels our runs see about 4 epochs (24k steps of 8 images), and the small, b3 and v2s students are
still improving when the run ends. These groups test the parts that fit this project's setting, NYU
only:
- twice the steps with EMA (the `*_long_100` runs, labels only);
- a teacher fine-tuned on all labels that sets the scale (`--teacher-metric`), the change that helped
  most at 1% and 5% (the `*_ftm_100` runs). `ft-small-lab46248` is fine-tuned for 24k steps instead of
  6k, as all labels take longer to cover;
- mirror-image averaging, in validation (`--flip-eval`, also used to pick the best checkpoint) and on
  the test set (`evaluate_test.py --flip`, set `TEST_ARGS = "--flip"` in the notebook).

**`small_long_100` outcome:** best val AbsRel 0.152, RMSE 0.585, δ1 0.787 at step 21k (final 0.154),
against 0.153 / 0.595 / 0.781 for the same student in `budgets_25_100` (24k steps, no EMA, no
mirror image). Twice the steps barely help: validation stops improving by about 12k–21k steps while
the training loss keeps falling (SILog 0.097 at 24k, 0.077 at 48k). With labels alone, the small
student is limited by its size, not by training length.

**`beat_small`, `beat_small_seeds` and `beat_v2s` outcome** (validation, best checkpoint). The teacher
fine-tuned on all labels reaches AbsRel 0.090, RMSE 0.377, δ1 0.935 (0.098 with 5% of the labels).

| Student | Seeds | E1, labels only | E4, metric teacher |
|---|---|---|---|
| small | 0 | 0.152 (repeat 0.153) | 0.148 |
| small | 1 | 0.150 | 0.149 |
| small | 2 | 0.147 | 0.148 |
| small | 0–2 | 0.149 ± 0.002 | 0.149 ± 0.001 |
| v2s | 0 | 0.135 | 0.132 |

- With all labels even this much better teacher does not help the small student: the 2–3% gain at
  seed 0 is gone with seeds 1 and 2. It does no harm either, unlike the frozen teacher (0.164 against
  0.153 at 24k steps), but the recipe changed too (48k steps, EMA), so the teacher alone may not explain that.
- v2s improves by 2% (RMSE 0.534 → 0.525, δ1 0.824 → 0.836). This is one seed and within noise.
- Twice the steps do not help v2s either: 0.135 against 0.136 in `v2s_e1_100`.
- `small_long_100` ran twice with seed 0, because the second session used a new Drive folder. The mean
  over seeds uses the first run; with the repeat it is 0.150 ± 0.002.

The first attempt at `small_ftm_100` stopped because fine-tuning the teacher on all labels ran out of
memory: `finetune_teacher.py` held the 46,248 labeled images at 392×518 in memory (~56 GB with their
depth, more than the 53 GB of an L4 machine). Above 8 GB the images now go to files on disk (~47 GB
here, deleted after training).

Run `beat_small` first: it fine-tunes the teacher (~40 min) and writes its depth for the pool (~12
min), which `beat_v2s` then reads from Drive. The two groups can run at the same time once the teacher
is on Drive.

**Without Colab:** `scripts/run_beat.sh` runs the same steps with the same settings on a machine of
your own (a test checks that they match the notebook): the teacher, the training runs and the test
evaluation below, each resuming when started again. On an RTX 2080 Ti (11 GB) the teacher trains in
float32, since that card has no bfloat16.

**Test set for `beat_small` and `beat_v2s` (fixed before the runs):** these runs come after the single
test evaluation of the main study, so their test results are a second, separate evaluation and are
reported as such. The rule is set here before any of them has finished:
- Every run of both groups is evaluated, best checkpoint only, so no run is left out
  after seeing its test score. Which result goes into the comparison is chosen on validation only.
- Each is evaluated twice, with and without mirror-image averaging (`TEST_ARGS = "--which best"`
  and `"--which best --flip"`), and both numbers are reported. Only the flipped one is compared with DenseDepth, which
  averages too; the others are compared without it.
- Settings: `EVAL_RUNS = ["small_long_100", "small_ftm_100", "v2s_long_100", "v2s_ftm_100"]`,
  `TEST_NAME = "beat"` for the plain run and `"beat_flip"` with `--flip`.
- No setting is changed or rerun after the test results are seen.
