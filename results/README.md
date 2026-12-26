# Results

Each folder has `report.json` (full config and metrics), `examples.png` and, for most runs,
`run.log` (console output). Reports made after the project moved to git also record the commit.

- **Teacher:** Depth Anything V2 Small (24.8M parameters) in every run except `teacher_base_1_5`
  and `teacher_large_1_5` (Base 97.5M and Large 335M).
- **Students:** tiny (~1M), small (3.15M, the default), base (~4M), b3 (11.3M) and v2s (20.7M).
- **Recipes:** E1 `gt` (labels only), E2 `gt_t` (+ teacher on labeled images), E3 `semi`
  (+ teacher on all images), E4 `semi_edge` (E3 + edge loss).
- **Metrics:** validation for every run. The main study was evaluated on the 654 test images once, after the
  training runs ended ([Test set](#test-set)). "Best" is the checkpoint with the lowest
  validation AbsRel; "final" is the last step.

Contents:

1. [Official runs](#official-runs): 1,000 validation images, Colab L4
2. [Test set](#test-set): the 654 NYU test images
3. [All official results](#all-official-results): every run with every metric
4. [Pilot runs](#pilot-runs): 300 validation images (not comparable with the official runs)
5. [Run history notes](#run-history-notes)

---

## Official runs

Full pool of 46,248 images, validation on **1,000 images from 25 held-out rooms**, small student
and 24k steps unless noted. The plan is in [`docs/official_runs.md`](../docs/official_runs.md).

**Reference points** (same 1,000 validation images)

| Reference | AbsRel ↓ | RMSE ↓ | δ1 ↑ | δ2 ↑ | δ3 ↑ | log10 ↓ |
|---|---|---|---|---|---|---|
| Constant depth (median of the labeled images) | 0.402 | 1.345 | 0.343 | 0.635 | 0.812 | 0.170 |
| Teacher, aligned to real depth per image (optimistic) | 0.110 | 0.519 | 0.881 | 0.966 | 0.985 | 0.049 |

The constant-depth reference uses the median depth of the labeled images, so it moves slightly
with the labeled set (0.406 in `budgets_25_100`). The teacher reference scales and shifts each
teacher prediction to the real depth of that image, which a student never sees, so it is an
optimistic upper bound.

**Model size and speed** (`speed`, Apple M4 Pro)

| Model | Input | Parameters | Times smaller than the Small teacher | GFLOPs | Latency, M4 Pro GPU |
|---|---|---|---|---|---|
| Teacher: Depth Anything V2 Base | 686×518 | 97.5M | 0.25× | 412.5 | 115.4 ms |
| Teacher: Depth Anything V2 Small | 686×518 | 24.8M | 1× | 106.8 | 45.1 ms |
| Teacher Small at the students' input size | 252×196 | 24.8M | 1× | 14.9 | 10.1 ms |
| Student tiny (MobileNetV3-Small) | 256×192 | 0.98M | 25× | 0.21 | 6.5 ms |
| **Student small (MobileNetV3-Large)** | **256×192** | **3.15M** | **8×** | **0.74** | **8.5 ms** |
| Student base (EfficientNet-B0) | 256×192 | 4.23M | 6× | 1.08 | 10.1 ms |
| Student b2 (EfficientNet-B2) | 256×192 | 8.08M | 3× | 1.92 | 14.0 ms |
| Student b3 (EfficientNet-B3) | 256×192 | 11.28M | 2.2× | 2.95 | 16.7 ms |
| Student v2s (EfficientNetV2-S) | 256×192 | 20.70M | 1.2× | 6.66 | 20.7 ms |

Batch 1, model only, median of 50 passes (`scripts/measure_speed.py --students
tiny,small,base,b2,b3,v2s --teachers small,base`, `results/speed`). The teachers get 686×518 for a
640×480 NYU image; the small student needs 144× fewer FLOPs than the Small teacher and is 5× faster
(1.2× faster than the teacher at the students' input size).
At batch 1 the GPU time of the students is mostly launch overhead, so it shrinks less than the
FLOPs. CPU numbers are in `results/speed`: PyTorch on macOS has no fast depthwise convolution, so
there the students are not faster than the teacher at the same input size (v2s, whose first stages
use plain convolutions, is the fastest student at 72 ms, against 27 ms for the teacher). The b2, b3 and v2s students and the Base teacher were
added after the test set for the larger-student runs; the other rows are unchanged from the first
measurement (within 0.5 ms).

### Summary: effect of the teacher by label budget

| Labeled | Images | Seeds | E1 gt | E4 semi_edge | E4 vs E1 | E4 + teacher decay | vs E1 | + GT mask | vs E1 | Folders |
|---|---|---|---|---|---|---|---|---|---|---|
| 1% | 462 | 3 | 0.199 | 0.176 | −11.2% | **0.175** | **−12.1%** | 0.189 | −5.0% | `fix_1_short`, `decay_1_5_25`, `gtmask_decay` |
| 5% | 2,312 | 3 | 0.166 | 0.170 | +2.5% | 0.163 | −1.8% | **0.159** | **−4.2%** | `main_5_short`, `decay_1_5_25`, `gtmask_decay` |
| 25% | 11,562 | 1 | 0.156 | 0.168 | +7.7% | 0.159 | +1.9% | **0.154** | **−1.3%** | `budgets_25_100`, `decay_1_5_25`, `gtmask_decay` |
| 100% | 46,248 | 1 | **0.153** | 0.164 | +7.2% | 0.157 | +2.3% | 0.157 | +2.0% | `budgets_25_100`, `decay_100`, `gtmask_decay` |

Best-checkpoint AbsRel; teacher decay runs have one seed. With a constant weight the teacher helps
with very few labels and hurts with many. Letting its weight fall to 0 over the second half
(`--teacher-decay 0.5`) keeps the gain at 1% and removes most of the harm at 5% to 100%.
Also using the real depth of every labeled image in the batch and turning the teacher off on them
(GT mask) gives the best 5% and 25% results, but loses half of the gain at 1%.

### `fix_1_short` and `main_5_short`: main comparison (3 seeds, mean)

| Labeled | Recipe | AbsRel ↓ | RMSE ↓ | δ<1.25 ↑ | Final AbsRel |
|---|---|---|---|---|---|
| 1% | E1 gt | 0.199 ± 0.001 | 0.712 | 0.676 | 0.200 ± 0.001 |
| 1% | E4 semi_edge | **0.176 ± 0.001** | **0.705** | **0.725** | **0.181 ± 0.003** |
| 5% | E1 gt | **0.166 ± 0.001** | **0.635** | **0.744** | **0.166 ± 0.001** |
| 5% | E4 semi_edge | 0.170 ± 0.001 | 0.675 | 0.736 | 0.172 ± 0.000 |

- At 1% the teacher lowers AbsRel by 11.2% (best) and 9.5% (final step).
- At 5% it does not help: +2.5% AbsRel and 6% worse RMSE. E4 fits the labels less
  (training SILog 0.165 vs 0.067 for E1).

### `subsets_1_k1`, `subsets_1_k2`: other labeled subsets (1%, seed 0)

| Labeled subset | E1 gt | E4 semi_edge | E4 vs E1 | E4 final |
|---|---|---|---|---|
| 0 (`fix_1_short`, 3 seeds) | 0.199 | 0.176 | −11.2% | 0.181 |
| 1 (`subsets_1_k1`) | 0.202 | 0.180 | −11.1% | 0.180 |
| 2 (`subsets_1_k2`) | 0.199 | 0.177 | −10.9% | 0.180 |

The gain does not depend on which 462 images are labeled.

### `ablation_1_5`: which part of the teacher helps (seed 0)

| Labeled | E1 gt | E2 gt_t | E3 semi | E4 semi_edge |
|---|---|---|---|---|
| 1% | 0.199 | 0.195 (final 0.199) | **0.177** (final 0.180) | **0.176** |
| 5% | **0.166** | 0.174 (final 0.176) | 0.172 (final 0.176) | 0.170 |

E1 and E4 are from `fix_1_short` and `main_5_short` (3 seeds).

- The gain comes from the teacher on the **unlabeled** images (E3). The teacher on the labeled
  images only (E2) does not help.
- The edge loss (E3 → E4) adds nothing measurable.
- At 5% every teacher variant is worse than E1.

### `students_1_tiny`, `students_1_base`: student size (1%, seed 0)

| Student | Parameters | E1 gt | E4 semi_edge | E4 vs E1 | Final E1 → E4 |
|---|---|---|---|---|---|
| tiny (MobileNetV3-Small) | ~1M | 0.224 | 0.203 | −9.3% | 0.225 → 0.207 |
| small (MobileNetV3-Large, 3 seeds) | 3.15M | 0.199 | 0.176 | −11.2% | 0.200 → 0.181 |
| base (EfficientNet-B0) | ~4M | 0.190 | 0.174 | −8.5% | 0.196 → 0.184 |

- The teacher helps at every size, by 8.5% to 11.2% (one seed for tiny and base). Among these three
  there is no clear trend with size; the larger b3 and v2s students gain less (see below).
- The small student with the teacher (0.176) beats the base student without it (0.190).
- Base E1 overfits: validation rises after 12k steps (0.190 → 0.196) while its training SILog
  falls to 0.046.

### `reg_1_aug`, `reg_1_wd`, `reg_1_drop`: usual regularizers vs the teacher (1%, seed 0)

One option at a time, all else as in `fix_1_short`. Training SILog is the labeled loss at the last
step (lower = the labels are fit more closely).

| Option | E1 gt | E4 semi_edge | E4 vs E1 | Final E1 → E4 | Training SILog E1 / E4 |
|---|---|---|---|---|---|
| none (`fix_1_short`, 3 seeds) | 0.199 | 0.176 | −11.2% | 0.200 → 0.181 | 0.046 / 0.138 |
| `--aug`: zoom-in crop ×1–1.25 and color jitter (`reg_1_aug`) | **0.195** | **0.173** | −11.0% | 0.195 → 0.183 | 0.064 / 0.125 |
| `--weight-decay 0.01` instead of 1e-4 (`reg_1_wd`) | 0.198 | **0.173** | −12.9% | 0.199 → 0.175 | 0.046 / 0.139 |
| `--dropout 0.2` before the decoder head (`reg_1_drop`) | 0.204 | 0.192 | −5.7% | 0.206 → 0.206 | 0.063 / 0.151 |

- None of the three stops E1 from fitting its 462 images: its training SILog still ends at
  0.05–0.06 and validation stays at 0.195–0.204. The best, augmentation, gains about 2%, within
  the noise of a single seed.
- Weight decay changes nothing. Most weights sit before a BatchNorm layer, so shrinking them does
  not change what the network computes.
- Dropout hurts E4 (0.176 → 0.192, best at 9k steps). E4 already fits the labels loosely because of
  the teacher; adding dropout makes it underfit.
- The teacher's gain (−11 to −13%) stays the same with augmentation or weight decay, so it adds
  to them. Augmentation with the teacher gives the lowest 1% result so far (0.173).

### Validation curves

Mean over seeds where there are several (band: min to max). The dotted line marks where the
teacher decay starts.

![Validation AbsRel during training](../figures/val_curves.png)

Against passes over the labeled images (63k-step runs of `main_1_5`, 3 seeds): E1 sees 8 labeled
images per step and E4 4, so at 1% E1 goes through its 462 images ~1,100 times. Its validation
error hardly improves after ~150 passes, while E4 reaches a clearly lower error.

![Validation AbsRel against epochs](../figures/epochs.png)

### `decay_1_5_25`, `decay_100`: teacher weight falls to 0 over the second half (E4, seed 0)

`--teacher-decay 0.5`: after the usual ramp the teacher weight stays at 1 until 12k steps, then
falls linearly to 0 at 24k. E1 and E4 without decay are the 3-seed means of the summary table
(25% and 100%: seed 0 of `budgets_25_100`).

| Labeled | E1 gt | E4 | E4 + decay | Final AbsRel | Best at | Labeled SILog at 12k → 24k |
|---|---|---|---|---|---|---|
| 1% | 0.199 | 0.176 | **0.175** | 0.183 | 15k | 0.162 → 0.098 |
| 5% | 0.166 | 0.170 | **0.163** | 0.163 | 24k | 0.186 → 0.126 |
| 25% | **0.156** | 0.168 | 0.159 | 0.159 | 24k | 0.196 → 0.138 |
| 100% (`decay_100`) | **0.153** | 0.164 | 0.157 | 0.157 | 24k | 0.198 → 0.142 |

- At 1% the student starts to fit its labels once the teacher fades (training SILog 0.162 → 0.098)
  and validation rises again (0.175 → 0.183): without the teacher the overfitting comes back.
- At 5% to 100% validation keeps improving to the last step: here the teacher had been keeping
  the student from fitting the labels, and the decay lifts that limit.
- With decay E4 is never clearly worse than E1 (all differences within ~2%, one seed).
- At 25% the predicted scale drifts to ×0.93 at the last step.

### `floor_1_5`: teacher weight falls to 0.25 instead of 0 (E4 + decay, seed 0, validation only)

`--teacher-decay 0.5 --teacher-floor 0.25`: as `decay_1_5_25`, but the weight falls from 1 to 0.25
over the second half. Run after the test set to ask whether the late overfitting at 1% comes from
removing the teacher completely or from lowering its weight; decided on validation, not evaluated
on the test set.

| Labeled | E4 | E4 + decay to 0 | E4 + decay to 0.25 | Final AbsRel | Best at | Labeled SILog at 12k → 24k | Validation SILog at 12k → 24k |
|---|---|---|---|---|---|---|---|
| 1% | 0.176 | **0.175** | 0.176 | 0.177 | 21k | 0.162 → 0.111 | 0.219 → 0.216 |
| 5% | 0.170 | **0.163** | 0.167 | 0.169 | 21k | 0.186 → 0.141 | 0.205 → 0.189 |

- At 1% the floor stops the late overfitting: the labeled SILog ends at 0.111 instead of 0.098 and
  validation stays flat to the last step (0.177 instead of 0.183). The best checkpoint does not
  change (0.176 vs 0.175), since the checkpoint was already chosen before the overfitting began.
- At 5% it lands between a constant teacher and the full decay: there the teacher is better turned
  off completely.
- All differences are 0.001–0.004, within one seed's noise, so 0.1 and 0.5 were not tried.

### `teacher_base_1_5`, `teacher_large_1_5`, `student_base_25`, `student_base_100`, `b3_e1_100`: larger models (seed 0, validation only)

Run after the test set with settings fixed beforehand, to ask whether a larger teacher or a larger
student helps. Only `--teacher` or `--student` changes; everything else is the best setting for
that budget. Not evaluated on the test set.

**Larger teacher** (E4, small student; small-teacher baselines are seed 0 of `fix_1_short` and
`main_5_short`)

| Teacher | Parameters | Teacher, aligned (optimistic) | 1% best | 1% final | 5% best | 5% final |
|---|---|---|---|---|---|---|
| Small | 24.8M | 0.110 | 0.176 | 0.181 | 0.170 | 0.171 |
| Base | 97.5M | **0.106** | 0.176 | 0.178 | 0.169 | 0.174 |
| Large | 335.3M | 0.121 | 0.178 | 0.182 | **0.166** | 0.172 |

**Larger student** (base = EfficientNet-B0, 4.23M, and b3 = EfficientNet-B3, 11.28M, against the
small 3.15M student)

| Labeled | Recipe | Small student | Base student | b3 student | Folders |
|---|---|---|---|---|---|
| 1% | E4 | 0.176 | 0.174 | – | `fix_1_short`, `students_1_base` |
| 25% | E4 + decay + GT mask | 0.155 ± 0.001 (3 seeds) | **0.152** | – | `gtmask_decay`, `gtmask_seeds`, `student_base_25` |
| 100% | E1 | 0.153 | 0.153 | **0.144** | `budgets_25_100`, `student_base_100`, `b3_e1_100` |

- The teacher's size does not change the student: the three teachers are within 0.004 of each
  other at both budgets, which is seed noise. This holds even though the Base teacher is itself 4%
  better than Small.
- The Large teacher's aligned reference is worse than Small's (0.121 vs 0.110). All teachers see
  the image at 686×518 and only their output is stored at 256×192; the reason for the gap was not
  investigated.
- A 35% larger student gives at most a small gain: −2% at 25% (one seed, outside the 3-seed spread
  of the small student) and nothing at 100%.
- The b3 student is 6% better than the small one with all labels (0.144 vs 0.153; RMSE 0.574 vs
  0.595, δ1 0.802 vs 0.781). One seed, but the gap is larger than the ~2% between two nearly
  equal runs at this budget (see `gtmask_decay`). So student size does limit the result once labels
  are plentiful, at 3.6× the parameters and 2× the GPU latency. The
  next section has b3 at 1% and 5% labels with a teacher, and the larger v2s student.
- With the base student too, 25% labels and the teacher match 100% labels without it
  (0.152 vs 0.153).
- No change closes the gap to the teacher reference (~0.11). A larger teacher does not help;
  clearly larger students (b3, v2s) do, but only part of the way.
- Licenses: Depth Anything V2 Base and Large are CC-BY-NC-4.0 (Small is Apache-2.0), so students
  trained from them are for non-commercial use only.

### Larger students with a teacher: b3 and v2s (validation only)

Run after the test set with the settings of the small student; only `--student` changes. b3 is
EfficientNet-B3 (11.28M, 16.7 ms) and v2s is EfficientNetV2-S (20.70M, 20.7 ms), both with the same
decoder; the Small teacher has 24.8M parameters and needs 45.1 ms. "Best recipe" is E4 + decay + GT
mask + strong aug, the best setting of the small student at 5% (`strongaug_decay_5`). Cells show best
(final) AbsRel. The small student has 3 seeds at 1% and 5% and one at 100%. b3 has **3 seeds** for E1
and the best recipe at 5% (seed 0 from `b3_e1_1_5` and `b3_best_5`, seeds 1 and 2 from
`b3_e1_5_seeds` and `b3_best_5_seeds`) and one seed elsewhere; v2s has **one seed** everywhere.

| Labeled | Recipe | Small (3.15M) | b3 (11.28M) | v2s (20.70M) | Folders (b3, v2s) |
|---|---|---|---|---|---|
| 1% | E1 | 0.199 (0.200) | 0.183 (0.189) | 0.175 (0.178) | `b3_e1_1_5`, `v2s_e1_1_5` |
| 1% | E4 | 0.176 (0.181) | 0.165 (0.169) | **0.161** (0.176) | `b3_e4_1_5_tsmall`, `v2s_e4_1_5_tsmall` |
| 5% | E1 | 0.166 (0.166) | 0.152 ± 0.001 (0.153) | 0.145 (0.146) | `b3_e1_1_5` + `b3_e1_5_seeds`, `v2s_e1_1_5` |
| 5% | E4 | 0.170 (0.172) | 0.160 (0.173) | 0.151 (0.161) | `b3_e4_1_5_tsmall`, `v2s_e4_1_5_tsmall` |
| 5% | Best recipe | 0.159 (0.161) | **0.149 ± 0.002** (0.150) | **0.142** (0.142) | `b3_best_5` + `b3_best_5_seeds`, `v2s_best_5` |
| 100% | E1 | 0.153 (0.153) | 0.144 (0.145) | **0.136** (0.137) | `b3_e1_100`, `v2s_e1_100` |

The b3 seeds at 5%: E1 0.154 / 0.151 / 0.151 (RMSE 0.588, δ1 0.782), best recipe 0.147 / 0.150 / 0.150
(RMSE 0.575, δ1 0.801). v2s with the best recipe: RMSE 0.568, δ1 0.806.

Change from E1 at the same budget (best AbsRel):

| Labeled | Recipe | Small | b3 | v2s |
|---|---|---|---|---|
| 1% | E4 | −11% | −10% | −8% |
| 5% | E4 | +2.5% | +5% | +4% |
| 5% | Best recipe | −4% | −2% (3 seeds) | −2% |

- **The teacher helps every student, but less as the student grows.** At 1% the gain falls from 11%
  (small) to 10% (b3) and 8% (v2s); at 5% with the best recipe from 4% to 2%. With 3 seeds the b3 gain
  at 5% (0.149 vs 0.152) is about twice the spread between seeds; the seed-0 run alone (−5%) was a lucky
  one. The v2s gain at 5% is one seed and within what one seed can show.
- **The pattern of the recipes is the same for all three students.** Plain E4 hurts at 5% (+2.5% to
  +5%), and the best recipe turns that into a gain, so it is not specific to the small student.
- **v2s with 5% labels and the best recipe gets 0.142**, below the small student (0.153) and b3 (0.144)
  with all labels. b3 with the best recipe (0.149) is also below the small student with all labels.
- **v2s is the best student with all labels** (0.136, RMSE 0.540, δ1 0.827): 6% below b3 and 11% below
  the small student. It is close to the Small teacher in parameters, but needs less than half of its
  time per image.
- **Plain E4 is less stable with the larger students.** The last step is clearly worse than the best one
  for b3 at 5% (0.173 vs 0.160) and for v2s at both budgets (0.176 vs 0.161, 0.161 vs 0.151). At 1% the
  final v2s E4 model (0.176) is barely better than the final E1 model (0.178): the gain of v2s at 1%
  depends on picking the best checkpoint on validation. The best recipe has no such gap (best step =
  last step for v2s, ≤ 0.004 for b3).

### All students side by side, with TinyViT (validation only)

Run after the test set (best checkpoint; ± = three seeds, otherwise one seed). TinyViT-5M is a small
vision transformer. Its runs are `tinyvit_1_5`, `tinyvit_ema_1`, `tinyvit_best_5`, their seeds, and
`tinyvit_ftm_ema_1`, described in [`docs/official_runs.md`](../docs/official_runs.md).

| Student | Params | 1%: E1 | 1%: E4 | 5%: E1 | 5%: best recipe | 100%: E1 |
|---|---|---|---|---|---|---|
| small (MobileNetV3-L) | 3.15M | 0.199 ± 0.001 | 0.176 ± 0.001 | 0.166 ± 0.001 | 0.159 ± 0.001 | 0.153 |
| b3 (EfficientNet-B3) | 11.28M | 0.183 | 0.165 | 0.152 ± 0.001 | 0.149 ± 0.002 | 0.144 |
| v2s (EfficientNetV2-S) | 20.70M | 0.175 | 0.161 | 0.145 | 0.142 | **0.136** |
| TinyViT-5M | 5.19M | 0.174 ± 0.001 | 0.163 ± 0.001 (EMA) | 0.147 ± 0.001 | **0.140 ± 0.001** | – |

The best 5% recipe is E4 with teacher decay, GT mask and strong perturbation.

- Every student follows the same pattern: a clear gain from the teacher at 1%, and a smaller one at
  5% with the best recipe. Larger CNNs gain less (−8% at 1% for v2s against −11% for small).
- TinyViT is the strongest student of its size. Weight averaging (EMA, `--ema 0.999`) stops its
  final model from losing the scale late in training.
- Fine-tuning the teacher on the same labels first (`scripts/finetune_teacher.py`) and distilling
  its metric depth gives the small student another 8–9% (0.162 at 1%, 0.155 at 5%). Combined with
  TinyViT and EMA it reaches **0.145 with 1% labels**, as good as TinyViT trained on 5% labels alone.

### `v2s_best_5_tbase`, `v2s_e4_1_5_tbase`: v2s with the Base teacher (validation only)

The same v2s runs as above with Depth Anything V2 Base (97.5M) instead of Small as the teacher; only
`--teacher` changes. One seed. Cells show best (final) AbsRel.

| Labeled | Recipe | Small teacher | Base teacher | Folders (Small, Base) |
|---|---|---|---|---|
| 1% | E4 | 0.161 (0.176) | 0.162 (0.207) | `v2s_e4_1_5_tsmall`, `v2s_e4_1_5_tbase` |
| 5% | E4 | 0.151 (0.161) | 0.151 (0.160) | `v2s_e4_1_5_tsmall`, `v2s_e4_1_5_tbase` |
| 5% | Best recipe | 0.142 (0.142) | 0.142 (0.142) | `v2s_best_5`, `v2s_best_5_tbase` |

- **The Base teacher gives v2s nothing.** Every best AbsRel is within 0.001 of the Small teacher's;
  with the best recipe RMSE and δ1 are slightly better (0.558 and 0.812 against 0.568 and 0.806), well
  within one seed. This repeats the finding for the small student (`teacher_base_1_5`), although the
  Base teacher itself is better (aligned reference 0.106 against 0.110).
- **Plain E4 at 1% is unstable with the Base teacher too:** the best step is 12k (0.162), and the last
  step jumps to 0.207.
- Since there is no gain, no Base-teacher student is released (see
  `docs/official_runs.md`).

### `finetuned`: the teacher fine-tuned on the same labels (validation only)

Depth Anything V2 Small is first fine-tuned to metric depth on the same labeled images as the student
(`scripts/finetune_teacher.py`: new last 1×1 conv with a sigmoid × 10 m, SILog, 6k steps, batch 4,
input 392×518, lr 5e-5, encoder ×0.1; the step with the lowest validation AbsRel is kept). Its depth
in meters is then the teacher for E4. `ftm_*` compares log depth in meters (`--teacher-metric`), so
the teacher also sets the scale; `fts_*` keeps the usual scale-and-shift free loss. One seed.

**The fine-tuned teacher itself** (`finetune_teacher/`, its own input size 392×518, no per-image
scaling):

| Labeled | AbsRel ↓ | RMSE ↓ | δ1 ↑ | δ2 ↑ | δ3 ↑ | log10 ↓ | Best step | Minutes (A100) |
|---|---|---|---|---|---|---|---|---|
| 1% (462) | 0.106 | 0.414 | 0.903 | 0.983 | 0.995 | 0.045 | 2,500 | 9 |
| 5% (2,312) | 0.098 | 0.400 | 0.924 | 0.984 | 0.995 | 0.041 | 6,000 | 9 |
| 100% (46,248), 24k steps | 0.090 | 0.377 | 0.935 | 0.987 | 0.996 | 0.038 | 20,000 | 40 (L4) |

**At the students' input size** (`ft-small-lab462-196x252-s0`, `-s1`, `-s2`: 1% labels, input 196×252,
same settings, seeds 0–2, trained on an M4 Pro in 17 minutes each): AbsRel 0.118 ± 0.001, RMSE
0.459 ± 0.003, δ1 0.882 ± 0.001. That is worse than at 392×518 (0.106) but better than every student
trained with 1% labels (best 0.145), at 10.1 ms against 8.5 ms for the small student. It has 8× more
parameters and needs 20× more FLOPs. These runs only measure the teacher; no student was trained from
them.

**Students from it** (small student, best (final) AbsRel):

| Labeled | Frozen teacher (E4) | `ftm`: metric loss | `fts`: shape-only loss | E1 (no teacher) | Best recipe, frozen teacher |
|---|---|---|---|---|---|
| 1% | 0.176 (0.181) | **0.162** (0.162) | 0.166 (0.170) | 0.199 | – |
| 5% | 0.170 (0.172) | **0.155** (0.155) | **0.155** (0.157) | 0.166 | 0.159 (0.161) |

- **A fine-tuned teacher is a better teacher.** Without any extra labels, E4 improves by 8% at 1%
  (0.176 → 0.162) and 9% at 5% (0.170 → 0.155). At 5% plain E4 is now better than E1 (0.166), where
  it was worse with the frozen teacher, and at least as good as the best 5% recipe (0.159, within one
  seed).
- **The loss matters less than the teacher.** At 5% the metric and the shape-only loss give the same
  result; at 1% the metric loss is 2.5% better and trains more smoothly (its best step is the last,
  while `fts_1` peaks at 12k).
- **The fine-tuned teacher is far better than any student:** 0.106 with 462 labels, against 0.136 for
  v2s trained on all 46,248 labels. The students' advantage is size and speed (24.8M and 45 ms for the
  teacher, 3.15M and 8.5 ms for the small student), not accuracy, and the gap between teacher and
  student (0.106 vs 0.162) is the next thing to close.
- Student scale stays at ×0.95–0.99 with both losses.

**With all labels** (`small_long_100`, `small_ftm_100`, their `_seeds` runs, `v2s_long_100`,
`v2s_ftm_100`: 48k steps, EMA, mirror-image validation; best (final) AbsRel):

| Student | Seeds | E1, labels only | E4, teacher fine-tuned on all labels, metric loss |
|---|---|---|---|
| small | 0–2 | 0.149 ± 0.002 (0.151) | 0.149 ± 0.001 (0.149) |
| v2s | 0 | 0.135 (0.135) | 0.132 (0.132) |

- **The gain is gone with all labels.** The teacher is better than ever (0.090), yet the small student
  gains nothing. Seed 0 alone showed 2–3% (0.152 → 0.148); seeds 1 and 2 did not (0.150 → 0.149,
  0.147 → 0.148).
- v2s gains 2% with one seed, which is within noise.
- Why is not tested: the student may be too small, or a teacher trained on the same labels may add
  nothing to them.

### Fighting overfitting: EMA, strong augmentation, extra images, teacher decay at 1% (validation only)

Run after the test set, decided on validation and not evaluated on the test set. Each run changes
one thing on top of E4 (or on top of the best 5% recipe), to ask whether the student can be kept
from memorizing the few labeled images by means other than the teacher.

- `ema_1_5`: average of the weights (`--ema 0.999`) and a 10× lower encoder learning rate (`--enc-lr 0.1`).
- `ema_only_1_5`: the average of the weights alone.
- `strongaug_1_5`: strong color perturbation and blur on the student's input for unlabeled images (`--strong-aug`).
- `strongaug_decay_5`: `--strong-aug` on top of `gtmask_decay` at 5%, three seeds.
- `places_1_5`: ~16K indoor images from the Places365 validation set added to the unlabeled half of
  each batch (`--extra-pool`, see `scripts/prepare_places.py`). They have no depth; the metric scale
  still comes from the NYU labels only.
- `places_decay_5`: the Places365 images on top of `strongaug_decay_5`, three seeds.
- `fix_1_decay`: E4 + decay at 1% with 63k steps, three seeds.

| Run | 1% best | 1% final | 5% best | 5% final | Baseline (best) |
|---|---|---|---|---|---|
| E4 (`fix_1_short`, `main_5_short`, 3 seeds) | 0.176 ± 0.001 | 0.181 ± 0.003 | 0.170 ± 0.001 | 0.172 ± 0.000 | – |
| `ema_1_5` | 0.194 | 0.194 | 0.186 | 0.186 | E4 |
| `ema_only_1_5` | 0.176 | 0.177 | 0.166 | 0.168 | E4 |
| `strongaug_1_5` | 0.176 | 0.179 | 0.164 | 0.167 | E4 |
| `places_1_5` | 0.177 | 0.178 | 0.164 | 0.168 | E4 |
| `strongaug_decay_5` (3 seeds) | – | – | **0.159 ± 0.001** | 0.161 ± 0.001 | ~0.162 (`gtmask_decay` + `gtmask_seeds`) |
| `places_decay_5` (3 seeds) | – | – | **0.159 ± 0.001** | 0.159 ± 0.002 | 0.159 (`strongaug_decay_5`) |
| `fix_1_decay` (63k, 3 seeds) | 0.178 ± 0.007 | 0.220 ± 0.026 | – | – | E4 |

- **Nothing improves 1%.** Every run stays at 0.176–0.178 or gets worse. At 1% the student
  memorizes the 462 labeled images, and these changes act on the unlabeled half or on the
  optimizer, not on that.
- **Fading the teacher out at 1% is harmful over a long run.** In `fix_1_decay` the best
  checkpoint (0.178) comes at 12k–24k, while the teacher weight is still at its full value. Over the
  second half the labeled loss falls from 0.13 to 0.07 while validation AbsRel rises to 0.220 ±
  0.026 (0.255 for seed 1). At 1% the teacher is the only thing that stops the memorization.
- **At 5% three changes each give −2% to −4%** (EMA 0.166, strong augmentation 0.164, Places365
  0.164, one seed each). Strong augmentation also adds to the best 5% recipe: `strongaug_decay_5`
  reaches 0.159 ± 0.001, about 2% below `gtmask_decay`, with a smaller spread between seeds.
- **Extra images do not add to strong augmentation.** `places_decay_5` gives the same 0.159 ±
  0.001 as `strongaug_decay_5` (RMSE 0.622 vs 0.625, δ1 0.764 vs 0.760, within seed noise). Both
  add variety to the unlabeled half and the gains do not stack, so a larger Places365 subset from
  the training archive was not tried.
- **The slow encoder underfits.** `ema_1_5` has higher training losses and its best checkpoint is
  the last step; without `--enc-lr`, EMA alone (`ema_only_1_5`) is harmless and keeps the final
  step close to the best one.
- Places365 is for non-commercial research and education and must not be redistributed, so neither
  the images nor models trained with them are in this repository or on Hugging Face.

### `hp_*`: learning rate, teacher weight and edge weight (1%, seed 0, validation only)

One setting changes at a time; the others keep their defaults (lr 5e-4, λ_t 1, λ_e 0.5). The default
rows are seed 0 of `fix_1_short`, and λ_e 0 is E3 in `ablation_1_5`. Every run has 24k steps, so the
learning rates are compared at an equal training budget. "Labeled SILog" is the training loss on the
labeled images at the last step. E4 with the defaults gives 0.176 ± 0.001 over three seeds, so
differences of about 0.003 or less are noise.

| Setting | Value | AbsRel best | Best at | AbsRel final | RMSE | δ1 | Labeled SILog, 24k | Folder |
|---|---|---|---|---|---|---|---|---|
| Teacher weight λ_t (E4) | 0.25 | 0.195 | 9k | 0.223 | 0.755 | 0.677 | 0.072 | `hp_lt_025` |
| | 0.5 | 0.185 | 9k | 0.198 | 0.707 | 0.699 | 0.095 | `hp_lt_05` |
| | **1 (default)** | **0.177** | 21k | 0.179 | 0.718 | 0.715 | 0.138 | `fix_1_short` |
| | 2 | 0.180 | 21k | 0.182 | 0.702 | 0.711 | 0.173 | `hp_lt_2` |
| Edge weight λ_e (E4) | 0 (E3) | 0.177 | 21k | 0.180 | 0.710 | 0.713 | 0.128 | `ablation_1_5` |
| | **0.5 (default)** | **0.177** | 21k | 0.179 | 0.718 | 0.715 | 0.138 | `fix_1_short` |
| | 1 | 0.179 | 12k | 0.181 | 0.690 | 0.725 | 0.148 | `hp_le_1` |

| Learning rate | E1 best | E1 final | E4 best | E4 final | E4 best at | E4 vs E1 | Folder |
|---|---|---|---|---|---|---|---|
| 2e-4 | 0.207 | 0.208 | 0.181 | 0.183 | 21k | −12.5% | `hp_lr_2e4` |
| **5e-4 (default)** | 0.198 | 0.200 | 0.177 | 0.179 | 21k | −10.4% | `fix_1_short` |
| 1e-3 | 0.198 | 0.198 | **0.175** | 0.176 | 18k | −11.3% | `hp_lr_1e3` |

![Validation AbsRel against each hyperparameter](../figures/hyperparams.png)

- **The teacher weight matters most.** With λ_t 0.25 almost all of the teacher's gain is gone (0.195
  against 0.198 for E1), the best checkpoint comes at 9k and validation then rises to 0.223 while
  the labeled loss falls to 0.072. A weak teacher does not stop the student from memorizing the 462
  labeled images. λ_t 2 memorizes even less, but is not better than 1.
- **The edge weight hardly matters** between 0 and 1 (0.177–0.179).
- **The learning rate matters little between 5e-4 and 1e-3**; 2e-4 is worse for E1 (+5%) and
  slightly worse for E4 (+2%). The best step at 2e-4 is 21k and validation is nearly flat over the
  last steps, so there is no sign that the run was simply too short. No longer run was made to check.
- **The gain from the teacher does not depend on the learning rate**: −10% to −13% at all three.
- The defaults are at or within noise of the best value in every sweep. They stay as they are; the
  test-set results were not chosen with these runs.

### `feat5_1_5`, `feat20_1_5`, `feat20_5_seeds`: feature distillation (E4, small student, validation only)

E4 plus a loss on the similarity of image regions (12×16 regions, last layer of the teacher's encoder
against the student's decoder at stride 16; `--lambda-f`), after the pairwise distillation of Liu et
al. (CVPR 2019). Why these choices were made is in
[`docs/official_runs.md`](../docs/official_runs.md).

| Labeled | λ_f | Seeds | AbsRel best | AbsRel final | RMSE | δ1 | Folder |
|---|---|---|---|---|---|---|---|
| 1% | 0 (E4) | 3 | 0.176 ± 0.001 | 0.181 | 0.705 | 0.725 | `fix_1_short` |
| 1% | 5 | 1 | 0.175 | 0.180 | 0.702 | 0.720 | `feat5_1_5` |
| 1% | 20 | 1 | 0.177 | 0.181 | 0.703 | 0.719 | `feat20_1_5` |
| 5% | 0 (E4) | 3 | 0.170 ± 0.001 | 0.172 | 0.675 | 0.736 | `main_5_short` |
| 5% | 5 | 1 | 0.169 | 0.172 | 0.664 | 0.749 | `feat5_1_5` |
| 5% | 20 | 3 | **0.166 ± 0.001** | 0.168 | 0.673 | 0.744 | `feat20_1_5`, `feat20_5_seeds` |

- **At 1% it changes nothing** (0.175 and 0.177 against 0.176 ± 0.001).
- **At 5%, λ_f 20 gives a small gain of 2.5%** (0.170 → 0.166). It is lower than E4 for each of the
  three seeds (0.165/0.166/0.167 against 0.168/0.170/0.172).
- **It does not change the conclusion at 5%.** E1 without any teacher also gets 0.166, and the decay,
  GT mask and strong aug recipe gets 0.159. How the teacher's output is used matters more than adding
  its features. Feature distillation was not combined with that recipe.
- The feature loss falls from 0.038 to 0.005 (λ_f 20), so the student does learn the teacher's region
  similarities; that just adds little to what it learns from the output.

### `gtmask_decay`: teacher only on unlabeled images (E4 + decay, seed 0)

`--pool-gt --lambda-t-lab 0` on top of `--teacher-decay 0.5`: SILog on every labeled image in the
batch (also those drawn from the pool), teacher and edge losses only on unlabeled images.

| Labeled | E1 gt | E4 + decay | + GT mask | Final AbsRel | Best at | Labeled SILog at 12k → 24k |
|---|---|---|---|---|---|---|
| 1% | 0.199 | **0.175** | 0.189 | 0.216 | 9k | 0.121 → 0.078 |
| 5% | 0.166 | 0.163 | **0.159** | 0.160 | 21k | 0.164 → 0.109 |
| 25% | 0.156 | 0.159 | **0.154** | 0.154 | 21k | 0.169 → 0.119 |
| 100% | **0.153** | 0.157 | 0.157 | 0.157 | 24k | 0.122 → 0.091 |

- At 1% the teacher on the labeled images was what kept the student from memorizing them. Without
  it training SILog falls to 0.078 and validation rises from 9k steps on (0.189 → 0.216).
- At 5% and 25% this is the best setting so far, 1–3% below E4 + decay (one seed, within noise).
- At 100% every image is labeled, so the teacher and edge losses are 0 for the whole run and it is
  E1 with a different sampler. It gets 0.157 against 0.153 for E1: two runs of nearly the same
  setup differ by ~2% (0.0031), a direct estimate of seed-to-seed noise.

### `gtmask_seeds`, `e1_25_seeds`: three seeds at 5% and 25% (validation)

Seeds 1 and 2 of `gtmask_decay` at 5% and 25%, and of E1 at 25%. The labeled images are the same
as for seed 0; only the training order and initialization of the head change. Mean ± std over
seeds 0, 1 and 2.

| Labeled | E1 gt | E4 + decay + GT mask | vs E1 | Seeds (GT mask) |
|---|---|---|---|---|
| 5% | 0.166 ± 0.001 | **0.161 ± 0.003** | −3% | 0.159, 0.165, 0.160 |
| 25% | 0.157 ± 0.000 | **0.155 ± 0.001** | −1% | 0.154, 0.155, 0.155 |

- At 5% all three seeds are below E1, but seed 0 was the best of the three: the 3-seed gain is −3%,
  not −4%. RMSE is slightly worse than E1 (0.649 against 0.635).
- At 25% the seeds agree closely and the gain is small. E1 at 25% is 0.156, 0.157 and 0.157.
- These runs were started after the test set had been evaluated once (`test_final`). Their settings
  were fixed before that; they only add seeds.

### `budgets_25_100`: many labels (seed 0)

| Labeled | Recipe | AbsRel ↓ | RMSE ↓ | δ<1.25 ↑ | Final AbsRel |
|---|---|---|---|---|---|
| 25% | E1 gt | **0.156** | **0.622** | **0.762** | **0.156** |
| 25% | E4 semi_edge | 0.168 | 0.670 | 0.743 | 0.171 |
| 100% | E1 gt | **0.153** | **0.595** | **0.781** | **0.153** |
| 100% | E4 semi_edge | 0.164 | 0.661 | 0.748 | 0.166 |

- E1 keeps improving until the last step. Each labeled image is seen only ~17 (25%) and
  ~4 (100%) times, so there is no memorization.
- E4 stays at 0.164–0.170 from 5% to 100% labels, and its training SILog stays at ~0.18.
- Twice the steps barely help at 100% (`small_long_100`, E1, 48k steps with EMA and mirror-image
  validation): 0.152 / 0.585 / 0.787 at step 21k, final 0.154. The training SILog keeps falling
  (0.097 at 24k, 0.077 at 48k), so the schedule is not what limits it.

### `main_1_5`: long training (63k steps, 3 seeds, mean)

| Labeled | Recipe | AbsRel ↓ | RMSE ↓ | δ<1.25 ↑ | Final AbsRel |
|---|---|---|---|---|---|
| 1% | E1 gt | 0.199 ± 0.002 | 0.713 | 0.676 | 0.205 ± 0.003 |
| 1% | E4 semi_edge | **0.182 ± 0.002** | **0.712** | **0.710** | 0.196 ± 0.011 |
| 5% | E1 gt | **0.165 ± 0.001** | **0.634** | **0.748** | **0.167 ± 0.001** |
| 5% | E4 semi_edge | 0.166 ± 0.001 | 0.672 | 0.744 | 0.171 ± 0.002 |

- At 1% E4 reaches 0.180–0.184 on every seed, but degrades late on two seeds
  (final 0.191 / 0.212 / 0.185) while its predicted scale drifts.
- With 24k steps (`fix_1_short`) E4 no longer degrades, so all later groups use 24k steps.

---

## Test set

The 654 NYU Depth V2 test images (Eigen split, rooms not in the training pool). The student
predicts at 256×192; the prediction is upsampled to 640×480 and scored inside the Eigen crop on
pixels between 0.001 and 10 m. Metrics are computed per image and averaged. AbsRel below is the
raw metric depth, with no per-image scaling. Every number is the best-on-validation checkpoint.

- `test_final`: every training group, evaluated once after all training runs had ended.
- `test_seeds`: `gtmask_seeds` and `e1_25_seeds`, run afterwards with settings fixed before the
  test (see above), so the 5% and 25% rows have three seeds.
- `test_teacher`: the teacher, aligned per image (an upper bound; see the published results below).

### Effect of the teacher by label budget (test, small student, 24k steps)

![Test AbsRel by label budget](../figures/test_budget.png)

| Labeled | E1 gt | E4 semi_edge | E4 + decay | E4 + decay + GT mask | Best vs E1 |
|---|---|---|---|---|---|
| 1% (462) | 0.195 ± 0.001 (3) | **0.169 ± 0.003** (3) | 0.177 | 0.188 | **−13%** (E4) |
| 5% (2,312) | 0.166 ± 0.001 (3) | 0.164 ± 0.001 (3) | 0.159 | **0.158 ± 0.003** (3) | **−5%** (GT mask) |
| 25% (11,562) | 0.154 ± 0.000 (3) | 0.157 | 0.153 | **0.151 ± 0.001** (3) | −2% (GT mask) |
| 100% (46,248) | **0.150** | 0.155 | 0.151 | 0.152 | – |

The number of seeds is in brackets; the rest have one seed. RMSE and δ1 of the same models:

| Labeled | E1 gt | E4 semi_edge | E4 + decay | E4 + decay + GT mask |
|---|---|---|---|---|
| 1% | 0.646 / 0.698 | **0.580 / 0.754** | 0.593 / 0.741 | 0.640 / 0.700 |
| 5% | 0.568 / 0.762 | 0.554 / 0.770 | **0.542 / 0.778** | 0.554 / 0.773 |
| 25% | 0.540 / 0.783 | **0.538** / 0.782 | 0.549 / 0.779 | 0.543 / **0.783** |
| 100% | **0.526 / 0.794** | 0.543 / 0.782 | 0.536 / 0.788 | 0.538 / 0.786 |

- The test set gives the same picture as validation. At 1% the teacher cuts AbsRel by 13%
  (3 seeds each, the difference is ~9 times the larger std).
- At 5% the teacher still helps once it is kept off the labeled images (−5%, all three seeds
  below E1).
- At 25% and 100% the best teacher settings are within 2% of labels only.

### Other checks at 1% labels (test, E1 → E4, one seed unless noted)

![Teacher gain under each check at 1%](../figures/test_checks_1.png)

| Check | E1 gt | E4 semi_edge | Change |
|---|---|---|---|
| Labeled subset k=1 | 0.199 | 0.175 | −12% |
| Labeled subset k=2 | 0.200 | 0.175 | −13% |
| Student tiny (~1M) | 0.214 | 0.199 | −7% |
| Student base (~4M) | 0.188 | 0.182 | −4% |
| Augmentation (`--aug`) | 0.195 | 0.173 | −11% |
| Weight decay 0.01 | 0.193 | 0.168 | −13% |
| Dropout 0.2 | 0.198 | 0.185 | −6% |
| 63k steps (3 seeds) | 0.197 | 0.180 | −9% |

Ablation (seed 0): E2 `gt_t` 0.191 at 1% and 0.164 at 5%; E3 `semi` 0.167 at 1% and 0.157 at 5%.
E3 (no edge loss) is as good as E4 or slightly better, as on validation.

### Where the teacher helps (test)

![Scale-aligned AbsRel and AbsRel by distance](../figures/test_errors.png)

"Aligned" scales each prediction by median(real) / median(predicted), so it measures the shape of
the depth map without its overall scale. Same models as the main test table.

| Labeled | E1 raw | E1 aligned | E4 raw | E4 aligned | Aligned E4 vs E1 |
|---|---|---|---|---|---|
| 1% | 0.195 | 0.162 | **0.169** | **0.132** | −19% |
| 5% | 0.166 | 0.137 | 0.164 | 0.128 | −7% |
| 25% | 0.154 | 0.128 | 0.157 | 0.124 | −3% |
| 100% | 0.150 | 0.125 | 0.155 | 0.125 | 0% |

- The teacher improves the shape of the depth map more than its scale. At 1% the aligned error
  falls by 19% and the raw error by 13%; the part due to scale (raw − aligned, ~0.03–0.04) is about
  the same for E1 and E4. The scale has to come from the labels.
- In shape, 1% labels with the teacher (0.132) are close to 25% labels without it (0.128); in raw
  AbsRel 1% with the teacher (0.169) is close to 5% without it (0.166).
- Even at 25% the teacher still gives a better shape (0.124 against 0.128), but the raw error is
  worse: what E4 loses with many labels is the scale.
- By distance at 1% the gain is largest for near pixels (< 3 m, 67% of pixels: 0.205 → 0.176) and
  smallest beyond 6 m (0.294 → 0.280). At 5% and above E4 is worse than E1 beyond 6 m (0.289
  against 0.267): the teacher loss is computed on inverse depth, where far depths are compressed.

### Examples (test)

Four test images evenly spaced over the set, not picked by result (`scripts/qualitative.py`, best
checkpoints of seed 0). The teacher is aligned per image to the real depth; the students are not.

![Test examples](../figures/qualitative.png)

- At 1% the teacher mostly fixes the layout: in #131 E1 gets the wall and shelves wrong
  (AbsRel 0.235), E4 follows the room's shape (0.140), close to E1 with all labels (0.124).
- Object outlines (the chair in #261 and #392) are much sharper with the teacher.
- Both 1% students get the overall scale of #392 wrong (the back wall is placed too far), and E4
  more so (0.468 against 0.426): the scale comes from the labels, and the teacher cannot fix it.

### Published results on the same test set (for reference)

| Model | Labels | AbsRel ↓ | RMSE ↓ | δ1 ↑ |
|---|---|---|---|---|
| Our teacher, Depth Anything V2 Small, aligned per image (`test_teacher`) | – | 0.062 | 0.297 | 0.956 |
| Eigen & Fergus (2015) | all | 0.158 | 0.641 | 0.769 |
| FastDepth (Wofk et al., 2019), MobileNet | all | – | 0.604 | 0.771 |
| **Ours, small student (3.15M), E1** | **100%** | **0.150** | **0.526** | **0.794** |
| **Ours, small student, E4** | **1%** | **0.169** | **0.580** | **0.754** |
| Laina et al. (2016), ResNet-50 | all | 0.127 | 0.573 | 0.811 |
| DORN (Fu et al., 2018) | all | 0.115 | 0.509 | 0.828 |
| BTS (Lee et al., 2019) | all | 0.110 | 0.392 | 0.885 |

Not a strict comparison: resolution, training data and the RMSE average differ (ours is the mean
of per-image RMSE, which is lower than one RMSE over all pixels).

The teacher row is an upper bound, not a usable model: its relative output is scaled and shifted
per image to fit the real depth, which a student never sees (`scripts/evaluate_test.py --teacher
small`, full-size input, same crop). On the test set it gets 0.062, close to the 0.053 that the
Depth Anything V2 paper reports for the Small model on NYU with the same kind of per-image
alignment. The 0.110 of the validation reference comes from a harder protocol: the teacher output
stored at 256×192, no Eigen crop and 25 held-out rooms (the students too are 0–0.005 worse on
validation than on test).

---

## All official results

Every official run with every metric, taken from the `report.json` files. Mean (± std) over seeds
when there are several. **Best** = the checkpoint with the lowest validation AbsRel ("Best at" is
its step for each seed); **final** = the last step. δ1–δ3: share of pixels within 1.25, 1.25² and
1.25³ of the real depth.

| Folder | Labeled | Recipe | Student | Steps | Seeds | AbsRel ↓ | RMSE ↓ | δ1 ↑ | δ2 ↑ | δ3 ↑ | log10 ↓ | Best at | Final AbsRel ↓ | Final RMSE ↓ | Final δ1 ↑ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `main_1_5` | 1% (462) | E1 gt | small | 63k | 3 | 0.199 ± 0.002 | 0.713 | 0.676 | 0.914 | 0.977 | 0.084 | 15k/21k/24k | 0.205 ± 0.003 | 0.727 | 0.664 |
| `main_1_5` | 1% (462) | E4 semi_edge | small | 63k | 3 | 0.182 ± 0.002 | 0.712 | 0.710 | 0.919 | 0.971 | 0.081 | 21k/12k/45k | 0.196 ± 0.011 | 0.743 | 0.684 |
| `main_1_5` | 5% (2,312) | E1 gt | small | 63k | 3 | 0.165 ± 0.001 | 0.634 | 0.748 | 0.940 | 0.984 | 0.071 | 30k/30k/36k | 0.167 ± 0.001 | 0.638 | 0.742 |
| `main_1_5` | 5% (2,312) | E4 semi_edge | small | 63k | 3 | 0.166 ± 0.001 | 0.672 | 0.744 | 0.929 | 0.976 | 0.074 | 18k/51k/39k | 0.171 ± 0.002 | 0.682 | 0.727 |
| `fix_1_short` | 1% (462) | E1 gt | small | 24k | 3 | 0.199 ± 0.001 | 0.712 | 0.676 | 0.914 | 0.978 | 0.084 | 15k/18k/21k | 0.200 ± 0.001 | 0.711 | 0.676 |
| `fix_1_short` | 1% (462) | E4 semi_edge | small | 24k | 3 | 0.176 ± 0.001 | 0.705 | 0.725 | 0.923 | 0.973 | 0.078 | 21k/15k/21k | 0.181 ± 0.003 | 0.705 | 0.717 |
| `main_5_short` | 5% (2,312) | E1 gt | small | 24k | 3 | 0.166 ± 0.001 | 0.635 | 0.744 | 0.941 | 0.986 | 0.072 | 18k/21k/18k | 0.166 ± 0.001 | 0.635 | 0.744 |
| `main_5_short` | 5% (2,312) | E4 semi_edge | small | 24k | 3 | 0.170 ± 0.001 | 0.675 | 0.736 | 0.930 | 0.976 | 0.075 | 18k/21k/24k | 0.172 ± 0.000 | 0.672 | 0.736 |
| `subsets_1_k1` | 1% (462) | E1 gt | small | 24k | 1 | 0.202 | 0.738 | 0.657 | 0.908 | 0.976 | 0.086 | 18k | 0.202 | 0.737 | 0.657 |
| `subsets_1_k1` | 1% (462) | E4 semi_edge | small | 24k | 1 | 0.180 | 0.718 | 0.723 | 0.924 | 0.973 | 0.079 | 21k | 0.180 | 0.721 | 0.721 |
| `subsets_1_k2` | 1% (462) | E1 gt | small | 24k | 1 | 0.199 | 0.708 | 0.684 | 0.915 | 0.975 | 0.082 | 15k | 0.201 | 0.709 | 0.679 |
| `subsets_1_k2` | 1% (462) | E4 semi_edge | small | 24k | 1 | 0.177 | 0.683 | 0.735 | 0.930 | 0.973 | 0.076 | 15k | 0.180 | 0.689 | 0.732 |
| `ablation_1_5` | 1% (462) | E2 gt_t | small | 24k | 1 | 0.195 | 0.737 | 0.676 | 0.909 | 0.969 | 0.086 | 21k | 0.199 | 0.718 | 0.685 |
| `ablation_1_5` | 1% (462) | E3 semi | small | 24k | 1 | 0.177 | 0.710 | 0.713 | 0.916 | 0.972 | 0.080 | 21k | 0.180 | 0.699 | 0.717 |
| `ablation_1_5` | 5% (2,312) | E2 gt_t | small | 24k | 1 | 0.174 | 0.690 | 0.723 | 0.925 | 0.977 | 0.077 | 21k | 0.176 | 0.685 | 0.720 |
| `ablation_1_5` | 5% (2,312) | E3 semi | small | 24k | 1 | 0.172 | 0.699 | 0.726 | 0.923 | 0.974 | 0.078 | 21k | 0.176 | 0.677 | 0.732 |
| `students_1_tiny` | 1% (462) | E1 gt | tiny | 24k | 1 | 0.224 | 0.785 | 0.614 | 0.892 | 0.970 | 0.094 | 15k | 0.225 | 0.778 | 0.618 |
| `students_1_tiny` | 1% (462) | E4 semi_edge | tiny | 24k | 1 | 0.203 | 0.744 | 0.675 | 0.905 | 0.968 | 0.086 | 12k | 0.207 | 0.747 | 0.663 |
| `students_1_base` | 1% (462) | E1 gt | base | 24k | 1 | 0.190 | 0.682 | 0.701 | 0.927 | 0.981 | 0.079 | 12k | 0.196 | 0.685 | 0.695 |
| `students_1_base` | 1% (462) | E4 semi_edge | base | 24k | 1 | 0.174 | 0.670 | 0.749 | 0.931 | 0.974 | 0.075 | 18k | 0.184 | 0.693 | 0.736 |
| `budgets_25_100` | 25% (11,562) | E1 gt | small | 24k | 1 | 0.156 | 0.622 | 0.762 | 0.947 | 0.987 | 0.069 | 24k | 0.156 | 0.622 | 0.762 |
| `budgets_25_100` | 25% (11,562) | E4 semi_edge | small | 24k | 1 | 0.168 | 0.670 | 0.743 | 0.931 | 0.976 | 0.074 | 21k | 0.171 | 0.683 | 0.733 |
| `budgets_25_100` | 100% (46,248) | E1 gt | small | 24k | 1 | 0.153 | 0.595 | 0.781 | 0.954 | 0.987 | 0.066 | 24k | 0.153 | 0.595 | 0.781 |
| `budgets_25_100` | 100% (46,248) | E4 semi_edge | small | 24k | 1 | 0.164 | 0.661 | 0.748 | 0.934 | 0.977 | 0.073 | 21k | 0.166 | 0.666 | 0.745 |
| `reg_1_aug` | 1% (462) | E1 gt | small | 24k | 1 | 0.195 | 0.673 | 0.705 | 0.926 | 0.980 | 0.079 | 24k | 0.195 | 0.673 | 0.705 |
| `reg_1_aug` | 1% (462) | E4 semi_edge | small | 24k | 1 | 0.173 | 0.663 | 0.739 | 0.932 | 0.979 | 0.075 | 18k | 0.183 | 0.668 | 0.730 |
| `reg_1_wd` | 1% (462) | E1 gt | small | 24k | 1 | 0.198 | 0.716 | 0.668 | 0.911 | 0.977 | 0.085 | 21k | 0.199 | 0.712 | 0.670 |
| `reg_1_wd` | 1% (462) | E4 semi_edge | small | 24k | 1 | 0.173 | 0.698 | 0.731 | 0.922 | 0.973 | 0.078 | 21k | 0.175 | 0.690 | 0.730 |
| `reg_1_drop` | 1% (462) | E1 gt | small | 24k | 1 | 0.204 | 0.729 | 0.662 | 0.908 | 0.976 | 0.086 | 21k | 0.206 | 0.724 | 0.665 |
| `reg_1_drop` | 1% (462) | E4 semi_edge | small | 24k | 1 | 0.192 | 0.710 | 0.687 | 0.917 | 0.974 | 0.082 | 9k | 0.206 | 0.709 | 0.680 |
| `decay_1_5_25` | 1% (462) | E4 semi_edge + decay | small | 24k | 1 | 0.175 | 0.680 | 0.735 | 0.926 | 0.974 | 0.076 | 15k | 0.183 | 0.724 | 0.720 |
| `decay_1_5_25` | 5% (2,312) | E4 semi_edge + decay | small | 24k | 1 | 0.163 | 0.631 | 0.749 | 0.945 | 0.987 | 0.071 | 24k | 0.163 | 0.631 | 0.749 |
| `decay_1_5_25` | 25% (11,562) | E4 semi_edge + decay | small | 24k | 1 | 0.159 | 0.630 | 0.752 | 0.947 | 0.986 | 0.071 | 24k | 0.159 | 0.630 | 0.752 |
| `decay_100` | 100% (46,248) | E4 semi_edge + decay | small | 24k | 1 | 0.157 | 0.628 | 0.761 | 0.948 | 0.988 | 0.069 | 24k | 0.157 | 0.628 | 0.761 |
| `gtmask_decay` | 1% (462) | E4 semi_edge + decay + GT mask | small | 24k | 1 | 0.189 | 0.736 | 0.683 | 0.914 | 0.972 | 0.085 | 9k | 0.216 | 0.887 | 0.628 |
| `gtmask_decay` | 5% (2,312) | E4 semi_edge + decay + GT mask | small | 24k | 1 | 0.159 | 0.654 | 0.753 | 0.938 | 0.985 | 0.071 | 21k | 0.160 | 0.640 | 0.760 |
| `gtmask_decay` | 25% (11,562) | E4 semi_edge + decay + GT mask | small | 24k | 1 | 0.154 | 0.625 | 0.766 | 0.948 | 0.988 | 0.068 | 21k | 0.154 | 0.626 | 0.764 |
| `gtmask_decay` | 100% (46,248) | E4 semi_edge + decay + GT mask | small | 24k | 1 | 0.157 | 0.606 | 0.769 | 0.948 | 0.987 | 0.068 | 24k | 0.157 | 0.606 | 0.769 |
| `gtmask_seeds` | 5% (2,312) | E4 semi_edge + decay + GT mask | small | 24k | 2 (seeds 1, 2) | 0.163 | 0.646 | 0.746 | 0.939 | 0.985 | 0.071 | 24k | 0.163 | 0.646 | 0.746 |
| `gtmask_seeds` | 25% (11,562) | E4 semi_edge + decay + GT mask | small | 24k | 2 (seeds 1, 2) | 0.155 | 0.623 | 0.765 | 0.948 | 0.987 | 0.069 | 24k | 0.155 | 0.623 | 0.765 |
| `e1_25_seeds` | 25% (11,562) | E1 gt | small | 24k | 2 (seeds 1, 2) | 0.157 | 0.612 | 0.769 | 0.947 | 0.987 | 0.068 | 21–24k | 0.157 | 0.606 | 0.773 |
| `floor_1_5` | 1% (462) | E4 semi_edge + decay to 0.25 | small | 24k | 1 | 0.176 | 0.714 | 0.715 | 0.918 | 0.972 | 0.081 | 21k | 0.177 | 0.701 | 0.720 |
| `floor_1_5` | 5% (2,312) | E4 semi_edge + decay to 0.25 | small | 24k | 1 | 0.167 | 0.669 | 0.734 | 0.933 | 0.981 | 0.074 | 21k | 0.169 | 0.646 | 0.738 |
| `teacher_base_1_5` | 1% (462) | E4 semi_edge, Base teacher | small | 24k | 1 | 0.176 | 0.703 | 0.721 | 0.920 | 0.974 | 0.078 | 21k | 0.178 | 0.693 | 0.723 |
| `teacher_base_1_5` | 5% (2,312) | E4 semi_edge, Base teacher | small | 24k | 1 | 0.169 | 0.687 | 0.733 | 0.930 | 0.978 | 0.076 | 21k | 0.174 | 0.677 | 0.732 |
| `teacher_large_1_5` | 1% (462) | E4 semi_edge, Large teacher | small | 24k | 1 | 0.178 | 0.720 | 0.716 | 0.912 | 0.969 | 0.081 | 21k | 0.182 | 0.704 | 0.721 |
| `teacher_large_1_5` | 5% (2,312) | E4 semi_edge, Large teacher | small | 24k | 1 | 0.166 | 0.664 | 0.745 | 0.933 | 0.975 | 0.074 | 18k | 0.172 | 0.676 | 0.731 |
| `student_base_25` | 25% (11,562) | E4 semi_edge + decay + GT mask | base | 24k | 1 | 0.152 | 0.600 | 0.784 | 0.951 | 0.989 | 0.066 | 21k | 0.154 | 0.619 | 0.768 |
| `student_base_100` | 100% (46,248) | E1 gt | base | 24k | 1 | 0.153 | 0.588 | 0.782 | 0.955 | 0.989 | 0.066 | 18k | 0.155 | 0.599 | 0.775 |
| `fix_1_decay` | 1% (462) | E4 semi_edge + decay | small | 63k | 3 | 0.178 ± 0.007 | 0.698 | 0.718 | 0.922 | 0.973 | 0.079 | 21k/12k/24k | 0.220 ± 0.026 | 0.844 | 0.644 |
| `ema_1_5` | 1% (462) | E4 semi_edge, EMA + encoder LR ×0.1 | small | 24k | 1 | 0.194 | 0.731 | 0.675 | 0.915 | 0.973 | 0.085 | 24k | 0.194 | 0.731 | 0.675 |
| `ema_1_5` | 5% (2,312) | E4 semi_edge, EMA + encoder LR ×0.1 | small | 24k | 1 | 0.186 | 0.727 | 0.694 | 0.915 | 0.972 | 0.083 | 24k | 0.186 | 0.727 | 0.694 |
| `ema_only_1_5` | 1% (462) | E4 semi_edge, EMA | small | 24k | 1 | 0.176 | 0.670 | 0.740 | 0.925 | 0.975 | 0.076 | 12k | 0.177 | 0.687 | 0.730 |
| `ema_only_1_5` | 5% (2,312) | E4 semi_edge, EMA | small | 24k | 1 | 0.166 | 0.655 | 0.749 | 0.935 | 0.978 | 0.073 | 15k | 0.168 | 0.668 | 0.736 |
| `strongaug_1_5` | 1% (462) | E4 semi_edge + strong aug | small | 24k | 1 | 0.176 | 0.667 | 0.738 | 0.929 | 0.976 | 0.076 | 18k | 0.179 | 0.664 | 0.736 |
| `strongaug_1_5` | 5% (2,312) | E4 semi_edge + strong aug | small | 24k | 1 | 0.164 | 0.651 | 0.752 | 0.937 | 0.979 | 0.072 | 18k | 0.167 | 0.643 | 0.748 |
| `strongaug_decay_5` | 5% (2,312) | E4 semi_edge + decay + GT mask + strong aug | small | 24k | 3 | 0.159 ± 0.001 | 0.625 | 0.760 | 0.947 | 0.986 | 0.070 | 21k/21k/18k | 0.161 ± 0.001 | 0.624 | 0.758 |
| `places_1_5` | 1% (462) | E4 semi_edge + Places365 | small | 24k | 1 | 0.177 | 0.692 | 0.724 | 0.924 | 0.974 | 0.078 | 21k | 0.178 | 0.686 | 0.726 |
| `places_1_5` | 5% (2,312) | E4 semi_edge + Places365 | small | 24k | 1 | 0.164 | 0.659 | 0.749 | 0.935 | 0.977 | 0.073 | 21k | 0.168 | 0.649 | 0.746 |
| `places_decay_5` | 5% (2,312) | E4 semi_edge + decay + GT mask + strong aug + Places365 | small | 24k | 3 | 0.159 ± 0.001 | 0.622 | 0.764 | 0.947 | 0.986 | 0.069 | 24k/21k/24k | 0.159 ± 0.002 | 0.621 | 0.764 |
| `b3_e1_100` | 100% (46,248) | E1 gt | b3 | 24k | 1 | 0.144 | 0.574 | 0.802 | 0.956 | 0.990 | 0.062 | 21k | 0.145 | 0.573 | 0.803 |
| `hp_lt_025` | 1% (462) | E4 semi_edge, λ_t 0.25 | small | 24k | 1 | 0.195 | 0.755 | 0.677 | 0.906 | 0.967 | 0.087 | 9k | 0.223 | 0.893 | 0.617 |
| `hp_lt_05` | 1% (462) | E4 semi_edge, λ_t 0.5 | small | 24k | 1 | 0.185 | 0.707 | 0.699 | 0.915 | 0.972 | 0.082 | 9k | 0.198 | 0.781 | 0.683 |
| `hp_lt_2` | 1% (462) | E4 semi_edge, λ_t 2 | small | 24k | 1 | 0.180 | 0.702 | 0.711 | 0.918 | 0.973 | 0.080 | 21k | 0.182 | 0.690 | 0.718 |
| `hp_lr_2e4` | 1% (462) | E1 gt, lr 2e-4 | small | 24k | 1 | 0.207 | 0.738 | 0.650 | 0.903 | 0.977 | 0.088 | 21k | 0.208 | 0.732 | 0.654 |
| `hp_lr_2e4` | 1% (462) | E4 semi_edge, lr 2e-4 | small | 24k | 1 | 0.181 | 0.717 | 0.704 | 0.914 | 0.972 | 0.082 | 21k | 0.183 | 0.706 | 0.707 |
| `hp_lr_1e3` | 1% (462) | E1 gt, lr 1e-3 | small | 24k | 1 | 0.198 | 0.710 | 0.685 | 0.914 | 0.975 | 0.082 | 15k | 0.198 | 0.713 | 0.686 |
| `hp_lr_1e3` | 1% (462) | E4 semi_edge, lr 1e-3 | small | 24k | 1 | 0.175 | 0.711 | 0.720 | 0.916 | 0.972 | 0.079 | 18k | 0.176 | 0.706 | 0.720 |
| `hp_le_1` | 1% (462) | E4 semi_edge, λ_e 1 | small | 24k | 1 | 0.179 | 0.690 | 0.725 | 0.924 | 0.973 | 0.078 | 12k | 0.181 | 0.707 | 0.713 |
| `v2s_e1_100` | 100% (46,248) | E1 gt | v2s | 24k | 1 | 0.136 | 0.540 | 0.827 | 0.962 | 0.991 | 0.058 | 21k | 0.137 | 0.545 | 0.822 |
| `b3_e1_1_5` | 1% (462) | E1 gt | b3 | 24k | 1 | 0.183 | 0.682 | 0.707 | 0.930 | 0.981 | 0.078 | 12k | 0.189 | 0.665 | 0.715 |
| `b3_e1_1_5` | 5% (2,312) | E1 gt | b3 | 24k | 1 | 0.154 | 0.590 | 0.777 | 0.951 | 0.988 | 0.066 | 18k | 0.155 | 0.594 | 0.773 |
| `b3_e4_1_5_tsmall` | 1% (462) | E4 semi_edge | b3 | 24k | 1 | 0.165 | 0.666 | 0.754 | 0.935 | 0.976 | 0.073 | 21k | 0.169 | 0.653 | 0.753 |
| `b3_e4_1_5_tsmall` | 5% (2,312) | E4 semi_edge | b3 | 24k | 1 | 0.160 | 0.650 | 0.769 | 0.939 | 0.977 | 0.071 | 21k | 0.173 | 0.639 | 0.764 |
| `v2s_e4_1_5_tsmall` | 1% (462) | E4 semi_edge | v2s | 24k | 1 | 0.161 | 0.676 | 0.753 | 0.929 | 0.975 | 0.074 | 21k | 0.176 | 0.683 | 0.751 |
| `v2s_e4_1_5_tsmall` | 5% (2,312) | E4 semi_edge | v2s | 24k | 1 | 0.151 | 0.635 | 0.781 | 0.943 | 0.979 | 0.068 | 21k | 0.161 | 0.614 | 0.793 |
| `b3_best_5` | 5% (2,312) | E4 semi_edge + decay + GT mask + strong aug | b3 | 24k | 1 | 0.147 | 0.570 | 0.802 | 0.957 | 0.988 | 0.063 | 24k | 0.147 | 0.570 | 0.802 |
| `feat5_1_5` | 1% (462) | E4 semi_edge + features, λ_f 5 | small | 24k | 1 | 0.175 | 0.702 | 0.720 | 0.919 | 0.971 | 0.079 | 21k | 0.180 | 0.695 | 0.718 |
| `feat5_1_5` | 5% (2,312) | E4 semi_edge + features, λ_f 5 | small | 24k | 1 | 0.169 | 0.664 | 0.749 | 0.934 | 0.977 | 0.074 | 15k | 0.172 | 0.666 | 0.737 |
| `feat20_1_5` | 1% (462) | E4 semi_edge + features, λ_f 20 | small | 24k | 1 | 0.177 | 0.703 | 0.719 | 0.922 | 0.974 | 0.079 | 21k | 0.181 | 0.699 | 0.716 |
| `feat20_1_5` | 5% (2,312) | E4 semi_edge + features, λ_f 20 | small | 24k | 1 | 0.165 | 0.671 | 0.743 | 0.932 | 0.976 | 0.074 | 21k | 0.169 | 0.660 | 0.743 |
| `feat20_5_seeds` | 5% (2,312) | E4 semi_edge + features, λ_f 20 | small | 24k | 2 (seeds 1, 2) | 0.166 | 0.674 | 0.744 | 0.932 | 0.975 | 0.074 | 21k | 0.168 | 0.662 | 0.748 |
| `b3_best_5_seeds` | 5% (2,312) | E4 semi_edge + decay + GT mask + strong aug | b3 | 24k | 2 (seeds 1, 2) | 0.150 ± 0.000 | 0.577 | 0.800 | 0.953 | 0.986 | 0.064 | 21k/18k | 0.151 ± 0.000 | 0.574 | 0.804 |
| `b3_e1_5_seeds` | 5% (2,312) | E1 gt | b3 | 24k | 2 (seeds 1, 2) | 0.151 ± 0.000 | 0.586 | 0.785 | 0.953 | 0.988 | 0.065 | 18k/21k | 0.152 ± 0.000 | 0.585 | 0.785 |
| `v2s_best_5` | 5% (2,312) | E4 semi_edge + decay + GT mask + strong aug | v2s | 24k | 1 | 0.142 | 0.568 | 0.806 | 0.958 | 0.989 | 0.062 | 24k | 0.142 | 0.568 | 0.806 |
| `v2s_e1_1_5` | 1% (462) | E1 gt | v2s | 24k | 1 | 0.175 | 0.644 | 0.744 | 0.939 | 0.982 | 0.073 | 12k | 0.178 | 0.640 | 0.739 |
| `v2s_e1_1_5` | 5% (2,312) | E1 gt | v2s | 24k | 1 | 0.145 | 0.562 | 0.812 | 0.956 | 0.986 | 0.061 | 18k | 0.146 | 0.565 | 0.808 |
| `ftm_1` | 1% (462) | E4 semi_edge, fine-tuned teacher, metric loss | small | 24k | 1 | 0.162 | 0.630 | 0.747 | 0.946 | 0.986 | 0.071 | 24k | 0.162 | 0.630 | 0.747 |
| `fts_1` | 1% (462) | E4 semi_edge, fine-tuned teacher, shape-only loss | small | 24k | 1 | 0.166 | 0.652 | 0.729 | 0.934 | 0.985 | 0.074 | 12k | 0.170 | 0.653 | 0.731 |
| `ftm_5` | 5% (2,312) | E4 semi_edge, fine-tuned teacher, metric loss | small | 24k | 1 | 0.155 | 0.607 | 0.775 | 0.949 | 0.987 | 0.067 | 21k | 0.155 | 0.608 | 0.774 |
| `fts_5` | 5% (2,312) | E4 semi_edge, fine-tuned teacher, shape-only loss | small | 24k | 1 | 0.155 | 0.613 | 0.773 | 0.949 | 0.987 | 0.067 | 18k | 0.157 | 0.620 | 0.769 |
| `v2s_best_5_tbase` | 5% (2,312) | E4 semi_edge + decay + GT mask + strong aug, Base teacher | v2s | 24k | 1 | 0.142 | 0.558 | 0.812 | 0.959 | 0.989 | 0.061 | 24k | 0.142 | 0.558 | 0.812 |
| `v2s_e4_1_5_tbase` | 1% (462) | E4 semi_edge, Base teacher | v2s | 24k | 1 | 0.162 | 0.658 | 0.762 | 0.932 | 0.974 | 0.072 | 12k | 0.207 | 0.816 | 0.705 |
| `v2s_e4_1_5_tbase` | 5% (2,312) | E4 semi_edge, Base teacher | v2s | 24k | 1 | 0.151 | 0.635 | 0.788 | 0.943 | 0.978 | 0.067 | 21k | 0.160 | 0.622 | 0.793 |
| `tinyvit_1_5` | 1% (462) | E1 gt | tinyvit | 24k | 1 | 0.174 | 0.616 | 0.741 | 0.945 | 0.987 | 0.072 | 12k | 0.179 | 0.619 | 0.738 |
| `tinyvit_1_5` | 1% (462) | E4 semi_edge | tinyvit | 24k | 1 | 0.162 | 0.633 | 0.767 | 0.940 | 0.977 | 0.071 | 12k | 0.178 | 0.646 | 0.745 |
| `tinyvit_1_5` | 5% (2,312) | E1 gt | tinyvit | 24k | 1 | 0.147 | 0.566 | 0.796 | 0.961 | 0.990 | 0.063 | 21k | 0.149 | 0.562 | 0.797 |
| `tinyvit_1_5` | 5% (2,312) | E4 semi_edge | tinyvit | 24k | 1 | 0.155 | 0.626 | 0.773 | 0.941 | 0.980 | 0.069 | 21k | 0.161 | 0.595 | 0.783 |
| `tinyvit_ema_1` | 1% (462) | E4 semi_edge + EMA | tinyvit | 24k | 1 | 0.162 | 0.629 | 0.769 | 0.942 | 0.978 | 0.070 | 18k | 0.164 | 0.635 | 0.761 |
| `tinyvit_best_5` | 5% (2,312) | E4 semi_edge + decay + GT mask + strong aug | tinyvit | 24k | 1 | 0.142 | 0.553 | 0.811 | 0.964 | 0.991 | 0.060 | 24k | 0.142 | 0.553 | 0.811 |
| `base_5` | 5% (2,312) | E1 gt | base | 24k | 1 | 0.159 | 0.604 | 0.770 | 0.949 | 0.986 | 0.068 | 18k | 0.159 | 0.610 | 0.764 |
| `base_5` | 5% (2,312) | E4 semi_edge | base | 24k | 1 | 0.166 | 0.673 | 0.741 | 0.932 | 0.978 | 0.074 | 21k | 0.175 | 0.646 | 0.746 |
| `tinyvit_best_5_seeds` | 5% (2,312) | E4 semi_edge + decay + GT mask + strong aug | tinyvit | 24k | 2 (seeds 1, 2) | 0.139 ± 0.000 | 0.546 | 0.818 | 0.963 | 0.991 | 0.059 | 21k/21k | 0.140 ± 0.000 | 0.541 | 0.820 |
| `tinyvit_e1_5_seeds` | 5% (2,312) | E1 gt | tinyvit | 24k | 2 (seeds 1, 2) | 0.147 ± 0.002 | 0.560 | 0.797 | 0.961 | 0.990 | 0.062 | 24k/21k | 0.147 ± 0.002 | 0.560 | 0.797 |
| `tinyvit_e1_1_seeds` | 1% (462) | E1 gt | tinyvit | 24k | 2 (seeds 1, 2) | 0.173 ± 0.001 | 0.624 | 0.737 | 0.942 | 0.987 | 0.072 | 15k/15k | 0.177 ± 0.002 | 0.622 | 0.736 |
| `tinyvit_ema_1_seeds` | 1% (462) | E4 semi_edge + EMA | tinyvit | 24k | 2 (seeds 1, 2) | 0.164 ± 0.001 | 0.637 | 0.763 | 0.940 | 0.979 | 0.071 | 12k/15k | 0.166 ± 0.001 | 0.654 | 0.751 |
| `tinyvit_ftm_ema_1` | 1% (462) | E4 semi_edge + EMA, fine-tuned teacher, metric loss | tinyvit | 24k | 1 | 0.145 | 0.542 | 0.806 | 0.963 | 0.991 | 0.061 | 24k | 0.145 | 0.542 | 0.806 |
| `small_long_100` | 100% (46,248) | E1 gt + EMA, mirror-image validation | small | 48k | 1 | 0.152 | 0.585 | 0.787 | 0.952 | 0.987 | 0.065 | 21k | 0.154 | 0.590 | 0.775 |
| `small_long_100_repeat` | 100% (46,248) | E1 gt + EMA, mirror-image validation (repeat of seed 0) | small | 48k | 1 | 0.153 | 0.597 | 0.781 | 0.954 | 0.989 | 0.065 | 15k | 0.154 | 0.596 | 0.774 |
| `small_long_100_seeds` | 100% (46,248) | E1 gt + EMA, mirror-image validation | small | 48k | 2 (seeds 1, 2) | 0.148 ± 0.001 | 0.579 | 0.790 | 0.954 | 0.989 | 0.064 | 18k/30k | 0.150 ± 0.000 | 0.583 | 0.783 |
| `small_ftm_100` | 100% (46,248) | E4 semi_edge + EMA, teacher fine-tuned on all labels, metric loss, mirror-image validation | small | 48k | 1 | 0.148 | 0.579 | 0.791 | 0.953 | 0.989 | 0.064 | 33k | 0.149 | 0.581 | 0.789 |
| `small_ftm_100_seeds` | 100% (46,248) | E4 semi_edge + EMA, teacher fine-tuned on all labels, metric loss, mirror-image validation | small | 48k | 2 (seeds 1, 2) | 0.149 ± 0.001 | 0.579 | 0.791 | 0.953 | 0.988 | 0.064 | 24k/42k | 0.150 ± 0.001 | 0.582 | 0.788 |
| `v2s_long_100` | 100% (46,248) | E1 gt + EMA, mirror-image validation | v2s | 48k | 1 | 0.135 | 0.534 | 0.824 | 0.963 | 0.991 | 0.058 | 39k | 0.135 | 0.538 | 0.823 |
| `v2s_ftm_100` | 100% (46,248) | E4 semi_edge + EMA, teacher fine-tuned on all labels, metric loss, mirror-image validation | v2s | 48k | 1 | 0.132 | 0.525 | 0.836 | 0.964 | 0.991 | 0.057 | 48k | 0.132 | 0.525 | 0.836 |

---

## Pilot runs

Validation on **300 images** from held-out rooms (`feasibility`: 200 random images, not split
by room). These runs were used to choose the setup. The script of `fewlabel_v1` was replaced by
`fewlabel_v2.py` and removed; it is in the git history (last in commit `dfb9d31`).

### 5,000-image pool (Apple M4 Pro)

| Folder | Setting | Recipe | AbsRel ↓ | RMSE ↓ | δ<1.25 ↑ |
|---|---|---|---|---|---|
| `feasibility` | 2,000 images, all labeled, 1.5k steps | gt | 0.202 | 0.675 | 0.675 |
| | | full | 0.204 | 0.677 | 0.673 |
| `fewlabel_v1` | 250 labeled, 2k steps | E1 gt | 0.212 | 0.770 | 0.622 |
| | | E2 gt_t | 0.252 | 0.860 | 0.572 |
| | | E3 semi | 0.222 | 0.787 | 0.624 |
| | | E4 semi_edge | 0.241 | 0.842 | 0.592 |
| `fewlabel_v2` | 50 labeled | E1 gt | 0.266 | 0.898 | 0.535 |
| | | E3 semi | 0.252 | 0.855 | 0.580 |
| | 250 labeled | E1 gt | 0.219 | 0.781 | 0.609 |
| | | E3 semi | 0.204 | 0.739 | 0.666 |
| `fewlabel_v2_seeds` | 250 labeled, 3 seeds (mean) | E1 gt | 0.221 | 0.781 | 0.608 |
| | | E3 semi | 0.211 | 0.757 | 0.648 |
| | | E4 semi_edge | 0.209 | 0.758 | 0.653 |
| `fewlabel_v2_tiny` | 250 labeled, tiny student | E1 gt | 0.243 | 0.852 | 0.566 |
| | | E3 semi | 0.241 | 0.839 | 0.586 |
| `fewlabel_v2_base` | 250 labeled, base student | E1 gt | 0.208 | 0.764 | 0.620 |
| | | E3 semi | 0.202 | 0.740 | 0.670 |

### Full pool of 46,248 images (Colab L4)

| Folder | Setting | Recipe | AbsRel ↓ | RMSE ↓ | δ<1.25 ↑ |
|---|---|---|---|---|---|
| `timing_test` | 5%, 500 steps (speed check only) | E1 gt | 0.212 | 0.759 | 0.630 |
| `long_e1_e3` | 0.5% (231), 30k steps | E1 gt | 0.213 | 0.781 | 0.630 |
| | | E3 semi | 0.188 | 0.751 | 0.680 |
| | 1% (462), 30k steps | E1 gt | 0.191 | 0.690 | 0.692 |
| | | E3 semi | 0.170 | 0.698 | 0.726 |
| | 5% (2,312), 30k steps | E1 gt | 0.164 | 0.631 | 0.751 |
| | | E3 semi | 0.163 | 0.644 | 0.760 |

`long_e1_e3` (one seed) is why 1% became a main comparison point: the teacher lowered AbsRel by
~11% at 0.5% and 1%, but not at 5%. With few labels E1 memorized its images (training SILog
~0.04 while validation stopped improving); E3 did not.

---

## Run history notes

- **`main_1_5` reruns:** E1 1% (seeds 0–2) and E4 1% seed 0 finished before weights were saved
  (PR #10), so they were run again to keep their weights for the test set. The tables and
  `report.json` use the reruns. GPU training is not bit-exact, so they differ slightly from the
  first runs (E1 1% best 0.200 → 0.199, E4 seed 0 final 0.199 → 0.191). `run.log` has both.
- **`long_e1_e3`:** the session disconnected once during E3 at 5% and resumed from the
  step-17,000 checkpoint.
- **Commit hashes:** runs up to `fewlabel_v2_base` were made before the project used git, so
  their reports have none. `timing_test` records `0e01ce5`, which became `393908b` when the
  history was rewritten (same code).
