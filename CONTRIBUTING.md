# Workflow

How work is done in this repository, so that no result gets lost and every number can be traced.

## One experiment = one issue

1. Open an issue with the **Experiment** template: hypothesis, setup, command.
2. If the experiment needs code changes, make a branch named after the issue:
   `exp/12-metric-pseudo-labels`. Other prefixes: `fix/`, `docs/`, `chore/`.
3. Commit the code **before** running. Each `report.json` records the commit
   (`"run": {"git_commit": ..., "git_dirty": ...}`); `git_dirty: true` means the run used
   uncommitted code and is not reproducible.
4. Write results into `results/<run_name>/` (use `--out`), and save the console output:
   `python scripts/fewlabel_v2.py ... 2>&1 | tee results/<run_name>/run.log`
   Long runs go through `notebooks/colab_run.ipynb`; copy its `results/<RUN_NAME>/` folder
   from Drive into the repo.
5. Open a pull request that says `Closes #12`, with the result table filled in.
   CI must pass (lint + smoke test).
6. Merge into `main`. Closed issues and merged PRs together form the experiment log for the report.

Small changes (typos, proposal edits, adding a log) can go straight to `main`.

## Milestones

Tag the state of the repository at each deliverable, and make a GitHub Release for it:

| Tag | Deliverable |
|---|---|
| `proposal` | Proposal (Oct 30, 2026) |
| `final` | Final report and code (Dec 27, 2026) |

## Rules

- Never commit data, caches or checkpoints (`.gitignore` covers `data/`, `cache/`, `*.npz`, `*.pt`).
- Tune only on the validation rooms. The 654 test images are used once, for the final tables.
- Every number in the report must come from a committed `report.json`.

## Checks

```bash
make lint    # ruff
make test    # unit tests, ~4 min
make smoke   # every script on tiny synthetic data, CPU, ~2 min
```

## Releasing models on Hugging Face

`scripts/export_hf.py` takes the best-on-validation weights from `.done.pt` checkpoints and writes a
folder for Hugging Face. The folder holds one `.safetensors` file per model, `config.json`, the
model card [`hf/README.md`](hf/README.md) and [`hf/modeling.py`](hf/modeling.py), a loader that
needs only torch and torchvision. The shared models are the small student at 1%, 5% and 25%
labels and the b3 and v2s students, all trained with the Apache-2.0 Small teacher or without a
teacher:

```bash
python scripts/export_hf.py --out hf_export \
  --model small-1pct=checkpoints/fix_1_short/semi_edge_lab462_seed0.done.pt \
  --model small-5pct=checkpoints/gtmask_decay/semi_edge_lab2312_seed0.done.pt \
  --model small-25pct=checkpoints/gtmask_decay/semi_edge_lab11562_seed0.done.pt \
  --model b3-5pct=checkpoints/b3_best_5/semi_edge_lab2312_seed0.done.pt \
  --model v2s-5pct=checkpoints/v2s_best_5/semi_edge_lab2312_seed0.done.pt \
  --model v2s-100pct=checkpoints/v2s_e1_100/gt_lab46248_seed0.done.pt
hf upload <user>/<repo> hf_export .
```

The export adds to an existing `config.json` in the output folder, so models can also be added later:
put the repository's current `config.json` into the folder first and export only the new ones.

Replace `<user>/<repo>` in the model card's code example before uploading.

Released weights follow the teacher they were trained with. Students of the Depth Anything V2 Small
teacher (Apache-2.0), or of no teacher, are MIT and go to one Hugging Face repository with the card in
`hf/`. Students of the Base or Large teacher (CC BY-NC 4.0) inherit that license: they go to a separate
repository with the card and license text in `hf_nc/`, for non-commercial use only. None is released at
present: the Base teacher gave the same results as the Small one (`docs/official_runs.md`).
`scripts/export_hf.py` reads the teacher from each checkpoint and refuses to put the two in one folder.
