#!/usr/bin/env bash
# The beat_small / beat_v2s runs (docs/official_runs.md) on a machine of your own instead of Colab,
# e.g. a lab GPU. Same settings as the notebook's presets (tests/test_run_beat.py checks that).
#
#   DATA=/path/to/nyu_data.zip WORK=/path/to/work bash scripts/run_beat.sh [STEP ...]
#
# Steps, run in the order given (default: teacher small_ftm_100 v2s_long_100 v2s_ftm_100):
#   teacher          fine-tune Depth Anything V2 Small on all labels (ft-small-lab46248) and cache its depth
#   small_long_100   small_ftm_100   v2s_long_100   v2s_ftm_100      one training run each
#   test             the test set, as fixed in docs/official_runs.md: best checkpoints, without and
#                    with the mirror image (results/test_beat, results/test_beat_flip)
#
# Everything goes under WORK: cache/, checkpoints/<run>/, results/<run>/. Every step resumes or skips
# when started again, so after a crash or a reboot run the same command again. Needs ~80 GB free in
# WORK (all labels at the teacher's input size take ~47 GB while it trains). Run it inside tmux or
# screen so it survives a closed SSH session. DRY_RUN=1 only prints the commands.
#
# A run finished on Colab is skipped if its folder is copied from Drive first:
#   DRIVE/checkpoints/small_long_100 -> WORK/checkpoints/small_long_100 (and results/ likewise)
set -euo pipefail

DATA=${DATA:?set DATA to nyu_data.zip}
WORK=${WORK:-work}
PY=${PY:-python3}
COMMON="--pool -1 --n-val 1000 --eval-every 3000"

run_args() {   # the arguments of a training run, as in the notebook's PRESETS
  case $1 in
    small_long_100) echo "$COMMON --steps 48000 --labeled 100% --recipes gt --ema 0.999 --flip-eval" ;;
    small_ftm_100)  echo "$COMMON --steps 48000 --labeled 100% --recipes semi_edge --ema 0.999 --flip-eval --teacher-file ft-small-lab46248 --teacher-metric" ;;
    v2s_long_100)   echo "$COMMON --steps 48000 --labeled 100% --recipes gt --student v2s --ema 0.999 --flip-eval" ;;
    v2s_ftm_100)    echo "$COMMON --steps 48000 --labeled 100% --recipes semi_edge --student v2s --ema 0.999 --flip-eval --teacher-file ft-small-lab46248 --teacher-metric" ;;
  esac
}
TEST_RUNS="small_long_100 small_ftm_100 v2s_long_100 v2s_ftm_100"

cd "$(dirname "$0")/.."
run() {   # name, then the command; its output goes to the screen and to WORK/logs/<name>.log
  local name=$1; shift
  echo "===== $name: $*"
  [[ -n ${DRY_RUN:-} ]] && return 0
  mkdir -p "$WORK/logs"
  "$@" 2>&1 | tee -a "$WORK/logs/$name.log"
}

[[ $# -eq 0 ]] && set -- teacher small_ftm_100 v2s_long_100 v2s_ftm_100
for step in "$@"; do
  case $step in
    teacher)
      run teacher "$PY" -u scripts/finetune_teacher.py --data "$DATA" --pool -1 --n-val 1000 \
        --labeled 46248 --steps 24000 --eval-every 1000 --cache-dir "$WORK/cache" \
        --ckpt-dir "$WORK/checkpoints/finetune_teacher" --out "$WORK/results/finetune_teacher" ;;
    test)
      dirs=(); for r in $TEST_RUNS; do dirs+=("$WORK/checkpoints/$r"); done
      run test "$PY" -u scripts/evaluate_test.py --data "$DATA" --ckpt-dir "${dirs[@]}" \
        --out "$WORK/results/test_beat" --which best
      run test_flip "$PY" -u scripts/evaluate_test.py --data "$DATA" --ckpt-dir "${dirs[@]}" \
        --out "$WORK/results/test_beat_flip" --which best --flip ;;
    *)
      args=$(run_args "$step")
      [[ -n $args ]] || { echo "unknown step: $step" >&2; exit 2; }
      # shellcheck disable=SC2086  # the run's arguments are meant to split into words
      run "$step" "$PY" -u scripts/fewlabel_v2.py $args --data "$DATA" --cache-dir "$WORK/cache" \
        --ckpt-dir "$WORK/checkpoints/$step" --ckpt-every 1000 --out "$WORK/results/$step" ;;
  esac
done
