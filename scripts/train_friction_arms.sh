#!/usr/bin/env bash
# Fine-tune the original walking policy (walk-a) with and without joint friction.
#   B: friction around the values measured on the robot (walk-b is seed 62)
#   C: broad friction, 0 to 1.6 N m                       (walk-c is seed 60)
#   D: no friction, the control
# Everything else is the same. Needs Isaac Lab (docs/REPRODUCE.md, level 3) and:
#   phoenix fetch --checkpoints walk-a
#
#   PYTHON=/path/to/isaaclab/python ARMS="D" SEEDS="60" scripts/train_friction_arms.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON=${PYTHON:-python}
BASE=${BASE:-checkpoints/released/walk-a_model_2750.pt}
OUT=${OUT:-checkpoints/friction}
ITERS=${ITERS:-3750}  # total: the start is iteration 2750
ENVS=${ENVS:-4096}
export OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
[[ -f $BASE ]] || { echo "missing $BASE: run phoenix fetch --checkpoints walk-a" >&2; exit 1; }
mkdir -p logs "$OUT"
for seed in ${SEEDS:-60 61 62}; do
  for arm in ${ARMS:-B C D}; do
    case $arm in
      B) spec=vnext3hw ;; C) spec=vnext3broad ;; D) spec=vnext3 ;;
      *) echo "unknown arm $arm" >&2; exit 1 ;;
    esac
    run="friction_${arm}_s${seed}"
    if compgen -G "$OUT/$run/*/model_$((ITERS - 1)).pt" > /dev/null; then
      echo "$run is done"; continue
    fi
    echo "$run ($spec) starts $(date -u +%FT%TZ)"
    "$PYTHON" scripts/train_velocity.py --spec "$spec" --run-name "$run" --seed "$seed" \
      --num-envs "$ENVS" --output-dir "$OUT" --max-iterations "$ITERS" \
      --resume "$BASE" --resume-continue-iterations --faithful-resume \
      --resume-curriculum-state policies/walk-a/curriculum_state.json \
      --arm-label "friction-$arm" --headless > "logs/$run.log" 2>&1 \
      || { echo "$run failed, see logs/$run.log" >&2; exit 1; }
    echo "$run done $(date -u +%FT%TZ)"
  done
done
