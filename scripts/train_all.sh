#!/usr/bin/env bash
# Train every model of the paper: two TSMIP pretrainings, five runs of each SWIFT configuration and the ablations
# of Section 3.4. Checkpoints and training histories go to $SWIFT_RUNS_DIR (default runs/).
set -euo pipefail
cd "$(dirname "$0")/.."
R=${SWIFT_RUNS_DIR:-runs}
mkdir -p "$R"

[ -f "$R/pretrain_100sta.pt" ] || python scripts/pretrain.py --out "$R/pretrain_100sta.pt"
[ -f "$R/pretrain_20sta.pt" ] || python scripts/pretrain.py --max-stations 20 --out "$R/pretrain_20sta.pt"

finetune() {  # name seeds args...
  local name=$1 seeds=$2
  shift 2
  for s in $seeds; do
    [ -f "$R/${name}_s$s.pt" ] || python scripts/finetune.py --seed "$s" --out "$R/${name}_s$s.pt" "$@"
  done
}
# SWIFT Indonesia-Only and SWIFT Transfer (learning-rate factors selected on the validation events)
finetune indonesia_only "0 1 2 3 4" --init scratch --lr-scale 3
finetune transfer "0 1 2 3 4" --init "$R/pretrain_100sta.pt"
# Ablations: one factor changed relative to the reference configuration
finetune indonesia_only_uniform "0 1 2 3 4" --init scratch --lr-scale 3 --uniform-window
finetune transfer_uniform "0 1 2 3 4" --init "$R/pretrain_100sta.pt" --uniform-window
finetune transfer20 "0 1 2 3 4" --init "$R/pretrain_20sta.pt"
finetune transfer20_uniform "0 1 2 3 4" --init "$R/pretrain_20sta.pt" --uniform-window
finetune transfer20_no_l2sp "0 1 2 3 4" --init "$R/pretrain_20sta.pt" --no-l2sp
finetune transfer20_no_hinge "0 1 2 3 4" --init "$R/pretrain_20sta.pt" --no-hinge

# Adapted TT-SAM (GPL-3.0, see baselines/ttsam)
[ -f "$R/adapted_ttsam.pt" ] || python baselines/ttsam/train_ttsam.py --out "$R/adapted_ttsam.pt"
