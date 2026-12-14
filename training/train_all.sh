#!/usr/bin/env bash
# Train every model of the paper: two TSMIP pretrainings, five runs of each SWIFT configuration and the ablations
# of Section 3.4. Checkpoints and training histories go to $SWIFT_MODELS_DIR (default models/).
set -euo pipefail
cd "$(dirname "$0")/.."
M=${SWIFT_MODELS_DIR:-models}
mkdir -p "$M"

[ -f "$M/pretrain_100sta.pt" ] || python training/pretrain.py --out "$M/pretrain_100sta.pt"
[ -f "$M/pretrain_20sta.pt" ] || python training/pretrain.py --max-stations 20 --out "$M/pretrain_20sta.pt"

finetune() {  # name seeds args...
  local name=$1 seeds=$2
  shift 2
  for s in $seeds; do
    [ -f "$M/${name}_s$s.pt" ] || python training/finetune.py --seed "$s" --out "$M/${name}_s$s.pt" "$@"
  done
}
# SWIFT Indonesia-Only and SWIFT Transfer (learning-rate factors selected on the validation events)
finetune indonesia_only "0 1 2 3 4" --init scratch --lr-scale 3
finetune transfer "0 1 2 3 4" --init "$M/pretrain_100sta.pt"
# Ablations: one factor changed relative to the reference configuration
finetune indonesia_only_uniform "0 1 2 3 4" --init scratch --lr-scale 3 --uniform-window
finetune transfer_uniform "0 1 2 3 4" --init "$M/pretrain_100sta.pt" --uniform-window
finetune transfer20 "0 1 2 3 4" --init "$M/pretrain_20sta.pt"
finetune transfer20_uniform "0 1 2 3 4" --init "$M/pretrain_20sta.pt" --uniform-window
finetune transfer20_no_l2sp "0 1 2 3 4" --init "$M/pretrain_20sta.pt" --no-l2sp
finetune transfer20_no_hinge "0 1 2 3 4" --init "$M/pretrain_20sta.pt" --no-hinge

# Adapted TT-SAM (GPL-3.0, see baselines/ttsam)
[ -f "$M/adapted_ttsam.pt" ] || python baselines/ttsam/train_ttsam.py --out "$M/adapted_ttsam.pt"
