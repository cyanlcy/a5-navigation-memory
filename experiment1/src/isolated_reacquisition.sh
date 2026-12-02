#!/usr/bin/env bash
# Invoked inside a new user, mount and network namespace for each optimizer or candidate.
set -eu
cd /workspace/a5-nav-memory
mount --make-rprivate /
mode=$1
source_dir=$2
shift 2
tmp=$(mktemp -d)
trap 'umount -R "$tmp" 2>/dev/null || true; rmdir "$tmp" 2>/dev/null || true' EXIT
mount -t tmpfs tmpfs "$tmp"
mkdir "$tmp/input" "$tmp/output"
mount --bind "$source_dir" "$tmp/input"
mount -o remount,bind,ro "$tmp/input"
mount --bind "$1" "$tmp/output"
shift
if [[ "$mode" == score ]]; then
  # Private labels never enter the frozen selector or the vision model.
  touch "$tmp/empty"
  mount --bind "$tmp/empty" "$tmp/input/labels.json"
fi
mount -t tmpfs tmpfs retrieval
mount -t tmpfs tmpfs pilot
mount -t tmpfs tmpfs protocol
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
py=/workspace/dda5001/p2/env/eval/bin/python
if [[ "$mode" == score ]]; then
  "$py" scripts/run_reacquisition_candidate.py "$tmp/input" "$1" "$tmp/output/predictions.jsonl"
else
  "$py" scripts/propose_reacquisition.py "$tmp/input/context.txt" "$tmp/output/proposal.json" --seed "$1"
fi
