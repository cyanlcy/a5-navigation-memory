#!/usr/bin/env bash
set -eu
cd /workspace/a5-nav-memory
mount --make-rprivate /
tmp=$(mktemp -d)
trap 'umount -R "$tmp" 2>/dev/null || true; rmdir "$tmp" 2>/dev/null || true' EXIT
mount -t tmpfs tmpfs "$tmp"
mkdir "$tmp/input" "$tmp/output"
mount --bind "$2" "$tmp/input"
mount -o remount,bind,ro "$tmp/input"
mount --bind "$3" "$tmp/output"
for folder in experiment2 retrieval pilot protocol; do mount -t tmpfs tmpfs "$folder"; done
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
if [[ "$1" == score ]]; then py=simenv/bin/python; else py=/workspace/dda5001/p2/env/eval/bin/python; fi
"$py" scripts/route_rsi_worker.py "$1" "$tmp/input" "$tmp/output" "$4"
