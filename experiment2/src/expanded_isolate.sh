#!/usr/bin/env bash
set -eu
cd /workspace/a5-nav-memory
mount --make-rprivate /
tmp=$(mktemp -d)
trap 'umount -R "$tmp" 2>/dev/null || true; rmdir "$tmp" 2>/dev/null || true' EXIT
mount -t tmpfs tmpfs "$tmp"
mkdir "$tmp/input" "$tmp/output"
mount --bind "$1" "$tmp/input"
mount -o remount,bind,ro "$tmp/input"
mount --bind "$2" "$tmp/output"
for folder in experiment2 retrieval pilot protocol; do mount -t tmpfs tmpfs "$folder"; done
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
/workspace/dda5001/p2/env/eval/bin/python scripts/expanded_choices.py "$tmp/input" "$tmp/output"
