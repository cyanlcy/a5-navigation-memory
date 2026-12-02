#!/usr/bin/env bash
# Turnkey 2x RTX 5090 (64 GB VRAM) launcher for Experiment 5.
# Usage from repository root:
#   bash experiment5/launch_2x5090.sh search      # Modules 5.1 + 5.2 + 5.3 (dev only)
#   bash experiment5/launch_2x5090.sh mentor      # Module 5.4 (10-seed 30B->4B vs 4B->4B on pilot)
#   bash experiment5/launch_2x5090.sh thor        # Optional AI2-THOR 16-room no-shortcut v2 collection + VLM sharding
#   bash experiment5/launch_2x5090.sh mentor_v2   # Module 5.4 on newly collected 16-room noshortcut_v2
#   A5_SEALED_WORKER=1 bash experiment5/launch_2x5090.sh seal_score  # One-shot sealed hidden evaluation
set -euo pipefail

STAGE="${1:-help}"

# Override any of these paths with local directories if models are pre-downloaded on the 5090 server:
MODEL_4B="${MODEL_4B:-Qwen/Qwen3-4B-Instruct-2507}"
MODEL_14B="${MODEL_14B:-Qwen/Qwen2.5-Coder-14B-Instruct}"
MODEL_30B="${MODEL_30B:-Qwen/Qwen3-30B-A3B-Instruct-2507}"
VLM_MODEL="${VLM_MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
CLIP_MODEL="${CLIP_MODEL:-openai/clip-vit-base-patch32}"
EXTRA_FLAGS="${EXTRA_FLAGS:-}"   # Set EXTRA_FLAGS="--local-only" if server has no internet

run_dual_card_single_model() {
    local model_path="$1"
    local model_tag="$2"
    local start_prog="$3"
    shift 3
    local arms=("$@")
    echo "=== [Dual-5090 Parallel] tag=${model_tag} start=${start_prog} arms=${arms[*]} ==="
    CUDA_VISIBLE_DEVICES=0 python3 experiment5/src/run_matrix.py \
        --model "${model_path}" --model-tag "${model_tag}" --start "${start_prog}" \
        --arms "${arms[@]}" --seeds 11 29 47 --device single ${EXTRA_FLAGS} &
    PID0=$!
    CUDA_VISIBLE_DEVICES=1 python3 experiment5/src/run_matrix.py \
        --model "${model_path}" --model-tag "${model_tag}" --start "${start_prog}" \
        --arms "${arms[@]}" --seeds 71 101 --device single ${EXTRA_FLAGS} &
    PID1=$!
    wait "${PID0}" "${PID1}"
}

run_sharded_30b() {
    local start_prog="$1"
    shift 1
    local arms=("$@")
    echo "=== [2x5090 Tensor/Pipeline Auto] tag=qwen3_30b start=${start_prog} arms=${arms[*]} ==="
    CUDA_VISIBLE_DEVICES=0,1 python3 experiment5/src/run_matrix.py \
        --model "${MODEL_30B}" --model-tag "qwen3_30b" --start "${start_prog}" \
        --arms "${arms[@]}" --seeds 11 29 47 71 101 --device auto ${EXTRA_FLAGS}
}

case "${STAGE}" in
  search)
    python3 experiment5/src/ceiling_audit.py
    # Exp 5.2 + 5.3 on 4B (new protocol arms C_agg, D on v0; plus A, B, D on floor_geometry)
    run_dual_card_single_model "${MODEL_4B}" "qwen3_4b" "v0" C_agg D
    run_dual_card_single_model "${MODEL_4B}" "qwen3_4b" "floor_geometry" A B D

    # Exp 5.1 + 5.2 + 5.3 on 14B (fits on single 32GB 5090 in BF16 -> 2x parallel across cards!)
    run_dual_card_single_model "${MODEL_14B}" "qwen25_coder_14b" "v0" A B C C_agg D
    run_dual_card_single_model "${MODEL_14B}" "qwen25_coder_14b" "floor_geometry" A B D

    # Exp 5.1 + 5.2 + 5.3 on 30B/32B (sharded across both 5090s = 64GB BF16)
    run_sharded_30b "v0" A B C C_agg D
    run_sharded_30b "floor_geometry" A B D
    echo "=== All dev searches complete. Freezing candidate_lock.json ==="
    python3 experiment5/src/lock_and_score_sealed.py lock
    ;;

  mentor)
    # 10-seed 4B self-mentor baseline vs 30B mentor -> 4B student on experiment4 pilot dataset
    CUDA_VISIBLE_DEVICES=0 python3 experiment5/src/mentor_scale.py \
        --stage both --model "${MODEL_4B}" --exp-tag "mentor4b_student4b_pilot10" \
        --device single ${EXTRA_FLAGS}
    CUDA_VISIBLE_DEVICES=0,1 python3 experiment5/src/mentor_scale.py \
        --stage mentor --model "${MODEL_30B}" --exp-tag "mentor30b_student4b_pilot10" \
        --device auto ${EXTRA_FLAGS}
    CUDA_VISIBLE_DEVICES=0 python3 experiment5/src/mentor_scale.py \
        --stage student --model "${MODEL_4B}" --exp-tag "mentor30b_student4b_pilot10" \
        --device single ${EXTRA_FLAGS}
    python3 experiment5/src/mentor_scale.py --stage score --exp-tag "mentor4b_student4b_pilot10"
    python3 experiment5/src/mentor_scale.py --stage score --exp-tag "mentor30b_student4b_pilot10"
    ;;

  thor)
    # Run `collect` inside simenv (ai2thor==5.0.0), then extract VLM/CLIP features in parallel on 2x 5090
    python3 experiment5/src/collect_noshortcut.py collect
    CUDA_VISIBLE_DEVICES=0 python3 experiment5/src/collect_noshortcut.py features \
        --vlm-model "${VLM_MODEL}" --clip-model "${CLIP_MODEL}" --shard 0 --shards 2 ${EXTRA_FLAGS} &
    P0=$!
    CUDA_VISIBLE_DEVICES=1 python3 experiment5/src/collect_noshortcut.py features \
        --vlm-model "${VLM_MODEL}" --clip-model "${CLIP_MODEL}" --shard 1 --shards 2 ${EXTRA_FLAGS} &
    P1=$!
    wait "${P0}" "${P1}"
    ;;

  mentor_v2)
    DS="experiment5/dataset/noshortcut_v2"
    CUDA_VISIBLE_DEVICES=0 python3 experiment5/src/mentor_scale.py \
        --stage both --model "${MODEL_4B}" --exp-tag "mentor4b_student4b_v2_10s" \
        --dataset-dir "${DS}" --device single ${EXTRA_FLAGS}
    CUDA_VISIBLE_DEVICES=0,1 python3 experiment5/src/mentor_scale.py \
        --stage mentor --model "${MODEL_30B}" --exp-tag "mentor30b_student4b_v2_10s" \
        --dataset-dir "${DS}" --device auto ${EXTRA_FLAGS}
    CUDA_VISIBLE_DEVICES=0 python3 experiment5/src/mentor_scale.py \
        --stage student --model "${MODEL_4B}" --exp-tag "mentor30b_student4b_v2_10s" \
        --dataset-dir "${DS}" --device single ${EXTRA_FLAGS}
    python3 experiment5/src/mentor_scale.py --stage score --exp-tag "mentor4b_student4b_v2_10s" --dataset-dir "${DS}"
    python3 experiment5/src/mentor_scale.py --stage score --exp-tag "mentor30b_student4b_v2_10s" --dataset-dir "${DS}"
    ;;

  seal_score)
    python3 experiment5/src/lock_and_score_sealed.py score-hidden
    python3 experiment5/src/analyze_exp5.py
    ;;

  *)
    echo "Usage: bash experiment5/launch_2x5090.sh {search|mentor|thor|mentor_v2|seal_score}"
    exit 1
    ;;
esac
