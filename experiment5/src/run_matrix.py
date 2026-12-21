"""Unified runner for Experiment 5 (Modules 5.1, 5.2, 5.3) on 2x RTX 5090.

Covers:
- Exp 5.1 (Model Scale): 4B / 14B / 30B-A3B or 32B across Arms A, B, C
- Exp 5.2 (Protocol Design):
    * Arm C_agg: Structured aggregate diagnostic matrix (public-regime breakdown + error counts)
    * Arm D: Stratified room-holdout validation gate (8 search rooms / 80q + 4 gate rooms / 40q)
- Exp 5.3 (Starting Paradigm): --start v0 (paradigm discovery) vs --start floor_geometry (in-paradigm refinement)

Strict Track A5 compliance:
- Never loads hidden split during search.
- Identical 12-round proposal budget and <=120 dev evaluations per round across all arms.
- Every candidate decision executes in an isolated `python3 -I -S execute.py` worker (with `--seal` when A5_SEALED_WORKER=1).
- Atomic checkpointing; safe to interrupt and resume.
"""
import argparse
import collections
import difflib
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP5 = HERE.parent
REPO = EXP5.parent
EXP3 = REPO / "experiment3"
EXP3_SRC = EXP3 / "src"

# Stratified 12-room dev split for Arm D:
# Search (8 rooms, 80 questions): 3 kitchens + 3 living rooms + 2 bedrooms
# Gate   (4 rooms, 40 questions): 1 kitchen  + 2 living rooms + 1 bedroom (never shown in prompt)
DEV_SEARCH_ROOMS = (
    "FloorPlan1",
    "FloorPlan5",
    "FloorPlan12",
    "FloorPlan201",
    "FloorPlan203",
    "FloorPlan229",
    "FloorPlan309",
    "FloorPlan314",
)
DEV_GATE_ROOMS = (
    "FloorPlan19",
    "FloorPlan206",
    "FloorPlan227",
    "FloorPlan315",
)

ARMS = ("A", "B", "C", "C_agg", "D")
STARTERS = {
    "v0": EXP3_SRC / "v0.py",
    "floor_geometry": EXP5 / "starters" / "floor_geometry.py",
}

# Byte-for-byte identical to experiment3/src/search.py RULES so model-scale (Exp 5.1)
# and protocol (Exp 5.2) comparisons have zero prompt-engineering confounds.
RULES = """Photograph direction at capture and target direction after walking can differ. Consider how recorded position changes the bearing. Write a complete executable Python robot controller to return to an object seen earlier.
Inputs for decide(observation, tools): observation['target'] is a category, ['views'] is two old camera poses in time order. Each has heading (degrees relative to final facing, +90 right, -90 left), pitch, right_of_end_m and forward_of_end_m (old camera relative to final position, metres), step. observation['movement'] is recorded actions. Target is hidden at endpoint; one left/right turn reveals it. Each problem is independent. Coordinate convention: if the old camera was x metres to the right of the endpoint, an object d metres ahead along a +90 old heading has final lateral coordinate x+d, or x-d for a -90 heading. Positive means turn right. The actual d is unknown. The starting method ignores x; consider a plausible estimate or visual evidence. You choose how and when to use it.
There are just TWO calls across all tools combined, including repeats. Choose only one or two readings to use. A returned None action gets zero. tools.match() gives two CLIP similarities (larger better). tools.identify() gives two old-frame visual identification logits; tools.direct() gives two RGB+motion turn logits ordered left,right. tools.locate() gives two estimated camera-to-target forward ranges in metres from RGB; 0 means not detected. tools.point() returns two entries (one per old image); each is [horizontal_fraction,vertical_fraction] at the estimated bottom of the object, or None when absent. Image top-left is (0,0). Only use tools explicitly listed below. The raw RGB values are available in observation['rgb'] as three 24x24 RGB arrays when the observation includes them. If supplied, observation['calibration'] gives the robot camera height over the floor in metres and vertical field of view in degrees. A positive pitch looks down. In the calibrated four-question layout, queried objects rest on the floor. All evidence comes from frozen readings on public RGB.
Return (frame_index:int 0 or 1, action:'left' or 'right', trace:small dict). Write plain Python functions only, no imports, type annotations, docstrings, printing, exception handling, variable attributes or dictionary methods. Standard sin,cos,tan,atan,atan2,radians,sqrt,abs,all,any,bool,dict,enumerate,float,int,len,list,max,min,range,round,sorted,sum,tuple,zip,str and arithmetic are available. Use square brackets to access fields. Optimize development accuracy, both members of a pair correct, then fewer calls. Respond with a short failure hypothesis and potential regression then ONE fenced python code block containing the entire program. Do not copy labels from examples into rules."""


def digest(source):
    return hashlib.sha256(source.encode()).hexdigest()


def save_atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    tmp.replace(path)


def evaluate_subset(source, data):
    results = []
    sealed = os.environ.get("A5_SEALED_WORKER") == "1"
    cmd = [sys.executable, "-I", "-S", str(EXP3_SRC / "execute.py"), *(["--seal"] if sealed else [])]
    for item in data:
        start = time.monotonic()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                run = subprocess.run(
                    cmd,
                    cwd=tmp,
                    input=json.dumps({"source": source, "row": item["public"]}),
                    capture_output=True,
                    text=True,
                    timeout=3,
                    env={"PATH": "/usr/bin:/bin"},
                )
                if run.returncode and sealed and not run.stdout:
                    if run.returncode > 0:
                        raise RuntimeError("candidate isolation/infrastructure failure: " + run.stderr[-350:])
                result = json.loads(run.stdout)
            except (ValueError, subprocess.TimeoutExpired):
                result = dict(
                    frame=None,
                    action=None,
                    calls=[],
                    error="worker error/timeout",
                    seconds=time.monotonic() - start,
                )
        results.append(dict(key=item["key"], **result, ok=result["action"] == item["truth"]["correct"]))
    return results


def rank_subset(data, results):
    pairs = collections.defaultdict(list)
    for item, res in zip(data, results):
        pairs[item["truth"]["pair"]].append(res["ok"])
    return (
        sum(r["ok"] for r in results),
        sum(len(vals) == 2 and all(vals) for vals in pairs.values()),
        -sum(len(r["calls"]) for r in results),
    )


def single_case_diagnostics(data, parent_rows, child_rows):
    """Original Arm C diagnostic: count + first example for fixed, new_error, still_wrong."""
    output = {}
    for name, before, after in [("fixed", False, True), ("new_error", True, False), ("still_wrong", False, False)]:
        ids = [i for i, r in enumerate(child_rows) if r["ok"] == after and parent_rows[i]["ok"] == before]
        item = None
        if ids:
            i = ids[0]
            row = data[i]
            res = child_rows[i]
            item = dict(
                target=row["public"]["observation"]["target"],
                views=row["public"]["observation"]["views"],
                visual_readings={k: row["public"]["visual"][k] for k in res["calls"] if k in row["public"]["visual"]},
                answer=res["action"],
                correct=row["truth"]["correct"],
                trace=res.get("trace"),
                error=res.get("error"),
            )
        output[name] = dict(count=len(ids), example=item)
    return output


def aggregate_diagnostics(data, parent_rows, child_rows):
    """Arm C_agg / Arm D structured diagnostic matrix using ONLY public regime features + dev correctness."""
    n = len(data)
    valid = sum(r["action"] is not None for r in child_rows)
    budget_err = sum("visual budget exceeded" in (r.get("error") or "") for r in child_rows)
    other_err = n - valid - budget_err
    fixed = sum(not p["ok"] and c["ok"] for p, c in zip(parent_rows, child_rows))
    broken = sum(p["ok"] and not c["ok"] for p, c in zip(parent_rows, child_rows))

    buckets = collections.defaultdict(lambda: [0, 0, 0])  # [parent_ok, child_ok, total]
    for item, pr, cr in zip(data, parent_rows, child_rows):
        vis = item["public"]["visual"]
        views = item["public"]["observation"]["views"]
        pts = vis["point"]
        has_pt = pts[0] is not None or pts[1] is not None
        b_pt = "point_present" if has_pt else "point_both_null"
        buckets[b_pt][0] += int(pr["ok"])
        buckets[b_pt][1] += int(cr["ok"])
        buckets[b_pt][2] += 1

        # Observable geometry regime on the localized frame (or frame 0 if absent):
        # whether camera lateral offset and heading have opposite signs (translation competes with heading)
        ref_idx = 0 if pts[0] is not None else (1 if pts[1] is not None else 0)
        vw = views[ref_idx]
        competing = (vw["right_of_end_m"] * vw["heading"]) < 0
        b_geo = "offset_competes_with_heading" if competing else "offset_reinforces_heading"
        buckets[b_geo][0] += int(pr["ok"])
        buckets[b_geo][1] += int(cr["ok"])
        buckets[b_geo][2] += 1

        b_mag = "large_lateral_offset_ge_1.5m" if abs(vw["right_of_end_m"]) >= 1.5 else "small_lateral_offset_lt_1.5m"
        buckets[b_mag][0] += int(pr["ok"])
        buckets[b_mag][1] += int(cr["ok"])
        buckets[b_mag][2] += 1

    regime_table = {
        k: {"parent_correct": v[0], "candidate_correct": v[1], "total": v[2], "delta": v[1] - v[0]}
        for k, v in buckets.items()
    }
    first_err = next((r.get("error") for r in child_rows if r.get("error")), None)
    return {
        "summary": {
            "parent_correct": sum(p["ok"] for p in parent_rows),
            "candidate_correct": sum(c["ok"] for c in child_rows),
            "total_questions": n,
            "fixed_vs_parent": fixed,
            "broken_vs_parent": broken,
            "valid_decisions": valid,
            "visual_budget_exceeded_errors": budget_err,
            "other_runtime_errors": other_err,
            "sample_runtime_error": first_err,
        },
        "by_observable_regime": regime_table,
    }


def extract_code(raw):
    # Strip optional <think>...</think> blocks if model emitted reasoning tags
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.S | re.I).strip()
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", cleaned, re.S | re.I)
    if len(blocks) == 1:
        return blocks[0].strip() + "\n"
    if len(blocks) > 1:
        # Take the last block defining `def decide`
        for b in reversed(blocks):
            if "def decide" in b:
                return b.strip() + "\n"
    if "```" not in cleaned and re.search(r"^def ", cleaned, re.M):
        return cleaned[re.search(r"^def ", cleaned, re.M).start() :].strip() + "\n"
    return ""


def build_prompt(arm, examples, visible_data, initial_visible_rank, parent_source, history, diag):
    tools_str = ", ".join(sorted(visible_data[0]["public"]["visual"]))
    prompt = (
        RULES
        + "\nAvailable tools: "
        + tools_str
        + "\nCommon example: "
        + json.dumps(examples)
        + f"\nStarting correct count: {initial_visible_rank[0]}/{len(visible_data)}"
        + "\nParent source:\n"
        + parent_source
    )
    if arm != "A" and history:
        prompt += "\nPrevious scores and retention: " + json.dumps(history)
    if arm == "C" and diag:
        prompt += "\nLast candidate compared with its actual parent: " + json.dumps(diag)
    elif arm in ("C_agg", "D") and diag:
        prompt += "\nStructured diagnostic comparison of last candidate vs parent: " + json.dumps(diag)
    return prompt


def parse_max_memory(spec):
    if not spec:
        return None
    out = {}
    for item in spec.split(","):
        k, v = item.split("=", 1)
        k = k.strip()
        out[int(k) if k.isdigit() else k] = v.strip()
    return out


def load_generator(args):
    if args.mock_llm:
        return None, None
    if args.backend == "vllm":
        from transformers import AutoTokenizer
        from vllm import LLM

        tok = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_only)
        llm_kw = dict(
            model=args.model,
            tensor_parallel_size=args.tp,
            gpu_memory_utilization=args.gpu_mem_util,
            max_model_len=args.max_model_len,
            max_num_seqs=4,
            enforce_eager=args.enforce_eager,
            trust_remote_code=True,
        )
        if args.disable_mm:
            llm_kw["limit_mm_per_prompt"] = {"image": 0}
        llm = LLM(**llm_kw)
        return llm, tok
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_only)
    dmap = {"": "cuda:0"} if args.device == "single" else "auto"
    kwargs = dict(
        dtype="auto" if args.auto_dtype else torch.bfloat16,
        device_map=dmap,
        attn_implementation="sdpa",
        local_files_only=args.local_only,
    )
    mm = parse_max_memory(args.max_memory)
    if mm:
        kwargs["max_memory"] = mm
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs).eval()
    return model, tok


def call_model(args, model, tok, prompt, seed, parent_source, round_idx):
    if args.mock_llm:
        # Deterministic CPU dry-run generator for local pipeline verification
        scale = 1.0 + 0.2 * (round_idx % 5)
        code = (
            "def decide(observation, tools):\n"
            "    pts = tools.point()\n"
            "    idx = 0 if pts[0] is not None else 1\n"
            "    vw = observation['views'][idx]\n"
            "    if pts[idx] is None:\n"
            "        sc = tools.identify()\n"
            "        idx = int(sc[1] > sc[0])\n"
            "        vw = observation['views'][idx]\n"
            "        d = 2.0\n"
            "    else:\n"
            "        cal = observation['calibration']\n"
            "        ray = atan((2 * pts[idx][1] - 1) * tan(radians(cal['vertical_fov_deg'] / 2)))\n"
            "        ang = radians(vw['pitch']) + ray\n"
            f"        d = {scale:.1f} * (cal['height_m'] / tan(ang) if ang > 0.02 else 12.0)\n"
            "    x = vw['right_of_end_m'] + d * (1 if vw['heading'] > 0 else -1)\n"
            "    return idx, 'right' if x > 0 else 'left', {'d': round(d, 2)}\n"
        )
        raw = f'{{"failure_hypothesis": "mock round {round_idx}"}}\n```python\n{code}```'
        return raw, len(prompt.split()), len(raw.split()), 0.01, {"mock": "cpu"}

    try:
        chat = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        chat = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    if args.backend == "vllm":
        from vllm import SamplingParams

        sp = SamplingParams(temperature=0.7, top_p=0.90, max_tokens=args.max_new_tokens, seed=seed)
        start = time.monotonic()
        outs = model.generate([chat], sp, use_tqdm=False)
        seconds = time.monotonic() - start
        o = outs[0]
        raw = o.outputs[0].text
        n_in = len(o.prompt_token_ids)
        n_out = len(o.outputs[0].token_ids)
        return raw, n_in, n_out, seconds, {"backend": "vllm", "tp": str(args.tp)}

    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    first_dev = next(model.parameters()).device
    inputs = tok(chat, return_tensors="pt").to(first_dev)
    n_in = int(inputs.input_ids.shape[1])
    assert n_in <= 6000, f"Prompt too long: {n_in} tokens"
    start = time.monotonic()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.90,
            pad_token_id=tok.eos_token_id,
        )
    new_tokens = output[0, n_in:]
    raw = tok.decode(new_tokens, skip_special_tokens=True)
    seconds = time.monotonic() - start
    dev_map = {k: str(v) for k, v in getattr(model, "hf_device_map", {"": first_dev}).items()}
    return raw, n_in, int(len(new_tokens)), seconds, dev_map


def run_one(args, model, tok, all_dev, examples, seed_base, arm):
    run_dir = args.out_root / args.model_tag / f"start_{args.start}" / f"{arm}{seed_base}"
    run_dir.mkdir(parents=True, exist_ok=True)

    initial_src = STARTERS[args.start].read_text()
    if arm == "D":
        vis_data = [x for x in all_dev if x["truth"]["room"] in DEV_SEARCH_ROOMS]
        gate_data = [x for x in all_dev if x["truth"]["room"] in DEV_GATE_ROOMS]
        assert len(vis_data) == 80 and len(gate_data) == 40
    else:
        vis_data = all_dev
        gate_data = []

    init_all_rows = evaluate_subset(initial_src, all_dev)
    by_key_init = {r["key"]: r for r in init_all_rows}
    init_vis_rows = [by_key_init[x["key"]] for x in vis_data]
    init_vis_rank = rank_subset(vis_data, init_vis_rows)
    init_full_rank = rank_subset(all_dev, init_all_rows)
    init_gate_rank = rank_subset(gate_data, [by_key_init[x["key"]] for x in gate_data]) if gate_data else None

    save_atomic(
        run_dir / "r00.json",
        dict(
            round=0,
            arm=arm,
            start=args.start,
            model_tag=args.model_tag,
            source=initial_src,
            hash=digest(initial_src),
            rank=list(init_full_rank),
            visible_rank=list(init_vis_rank),
            gate_rank=list(init_gate_rank) if init_gate_rank else None,
            rows=init_all_rows,
        ),
    )

    best_src = initial_src
    best_all_rows = init_all_rows
    best_vis_rows = init_vis_rows
    best_vis_rank = init_vis_rank
    best_full_rank = init_full_rank
    best_gate_rank = init_gate_rank
    best_round = 0
    history = []
    diag = None

    for r in range(1, args.rounds + 1):
        p = run_dir / f"r{r:02d}.json"
        if arm == "A":
            parent_src, parent_vis_rows, parent_round = initial_src, init_vis_rows, 0
        else:
            parent_src, parent_vis_rows, parent_round = best_src, best_vis_rows, best_round

        prompt = build_prompt(arm, examples, vis_data, init_vis_rank, parent_src, history, diag)
        step_seed = seed_base * 100 + r

        if p.exists():
            rec = json.loads(p.read_text())
            assert rec["parent_hash"] == digest(parent_src) and rec["seed"] == step_seed
        else:
            raw, n_in, n_out, secs, dev_map = call_model(args, model, tok, prompt, step_seed, parent_src, r)
            code = extract_code(raw)
            all_rows = evaluate_subset(code, all_dev)
            by_key = {x["key"]: x for x in all_rows}
            vis_rows = [by_key[x["key"]] for x in vis_data]
            vis_rank = rank_subset(vis_data, vis_rows)
            full_rank = rank_subset(all_dev, all_rows)
            gate_rank = rank_subset(gate_data, [by_key[x["key"]] for x in gate_data]) if gate_data else None

            has_any_valid = any(x["action"] is not None for x in all_rows)
            if arm == "D":
                # Must strictly improve on visible search rooms AND not regress on unseen dev gate rooms
                accepted = (
                    has_any_valid
                    and tuple(vis_rank) > tuple(best_vis_rank)
                    and gate_rank[0] >= best_gate_rank[0]
                )
            else:
                accepted = has_any_valid and tuple(full_rank) > tuple(best_full_rank)

            step_diag = (
                aggregate_diagnostics(vis_data, parent_vis_rows, vis_rows)
                if arm in ("C_agg", "D")
                else single_case_diagnostics(vis_data, parent_vis_rows, vis_rows)
            )

            rec = dict(
                round=r,
                arm=arm,
                start=args.start,
                model_tag=args.model_tag,
                model=str(args.model),
                seed=step_seed,
                gpu=os.environ.get("CUDA_VISIBLE_DEVICES", "all"),
                prompt=prompt,
                raw=raw,
                source=code,
                hash=digest(code),
                parent_hash=digest(parent_src),
                parent_round=parent_round,
                diff="".join(difflib.unified_diff(parent_src.splitlines(True), code.splitlines(True))),
                rank=list(full_rank),
                visible_rank=list(vis_rank),
                gate_rank=list(gate_rank) if gate_rank else None,
                input_tokens=n_in,
                output_tokens=n_out,
                generation_seconds=secs,
                device_map=dev_map,
                rows=all_rows,
                diagnostic=step_diag,
                accepted=bool(accepted),
            )
            save_atomic(p, rec)

        if rec["accepted"]:
            best_src = rec["source"]
            best_all_rows = rec["rows"]
            by_key_b = {x["key"]: x for x in best_all_rows}
            best_vis_rows = [by_key_b[x["key"]] for x in vis_data]
            best_vis_rank = tuple(rec["visible_rank"])
            best_full_rank = tuple(rec["rank"])
            best_gate_rank = tuple(rec["gate_rank"]) if rec["gate_rank"] else None
            best_round = r

        history.append(dict(round=r, correct=rec["visible_rank"][0], retained=rec["accepted"]))
        diag = rec["diagnostic"]
        print(
            f"[{args.model_tag} start={args.start}] {arm}{seed_base} r{r:02d}: "
            f"dev_full={rec['rank'][0]}/120 vis={rec['visible_rank'][0]}/{len(vis_data)} "
            f"gate={rec['gate_rank'][0] if rec['gate_rank'] else '-'} "
            f"accepted={rec['accepted']} best_r={best_round}",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser(description="Run Experiment 5 multi-scale & protocol matrix on dev split.")
    ap.add_argument("--model", required=True, help="HF repo id or local path to coding model weights.")
    ap.add_argument("--model-tag", required=True, help="Short clean identifier, e.g. qwen3_4b, qwen25_coder_14b, qwen3_30b_a3b.")
    ap.add_argument("--arms", nargs="+", default=["A", "B", "C", "C_agg", "D"], choices=ARMS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[11, 29, 47, 71, 101])
    ap.add_argument("--start", default="v0", choices=sorted(STARTERS))
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--max-new-tokens", type=int, default=1000)
    ap.add_argument("--device", choices=("single", "auto"), default="single", help="'single' pins to cuda:0; 'auto' shards across 2x 5090.")
    ap.add_argument("--backend", choices=("hf", "vllm"), default="hf", help="Inference backend ('vllm' recommended for FP8 MoE).")
    ap.add_argument("--tp", type=int, default=2, help="Tensor parallel size for vllm backend.")
    ap.add_argument("--gpu-mem-util", type=float, default=0.65, help="GPU memory utilization fraction for vllm backend.")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--disable-mm", action="store_true")
    ap.add_argument("--max-memory", default="", help="Optional HF max_memory map, e.g. '0=19GiB,1=29GiB,cpu=64GiB'.")
    ap.add_argument("--auto-dtype", action="store_true", help="Use dtype='auto' (required for FP8/quantized checkpoints).")
    ap.add_argument("--local-only", action="store_true", help="Pass local_files_only=True to HuggingFace.")
    ap.add_argument("--out-root", type=Path, default=EXP5 / "runs")
    ap.add_argument("--mock-llm", action="store_true", help="CPU mock mode for local pipeline smoke tests.")
    args = ap.parse_args()

    all_dev = sorted(json.loads((EXP3 / "dataset" / "dev" / "evaluation.json").read_text()), key=lambda x: x["key"])
    examples = json.loads((EXP3 / "formal" / "examples.json").read_text())
    model, tok = load_generator(args)
    for arm in args.arms:
        for seed in args.seeds:
            run_one(args, model, tok, all_dev, examples, seed, arm)


if __name__ == "__main__":
    main()
