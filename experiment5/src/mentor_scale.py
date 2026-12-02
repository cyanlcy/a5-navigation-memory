"""Exp 5.4: 10-Seed & Cross-Scale Mentor -> Student Guide Transfer.

Upgrades experiment4 along two dimensions:
1. Statistical power: scales from 3 seeds to 10 paired seeds (default: 11..263),
   and works on both `experiment4/dataset/pilot` (8 rooms, 24 pairs) and the expanded
   `experiment5/dataset/noshortcut_v2` (16 rooms, 48 pairs).
2. Cross-scale distillation: supports decoupled two-stage execution so a large Mentor
   (e.g. Qwen3-30B-A3B or Qwen2.5-Coder-32B across 2x RTX 5090) distills and calibrates
   a <=35-word natural-language debugging rule (`--stage mentor`), and a frozen 4B Student
   adapts fresh starter programs using only that sentence (`--stage student`), without
   holding both models in VRAM simultaneously.
"""
import argparse
import collections
import difflib
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP5 = HERE.parent
REPO = EXP5.parent
sys.path.insert(0, str(HERE))
from run_matrix import RULES, digest, evaluate_subset, extract_code, parse_max_memory, save_atomic

DEFAULT_SEEDS = [11, 29, 47, 71, 101, 131, 163, 197, 229, 263]
BASE_GUIDE = (
    "Reproduce a failure. Compare its execution with a successful case. "
    "Identify the first divergence. Change one cause and check the regression on an earlier success."
)
INITIAL = (REPO / "experiment3" / "src" / "v0.py").read_text()
STARTS = {
    "identify": (
        "def decide(observation, tools):\n"
        "    s = tools.identify()\n"
        "    f = int(s[1] > s[0])\n"
        "    return f, 'right' if observation['views'][f]['heading'] > 0 else 'left', {}\n"
    ),
    "direct": (
        "def decide(observation, tools):\n"
        "    scores = tools.direct()\n"
        "    return 0, 'right' if scores[1] > scores[0] else 'left', {}\n"
    ),
}


def read_json(p):
    return json.loads(p.read_text())


def load_phase(dataset_dir, phase):
    rooms = set(read_json(dataset_dir / "split.json")[phase])
    truth = read_json(dataset_dir / "truth.json")
    rows = []
    for k, t in sorted(truth.items()):
        if t["room"] in rooms:
            v = read_json(dataset_dir / "features" / f"{k}.json")
            rows.append(dict(key=k, truth=t, public={s: v[s] for s in ("observation", "visual")}))
    return rows


def assess(source, data):
    rows = evaluate_subset(source, data)
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for r, d in zip(rows, data):
        t = d["truth"]
        r["good_frame"] = r["frame"] in t["frames"]
        r["joint"] = bool(r["ok"] and r["good_frame"])
        groups[t["kind"]][t["pair"]].append(r["joint"])
    assert len(groups) == 3 and all(len(x) == 2 for ps in groups.values() for x in ps.values())
    rank = [
        sum(sum(all(x) for x in ps.values()) / len(ps) for ps in groups.values()) / 3.0,
        sum(r["ok"] for r in rows),
        -sum(len(r["calls"]) for r in rows),
    ]
    return rows, rank


def build_feedback(rows, old_rows, data):
    summary = collections.defaultdict(list)
    for r, b, d in zip(rows, old_rows, data):
        key = (
            "fixed"
            if r["joint"] and not b["joint"]
            else "regressed"
            if b["joint"] and not r["joint"]
            else "still_wrong"
            if not r["joint"]
            else "stable"
        )
        t = d["truth"]
        summary[key].append(
            dict(
                family=t["kind"],
                valid_frame=r["good_frame"],
                action_ok=r["ok"],
                calls=r["calls"],
                error=r.get("error"),
                trace=r.get("trace"),
                actual_frame=r["frame"],
                valid_frames=t["frames"],
                actual_turn=r["action"],
                expected_turn=t["correct"],
                views=d["public"]["observation"]["views"],
                readings={name: d["public"]["visual"][name] for name in r["calls"] if name in d["public"]["visual"]},
            )
        )
    return {k: dict(count=len(v), example=v[0]) for k, v in summary.items()}


class Generator:
    def __init__(self, model_path, device_mode="single", max_memory="", auto_dtype=False, backend="hf", tp=2, gpu_mem_util=0.65, local_only=False, mock=False):
        self.mock = mock
        self.model_path = model_path
        self.backend = backend
        if mock:
            self.model = None
            self.tok = None
            return
        if backend == "vllm":
            from transformers import AutoTokenizer
            from vllm import LLM

            self.tok = AutoTokenizer.from_pretrained(model_path, local_files_only=local_only)
            self.model = LLM(
                model=model_path,
                tensor_parallel_size=tp,
                gpu_memory_utilization=gpu_mem_util,
                max_model_len=8192,
                trust_remote_code=True,
            )
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_path, local_files_only=local_only)
        dmap = {"": "cuda:0"} if device_mode == "single" else "auto"
        kwargs = dict(
            dtype="auto" if auto_dtype else torch.bfloat16,
            device_map=dmap,
            attn_implementation="sdpa",
            local_files_only=local_only,
        )
        mm = parse_max_memory(max_memory)
        if mm:
            kwargs["max_memory"] = mm
        self.model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs).eval()

    def generate(self, prompt, seed, max_new_tokens=1200):
        if self.mock:
            if "Append exactly ONE short imperative sentence" in prompt:
                raw = "Always check that a localized point entry is present before reading its coordinates or choosing a fallback frame."
            else:
                raw = (
                    "```python\n"
                    "def decide(observation, tools):\n"
                    "    pts = tools.point()\n"
                    "    idx = 0 if pts[0] is not None else (1 if pts[1] is not None else 0)\n"
                    "    if pts[idx] is None:\n"
                    "        sc = tools.identify()\n"
                    "        idx = int(sc[1] > sc[0])\n"
                    "    vw = observation['views'][idx]\n"
                    "    x = vw['right_of_end_m'] + 1.8 * (1 if vw['heading'] > 0 else -1)\n"
                    "    return idx, 'right' if x > 0 else 'left', {}\n"
                    "```"
                )
            return dict(prompt=prompt, raw=raw, input_tokens=len(prompt.split()), output_tokens=len(raw.split()), seconds=0.01, seed=seed)

        try:
            chat = self.tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            chat = self.tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )

        if self.backend == "vllm":
            from vllm import SamplingParams

            sp = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=max_new_tokens, seed=seed)
            start = time.monotonic()
            outs = self.model.generate([chat], sp, use_tqdm=False)
            secs = time.monotonic() - start
            o = outs[0]
            return dict(
                prompt=prompt,
                raw=o.outputs[0].text,
                input_tokens=len(o.prompt_token_ids),
                output_tokens=len(o.outputs[0].token_ids),
                seconds=secs,
                seed=seed,
            )

        import torch

        first_dev = next(self.model.parameters()).device
        inp = self.tok(chat, return_tensors="pt").to(first_dev)
        n = int(inp.input_ids.shape[1])
        assert n <= 6000, f"Prompt too long: {n}"
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        start = time.monotonic()
        with torch.inference_mode():
            out = self.model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tok.eos_token_id,
            )[0, n:]
        return dict(
            prompt=prompt,
            raw=self.tok.decode(out, skip_special_tokens=True),
            input_tokens=n,
            output_tokens=int(len(out)),
            seconds=time.monotonic() - start,
            seed=seed,
        )


def code_call(gen, folder, name, seed, guide, source, data, diag):
    rows, rank = assess(source, data)
    prompt = (
        RULES.split("Optimize development accuracy")[0]
        + "All tool methods take ZERO arguments. Use at most TWO tool calls in the whole function. "
        "Save each result to a variable. Output concise code, under 35 lines, without prose or comments. "
        "Keep the working parts of the parent. Score first on whole paired tasks (valid evidence and action on BOTH), "
        "then on action accuracy and fewer calls. Return one fenced Python program.\n"
        "Debugging guide: "
        + guide
        + "\nParent source:\n"
        + source
        + "\nDevelopment feedback: "
        + json.dumps(diag or build_feedback(rows, rows, data))
    )
    p = folder / f"{name}.json"
    if p.exists():
        v = read_json(p)
        assert v["seed"] == seed
        return v
    v = gen.generate(prompt, seed, 1200)
    code = extract_code(v["raw"])
    new_rows, score = assess(code, data)
    v.update(
        source=code,
        parent=source,
        parent_hash=digest(source),
        diff="".join(difflib.unified_diff(source.splitlines(True), code.splitlines(True))),
        rank=score,
        parent_rank=rank,
        rows=new_rows,
        feedback=build_feedback(new_rows, rows, data),
        accepted=bool(score > rank and any(r["action"] for r in new_rows)),
    )
    save_atomic(p, v)
    return v


def validate_guide_sentence(raw_text, forbidden_targets):
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.S | re.I).strip()
    # Keep first non-empty line without quotes
    line = next((ln.strip().strip('"').strip("'") for ln in cleaned.splitlines() if ln.strip()), "")
    valid = (
        bool(line)
        and len(line.split()) <= 35
        and len(re.findall(r"[.!?](?:\s|$)", line)) <= 1
        and not re.search(r"[`{}=\d]|FloorPlan|\b(?:left|right)\b", line, re.I)
        and not any(re.search(r"\b" + re.escape(w) + r"\b", line, re.I) for w in forbidden_targets)
    )
    return line, valid


def run_mentor_stage(gen, out_dir, dataset_dir, seed):
    folder = out_dir / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    learn, cal, adapt = [load_phase(dataset_dir, ph) for ph in ("learn", "calibrate", "adapt")]
    parent = INITIAL
    diag = None
    records = []
    for j in range(2):
        v = code_call(gen, folder, f"learn{j}", seed * 100 + j, BASE_GUIDE, parent, learn, diag)
        if v["accepted"]:
            parent = v["source"]
        diag = v["feedback"]
        records.append(dict(feedback=diag, diff=v["diff"][:1800], accepted=v["accepted"]))

    gp = folder / "guide.json"
    prompt = (
        "Read the two code revisions and their results. Append exactly ONE short imperative sentence to the existing guide "
        "that would prevent a concrete error in a future code repair. Output only the added sentence, maximum 35 words. "
        "Be specific about what to inspect or check when testing a patch. General procedures only. "
        "No code, formulas, identifiers, coordinates, object names or example answers. Guide: "
        + BASE_GUIDE
        + "\nFeedback: "
        + json.dumps(records)
    )
    if gp.exists():
        meta = read_json(gp)
    else:
        meta = gen.generate(prompt, seed * 100 + 11, 200)
        targets = {r["public"]["observation"]["target"] for r in learn + cal + adapt}
        added, valid = validate_guide_sentence(meta["raw"], targets)
        meta.update(guide=(BASE_GUIDE + " " + added).strip(), added=added, valid=valid)
        save_atomic(gp, meta)

    challenger = meta["guide"] if meta["valid"] else BASE_GUIDE
    a, b = [
        code_call(gen, folder, f"cal_{tag}", seed * 100 + 17, g, INITIAL, cal, None)
        for tag, g in [("parent", BASE_GUIDE), ("candidate", challenger)]
    ]
    kept = bool(meta["valid"] and b["rank"] > a["rank"] and b["accepted"])
    chosen = challenger if kept else BASE_GUIDE
    save_atomic(
        folder / "guide_lock.json",
        dict(retained=kept, guide=chosen, added=meta["added"], valid=meta["valid"], sha=digest(chosen), parent=a["rank"], candidate=b["rank"]),
    )
    print(f"[mentor] seed={seed} valid={meta['valid']} retained={kept} added={meta['added']!r}", flush=True)


def run_student_stage(gen, out_dir, dataset_dir, seed):
    folder = out_dir / str(seed)
    glock = read_json(folder / "guide_lock.json")
    chosen = glock["guide"]
    adapt = load_phase(dataset_dir, "adapt")
    for start_name, initial in STARTS.items():
        for arm, g in [("B", BASE_GUIDE), ("C", chosen)]:
            parent = initial
            diag = None
            seq = [parent]
            for j in range(4):
                v = code_call(gen, folder, f"{start_name}_{arm}_{j}", seed * 100 + 30 + j, g, parent, adapt, diag)
                if v["accepted"]:
                    parent = v["source"]
                diag = v["feedback"]
                seq.append(parent)
            save_atomic(folder / f"{start_name}_{arm}_lock.json", dict(curve=seq, guide_hash=digest(g)))
    print(f"[student] locked seed={seed} (retained_guide={glock['retained']})", flush=True)


def score_holdout(out_dir, dataset_dir, seeds):
    holdout = load_phase(dataset_dir, "holdout")
    n_pairs = len(holdout) // 2
    locks = {}
    for s in seeds:
        for start_name in STARTS:
            for arm in ("B", "C"):
                locks[(s, start_name, arm)] = read_json(out_dir / str(s) / f"{start_name}_{arm}_lock.json")["curve"]

    cache = {}
    for curve in locks.values():
        for src in curve:
            h = digest(src)
            if h not in cache:
                rows, rank = assess(src, holdout)
                cache[h] = dict(rows=rows, rank=rank)

    res_dir = out_dir / "sealed_holdout"
    res_dir.mkdir(parents=True, exist_ok=True)
    save_atomic(res_dir / "lock.json", {"/".join(map(str, k)): [digest(c) for c in v] for k, v in locks.items()})
    save_atomic(res_dir / "sealed.json", cache)

    metrics = {}
    for (s, start_name, arm), curve in locks.items():
        h = digest(curve[-1])
        rows = cache[h]["rows"]
        families = collections.defaultdict(lambda: collections.defaultdict(list))
        for row, d in zip(rows, holdout):
            t = d["truth"]
            families[t["kind"]][t["pair"]].append(row["joint"])
        whole_curve = [int(round(cache[digest(c)]["rank"][0] * n_pairs)) for c in curve]
        metrics[f"{s}/{start_name}/{arm}"] = dict(
            curve_fraction=[cache[digest(c)]["rank"][0] for c in curve],
            curve_whole_pairs=whole_curve,
            total_pairs=n_pairs,
            by_kind={k: [sum(map(all, v.values())), len(v)] for k, v in families.items()},
            actions=sum(r["ok"] for r in rows),
            frames=sum(r["good_frame"] for r in rows),
        )
    save_atomic(res_dir / "metrics.json", metrics)
    print(f"[score] scored {len(cache)} distinct controllers across {len(seeds)} seeds on {n_pairs} holdout pairs.")


def main():
    ap = argparse.ArgumentParser(description="Run 10-seed & cross-scale mentor-student guide transfer.")
    ap.add_argument("--stage", choices=("mentor", "student", "both", "score"), required=True)
    ap.add_argument("--model", help="HF repo or local path for the active stage (mentor or student).")
    ap.add_argument("--exp-tag", required=True, help="Run group name, e.g. mentor30b_student4b_pilot or mentor4b_student4b_pilot.")
    ap.add_argument("--dataset-dir", type=Path, default=REPO / "experiment4" / "dataset" / "pilot")
    ap.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    ap.add_argument("--device", choices=("single", "auto"), default="auto")
    ap.add_argument("--backend", choices=("hf", "vllm"), default="hf")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--gpu-mem-util", type=float, default=0.65)
    ap.add_argument("--max-memory", default="")
    ap.add_argument("--auto-dtype", action="store_true")
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--out-root", type=Path, default=EXP5 / "mentor_runs")
    ap.add_argument("--mock-llm", action="store_true")
    args = ap.parse_args()

    out_dir = args.out_root / args.exp_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "score":
        score_holdout(out_dir, args.dataset_dir, args.seeds)
        return

    assert args.model or args.mock_llm, "--model is required unless --mock-llm is set"
    gen = Generator(
        args.model,
        device_mode=args.device,
        max_memory=args.max_memory,
        auto_dtype=args.auto_dtype,
        backend=args.backend,
        tp=args.tp,
        gpu_mem_util=args.gpu_mem_util,
        local_only=args.local_only,
        mock=args.mock_llm,
    )
    if args.stage in ("mentor", "both"):
        for s in args.seeds:
            run_mentor_stage(gen, out_dir, args.dataset_dir, s)
    if args.stage in ("student", "both"):
        for s in args.seeds:
            run_student_stage(gen, out_dir, args.dataset_dir, s)


if __name__ == "__main__":
    main()
