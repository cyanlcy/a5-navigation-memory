"""Pre-registration lock, candidate checkpoint lock, and one-shot sealed hidden scorer for Experiment 5.

Enforces strict Track A5 anti-leakage discipline:
1. `preregister`: Locks SHA-256 hashes of all runner/evaluator code and dataset locks into `experiment5/prerun_lock.json`.
2. `lock`: Freezes all selected checkpoints across (model_tag, start, arm, seed, budget) from completed `dev` runs
   into `experiment5/candidate_lock.json` BEFORE touching hidden data.
3. `score-hidden`: Evaluates each distinct locked source hash ONCE on `experiment3/dataset/hidden/evaluation.json`
   inside isolated `python3 -I -S execute.py` workers (requiring `--seal` Linux seccomp+chroot unless `--allow-unsealed-local-test` is passed).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP5 = HERE.parent
REPO = EXP5.parent
EXP3 = REPO / "experiment3"


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def save_atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    tmp.replace(path)


def cmd_preregister(args):
    tracked = [
        EXP3 / "src" / "v0.py",
        EXP3 / "src" / "execute.py",
        EXP3 / "src" / "isolation.py",
        EXP3 / "formal" / "dataset_lock.json",
        EXP5 / "starters" / "floor_geometry.py",
        EXP5 / "src" / "ceiling_audit.py",
        EXP5 / "src" / "run_matrix.py",
        EXP5 / "src" / "mentor_scale.py",
        EXP5 / "src" / "collect_noshortcut.py",
    ]
    manifest = {
        "protocol_note": "Pre-registered Experiment 5 manifest. Search scripts access dev only; hidden is scored once after candidate_lock.json is frozen.",
        "dev_room_split_arm_D": {
            "search_rooms_80q": ["FloorPlan1", "FloorPlan5", "FloorPlan12", "FloorPlan201", "FloorPlan203", "FloorPlan229", "FloorPlan309", "FloorPlan314"],
            "gate_rooms_40q": ["FloorPlan19", "FloorPlan206", "FloorPlan227", "FloorPlan315"],
        },
        "files": {str(p.relative_to(REPO)): sha_bytes(p.read_bytes()) for p in tracked if p.exists()},
    }
    out = EXP5 / "prerun_lock.json"
    save_atomic(out, manifest)
    print(f"[preregister] Wrote {out} ({len(manifest['files'])} locked files).")


def cmd_lock(args):
    runs_root = args.runs_root
    if not runs_root.exists():
        raise SystemExit(f"No runs directory found at {runs_root}")

    sources = {}
    checkpoints = {}
    runs_meta = {}

    # Always include baseline starters
    for sname, spath in [("v0", EXP3 / "src" / "v0.py"), ("floor_geometry", EXP5 / "starters" / "floor_geometry.py")]:
        txt = spath.read_text()
        sources[sha_text(txt)] = txt

    for model_dir in sorted(p for p in runs_root.iterdir() if p.is_dir()):
        mtag = model_dir.name
        for start_dir in sorted(p for p in model_dir.iterdir() if p.is_dir() and p.name.startswith("start_")):
            sname = start_dir.name[len("start_") :]
            for run_dir in sorted(p for p in start_dir.iterdir() if p.is_dir()):
                rname = run_dir.name
                round_files = sorted(run_dir.glob("r*.json"))
                if len(round_files) < 2:
                    continue
                max_r = len(round_files) - 1
                docs = [json.loads((run_dir / f"r{i:02d}.json").read_text()) for i in range(max_r + 1)]

                chain = [0]
                chain_hashes = [docs[0]["hash"]]
                best_by_round = [0]
                cur_best = 0
                sources[docs[0]["hash"]] = docs[0]["source"]
                assert sha_text(docs[0]["source"]) == docs[0]["hash"]

                for r in range(1, max_r + 1):
                    d = docs[r]
                    assert sha_text(d["source"]) == d["hash"], f"Hash mismatch in {mtag}/{sname}/{rname}/r{r:02d}"
                    if d["accepted"]:
                        cur_best = r
                        chain.append(r)
                        chain_hashes.append(d["hash"])
                        sources[d["hash"]] = d["source"]
                    best_by_round.append(cur_best)

                key_prefix = f"{mtag}/{sname}/{rname}"
                runs_meta[key_prefix] = {
                    "model_tag": mtag,
                    "start": sname,
                    "run": rname,
                    "rounds": max_r,
                    "chain": chain,
                    "hashes": chain_hashes,
                    "best_by_round": best_by_round,
                }
                for b in (1, 3, 6, 12):
                    if b <= max_r:
                        sel_r = best_by_round[b]
                        checkpoints[f"{key_prefix}/{b}"] = docs[sel_r]["hash"]

    lock_obj = {
        "baselines": {
            "v0": sha_text((EXP3 / "src" / "v0.py").read_text()),
            "floor_geometry": sha_text((EXP5 / "starters" / "floor_geometry.py").read_text()),
        },
        "checkpoints": checkpoints,
        "runs": runs_meta,
        "sources": sources,
    }
    save_atomic(args.lock_path, lock_obj)
    print(f"[lock] Locked {len(runs_meta)} runs and {len(sources)} distinct candidate programs into {args.lock_path}")


def cmd_score_hidden(args):
    sealed_env = os.environ.get("A5_SEALED_WORKER") == "1"
    if not sealed_env and not args.allow_unsealed_local_test:
        raise SystemExit(
            "Refusing unsealed hidden scoring. Set A5_SEALED_WORKER=1 inside the Linux isolated container, "
            "or pass --allow-unsealed-local-test ONLY for mock/dry-run verification."
        )
    if sealed_env:
        sys.path.insert(0, str(EXP3 / "src"))
        from isolation import no_network

        no_network()

    lock = json.loads(args.lock_path.read_text())
    items = json.loads((EXP3 / "dataset" / "hidden" / "evaluation.json").read_text())
    assert len(items) == 120

    out_dir = args.hidden_out
    out_dir.mkdir(parents=True, exist_ok=True)
    exp3_hidden_cache = EXP3 / "formal" / "hidden_results"

    exec_cmd = [
        sys.executable,
        "-I",
        "-S",
        str(EXP3 / "src" / "execute.py"),
        *(["--seal"] if sealed_env else []),
    ]

    total = len(lock["sources"])
    for idx, (h, src) in enumerate(sorted(lock["sources"].items()), 1):
        assert sha_text(src) == h
        dest = out_dir / f"{h}.json"
        if dest.exists():
            saved = json.loads(dest.read_text())
            assert saved["hash"] == h and len(saved["rows"]) == 120
            continue
        # Reuse verified experiment3 sealed result if identical program hash already exists
        prev = exp3_hidden_cache / f"{h}.json"
        if prev.exists():
            saved = json.loads(prev.read_text())
            assert saved["hash"] == h and len(saved["rows"]) == 120
            save_atomic(dest, saved)
            print(f"[score-hidden] ({idx}/{total}) reused verified exp3 cache for {h[:12]}", flush=True)
            continue

        rows = []
        for item in items:
            with tempfile.TemporaryDirectory() as tmp:
                try:
                    ex = subprocess.run(
                        exec_cmd,
                        cwd=tmp,
                        input=json.dumps({"source": src, "row": item["public"]}),
                        text=True,
                        capture_output=True,
                        timeout=3,
                        env={"PATH": "/usr/bin:/bin"},
                    )
                    if ex.returncode > 0 and sealed_env:
                        raise RuntimeError(ex.stderr[-280:])
                    if ex.returncode < 0:
                        res = dict(action=None, frame=None, calls=[], error="resource limit", isolated=sealed_env)
                    else:
                        res = json.loads(ex.stdout)
                except subprocess.TimeoutExpired:
                    res = dict(action=None, frame=None, calls=[], error="timeout", isolated=sealed_env)
            if sealed_env:
                assert res.get("isolated") is True
            rows.append(dict(key=item["key"], ok=res["action"] == item["truth"]["correct"], **res))
        save_atomic(dest, dict(hash=h, rows=rows))
        print(f"[score-hidden] ({idx}/{total}) scored {h[:12]} -> {sum(r['ok'] for r in rows)}/120", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Pre-register, lock, and score Experiment 5 candidates.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("preregister")

    p_lock = sub.add_parser("lock")
    p_lock.add_argument("--runs-root", type=Path, default=EXP5 / "runs")
    p_lock.add_argument("--lock-path", type=Path, default=EXP5 / "candidate_lock.json")

    p_score = sub.add_parser("score-hidden")
    p_score.add_argument("--lock-path", type=Path, default=EXP5 / "candidate_lock.json")
    p_score.add_argument("--hidden-out", type=Path, default=EXP5 / "hidden_results")
    p_score.add_argument("--allow-unsealed-local-test", action="store_true")

    args = ap.parse_args()
    if args.cmd == "preregister":
        cmd_preregister(args)
    elif args.cmd == "lock":
        cmd_lock(args)
    else:
        cmd_score_hidden(args)


if __name__ == "__main__":
    main()
