"""Replay any accepted revision chain and failure trace offline, with live isolated re-execution.

Default invocation replays the flagship B47 trace (r00 -> r03 -> r07) on the held-out split,
showing code diffs, model hypotheses, flipped questions (e.g. microwave rescued, stool broken),
and live verification via isolated `python3 -I -S execute.py` subprocesses.

Usage:
    python3 experiment3/src/replay_trace.py
    python3 experiment3/src/replay_trace.py --run B11 --split hidden
    python3 experiment3/src/replay_trace.py --run B47 --verify-all
    python3 experiment3/src/replay_trace.py --list
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
FORMAL = BASE / "formal"
DATASET = BASE / "dataset"


def read_json(path):
    return json.loads(path.read_text())


def sha256_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def extract_rationale(raw):
    """Extract the model's failure hypothesis text before the fenced Python block."""
    if not raw:
        return ""
    m = re.search(r"```", raw)
    prefix = raw[: m.start()].strip() if m else raw.strip()
    return " ".join(prefix.split())


def run_isolated(source, public_row):
    """Execute a candidate controller in an isolated Python (-I -S) worker subprocess."""
    with tempfile.TemporaryDirectory() as tmp:
        proc = subprocess.run(
            [sys.executable, "-I", "-S", str(HERE / "execute.py")],
            cwd=tmp,
            input=json.dumps({"source": source, "row": public_row}),
            capture_output=True,
            text=True,
            timeout=3,
            env={"PATH": "/usr/bin:/bin"},
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            raise RuntimeError(f"execute.py failed (rc={proc.returncode}): {proc.stderr[-250:]}")
        return json.loads(proc.stdout)


def load_recorded_rows(lock, run_name, round_idx, split):
    doc = read_json(FORMAL / "runs" / run_name / f"r{round_idx:02d}.json")
    h = doc["hash"]
    assert sha256_text(doc["source"]) == h, f"source hash mismatch for {run_name}/r{round_idx:02d}"
    if split == "dev":
        rows = {r["key"]: r for r in doc["rows"]}
    else:
        hid = read_json(FORMAL / "hidden_results" / f"{h}.json")
        assert hid["hash"] == h
        rows = {r["key"]: r for r in hid["rows"]}
    return doc, rows


def verify_question_live(source, eval_item, recorded_row):
    live = run_isolated(source, eval_item["public"])
    ok_live = live["action"] == eval_item["truth"]["correct"]
    matches = (
        live.get("frame") == recorded_row.get("frame")
        and live.get("action") == recorded_row.get("action")
        and live.get("calls") == recorded_row.get("calls")
        and live.get("trace") == recorded_row.get("trace")
        and ok_live == recorded_row.get("ok")
    )
    return matches, live


def format_view(idx, view):
    return (
        f"v{idx}(heading={view['heading']:+d}deg, "
        f"right={view['right_of_end_m']:+.2f}m, "
        f"fwd={view['forward_of_end_m']:+.2f}m)"
    )


def list_runs(lock):
    print(f"{'Run':<6} {'Chain':<12} {'Dev(start->end)':<18} {'Hidden(start->end)':<20} {'Final Hash':<14}")
    print("-" * 74)
    start_h = lock["start"]
    start_hid = sum(r["ok"] for r in read_json(FORMAL / "hidden_results" / f"{start_h}.json")["rows"])
    for name in sorted(lock["runs"]):
        info = lock["runs"][name]
        chain = info["chain"]
        r0 = read_json(FORMAL / "runs" / name / "r00.json")
        rf = read_json(FORMAL / "runs" / name / f"r{chain[-1]:02d}.json")
        end_h = info["hashes"][-1]
        end_hid = sum(r["ok"] for r in read_json(FORMAL / "hidden_results" / f"{end_h}.json")["rows"])
        chain_str = ">".join(f"r{i:02d}" for i in chain)
        print(
            f"{name:<6} {chain_str:<12} "
            f"{r0['rank'][0]:>2}/120 -> {rf['rank'][0]:>2}/120   "
            f"{start_hid:>2}/120 -> {end_hid:>2}/120     "
            f"{end_h[:12]}"
        )


def replay(args):
    lock = read_json(FORMAL / "candidate_lock.json")
    if args.list:
        list_runs(lock)
        return 0

    run_name = args.run
    if run_name not in lock["runs"]:
        raise SystemExit(f"Unknown run {run_name!r}. Available: {', '.join(sorted(lock['runs']))}")

    eval_items = {x["key"]: x for x in read_json(DATASET / args.split / "evaluation.json")}
    chain = lock["runs"][run_name]["chain"]

    docs = {}
    rows_by_round = {}
    for r in chain:
        doc, rows = load_recorded_rows(lock, run_name, r, args.split)
        docs[r] = doc
        rows_by_round[r] = rows

    live_checks_total = 0
    live_checks_passed = 0

    if args.verify_all and args.live:
        for r in chain:
            src = docs[r]["source"]
            for key in sorted(eval_items):
                ok, _ = verify_question_live(src, eval_items[key], rows_by_round[r][key])
                live_checks_total += 1
                if not ok:
                    raise RuntimeError(f"Live replay mismatch on {run_name} r{r:02d} key={key}")
                live_checks_passed += 1

    report = {
        "run": run_name,
        "split": args.split,
        "chain": chain,
        "revisions": [],
        "transitions": [],
    }

    for r in chain:
        doc = docs[r]
        split_score = sum(x["ok"] for x in rows_by_round[r].values())
        report["revisions"].append(
            {
                "round": r,
                "hash": doc["hash"],
                "dev_correct": doc["rank"][0],
                "split_correct": split_score,
                "total": len(eval_items),
            }
        )

    for parent_r, child_r in zip(chain, chain[1:]):
        p_doc, c_doc = docs[parent_r], docs[child_r]
        p_rows, c_rows = rows_by_round[parent_r], rows_by_round[child_r]
        fixed_keys = [k for k in sorted(eval_items) if not p_rows[k]["ok"] and c_rows[k]["ok"]]
        broken_keys = [k for k in sorted(eval_items) if p_rows[k]["ok"] and not c_rows[k]["ok"]]

        def build_case(kind, key):
            nonlocal live_checks_total, live_checks_passed
            item = eval_items[key]
            pr, cr = p_rows[key], c_rows[key]
            verified = None
            if args.live:
                if args.verify_all:
                    verified = True
                else:
                    ok_p, _ = verify_question_live(p_doc["source"], item, pr)
                    ok_c, _ = verify_question_live(c_doc["source"], item, cr)
                    live_checks_total += 2
                    if not (ok_p and ok_c):
                        raise RuntimeError(f"Live replay mismatch on {run_name} r{parent_r:02d}->r{child_r:02d} key={key}")
                    live_checks_passed += 2
                    verified = True
            return {
                "kind": kind,
                "key": key,
                "room": item["truth"]["room"],
                "target": item["public"]["observation"]["target"],
                "relation": item["truth"]["relation"],
                "truth_action": item["truth"]["correct"],
                "views": item["public"]["observation"]["views"],
                "visual": {
                    k: item["public"]["visual"][k]
                    for k in sorted(set(pr["calls"]) | set(cr["calls"]) | {"point", "direct", "match"})
                    if k in item["public"]["visual"]
                },
                "parent": {
                    "frame": pr["frame"],
                    "action": pr["action"],
                    "calls": pr["calls"],
                    "trace": pr.get("trace"),
                    "ok": pr["ok"],
                },
                "child": {
                    "frame": cr["frame"],
                    "action": cr["action"],
                    "calls": cr["calls"],
                    "trace": cr.get("trace"),
                    "ok": cr["ok"],
                },
                "live_verified": verified,
            }

        lim = args.limit if args.limit > 0 else None
        cases = [build_case("fixed", k) for k in fixed_keys[:lim]] + [
            build_case("broken", k) for k in broken_keys[:lim]
        ]

        report["transitions"].append(
            {
                "parent_round": parent_r,
                "child_round": child_r,
                "rationale": extract_rationale(c_doc.get("raw", "")),
                "diff": c_doc.get("diff", ""),
                "fixed_count": len(fixed_keys),
                "broken_count": len(broken_keys),
                "net_delta": len(fixed_keys) - len(broken_keys),
                "cases": cases,
            }
        )

    intervention_path = FORMAL / "interventions" / f"{run_name}.json"
    if intervention_path.exists() and run_name in lock.get("variants", {}):
        iv = read_json(intervention_path)
        fac = lock["variants"][run_name].get("factorial")
        if fac:
            def score_hash(h):
                return sum(r["ok"] for r in read_json(FORMAL / "hidden_results" / f"{h}.json")["rows"])

            report["factorial_intervention"] = {
                "rule": iv["rule"],
                "early_round": fac["early"],
                "late_round": fac["late"],
                "full_hidden": score_hash(lock["variants"][run_name]["final"]),
                "without_early_hidden": score_hash(fac["without_early"]),
                "without_late_hidden": score_hash(fac["without_late"]),
                "without_both_hidden": score_hash(fac["without_both"]),
            }

    report["live_checks"] = {"passed": live_checks_passed, "total": live_checks_total}

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print("=" * 78)
    print(f"TRACE REPLAY: {run_name}  |  Split: {args.split}  |  Chain: {' -> '.join(f'r{r:02d}' for r in chain)}")
    print("=" * 78)
    for rev in report["revisions"]:
        print(
            f"  r{rev['round']:02d}  hash={rev['hash'][:12]}  "
            f"dev={rev['dev_correct']}/120  {args.split}={rev['split_correct']}/{rev['total']}"
        )

    for tr in report["transitions"]:
        print("\n" + "-" * 78)
        print(
            f"EDIT r{tr['parent_round']:02d} -> r{tr['child_round']:02d}  |  "
            f"{args.split}: +{tr['fixed_count']} fixed, -{tr['broken_count']} broken "
            f"(net {tr['net_delta']:+d})"
        )
        print("-" * 78)
        if tr["rationale"]:
            print(f"Model hypothesis:\n  {tr['rationale']}\n")
        if tr["diff"]:
            print("Code diff:")
            for line in tr["diff"].rstrip().splitlines():
                print(f"  {line}")
            print()

        shown_note = f" (showing up to {args.limit} per category)" if args.limit > 0 else ""
        print(f"Flipped {args.split} examples{shown_note}:")
        for c in tr["cases"]:
            tag = "FIXED   " if c["kind"] == "fixed" else "BROKEN  "
            vtag = " [LIVE ISOLATED REPLAY: MATCH]" if c["live_verified"] else ""
            print(
                f"  [{tag}] key={c['key']}  room={c['room']}  target={c['target']}  "
                f"rel={c['relation']}  truth={c['truth_action']}{vtag}"
            )
            views_str = " | ".join(format_view(i, v) for i, v in enumerate(c["views"]))
            print(f"             poses:  {views_str}")
            print(
                f"             visual: point={c['visual'].get('point')}  "
                f"direct={c['visual'].get('direct')}  match={[round(x, 3) for x in c['visual'].get('match', [])]}"
            )
            p, ch = c["parent"], c["child"]
            print(
                f"             r{tr['parent_round']:02d}:    frame={p['frame']} action={p['action']} "
                f"calls={p['calls']} ok={p['ok']}"
            )
            print(
                f"             r{tr['child_round']:02d}:    frame={ch['frame']} action={ch['action']} "
                f"calls={ch['calls']} ok={ch['ok']}"
            )

    if "factorial_intervention" in report:
        fi = report["factorial_intervention"]
        print("\n" + "-" * 78)
        print(f"2x2 FACTORIAL INTERVENTION ({run_name}, hidden / 120)")
        print("-" * 78)
        print(f"  Rule: {fi['rule']}")
        print(
            f"  full={fi['full_hidden']}/120  |  "
            f"without_r{fi['early_round']:02d}={fi['without_early_hidden']}/120  |  "
            f"without_r{fi['late_round']:02d}={fi['without_late_hidden']}/120  |  "
            f"without_both(v0)={fi['without_both_hidden']}/120"
        )

    if args.live:
        print(
            f"\nVerification summary: {live_checks_passed}/{live_checks_total} live isolated "
            f"`python3 -I -S execute.py` executions matched saved decisions."
        )
    return 0


def main():
    parser = argparse.ArgumentParser(description="Replay accepted program revisions and failure traces offline.")
    parser.add_argument("--run", default="B47", help="Run ID to replay (default: B47).")
    parser.add_argument("--split", choices=("hidden", "dev"), default="hidden", help="Dataset split to inspect.")
    parser.add_argument("--limit", type=int, default=3, help="Max fixed & broken examples per edit (0 = all).")
    parser.add_argument("--no-live", dest="live", action="store_false", help="Skip live isolated execute.py replay.")
    parser.add_argument("--verify-all", action="store_true", help="Live-verify all 120 questions for every revision in chain.")
    parser.add_argument("--list", action="store_true", help="List all 15 runs and their revision chains.")
    parser.add_argument("--json", action="store_true", help="Output structured JSON instead of formatted text.")
    parser.set_defaults(live=True)
    raise SystemExit(replay(parser.parse_args()))


if __name__ == "__main__":
    main()
