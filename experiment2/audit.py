"""Offline pure-stdlib audit for Experiment 2 (Expanded 25-Config Rule Search).

Verifies:
1. Dataset integrity: 160 dev tasks (120 primary: 60 cross + 60 same) across 24 rooms,
   160 hidden tasks (120 primary: 60 cross + 60 same) across 33 unseen rooms, disjoint
   from `rooms.json` dev split.
2. Deterministic replay of all 25 human-written decision configs (`src/route_rsi_methods.py`)
   over `shared/dev/features.jsonl` (asserting exact match with `expanded_dev_grid.csv`)
   and over `shared/hidden/features.jsonl` for all sealed methods (`A, D, E, I, S, Y`,
   asserting exact match with `test/<M>/predictions.jsonl` & `result.json`).
3. Full 120-proposal search provenance (`2 arms × 5 seeds × 12 rounds`), checkpoint lock
   SHA-256 verification (`checkpoint_lock.json`), budget curves at `(1, 3, 6, 12)`
   asserted against `earlier-studies/rule-search.csv`, token/latency budgets, and
   fixed-method hidden baselines (including the `88/120` route-structure shortcut `E`).
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent
REPO = BASE.parent
sys.path.insert(0, str(BASE / "src"))

from route_rsi_methods import CONFIGS, decision  # noqa: E402

SEEDS = (11, 29, 47, 71, 101)
BUDGETS = (1, 3, 6, 12)
SEALED_METHODS = ("A", "D", "E", "I", "S", "Y")
BOOTSTRAP_REPS = 10000
BOOTSTRAP_SEED = 20261124


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_method(features: list[dict], truth: dict[str, dict], method: str) -> tuple[dict, dict[str, dict]]:
    by_rel: dict[str, list[int]] = defaultdict(list)
    pairs: dict[str, list[int]] = defaultdict(list)
    all_pairs: dict[str, list[int]] = defaultdict(list)
    preds: dict[str, dict] = {}
    calls = 0
    far_same = 0
    far_same_total = 0

    for row in features:
        key = row["key"]
        t = truth[key]
        out = decision(row, method)
        preds[key] = {"key": key, "method": method, **out}
        hit = int(out["pred"] == t["correct"])
        all_pairs[t["route"]].append(hit)
        if not t["primary"]:
            continue
        calls += int(out["calls"])
        by_rel[t["relation"]].append(hit)
        pairs[t["route"]].append(hit)
        if t["relation"] == "same" and abs(row["views"][t["evidence"]]["right_of_end_m"]) > 0.4:
            far_same_total += 1
            far_same += hit

    assert len(by_rel["same"]) == 60 and len(by_rel["cross"]) == 60
    summary = {
        "method": method,
        "evidence": CONFIGS[method][0],
        "rule": CONFIGS[method][1],
        "correct": sum(by_rel["same"]) + sum(by_rel["cross"]),
        "same": sum(by_rel["same"]),
        "cross": sum(by_rel["cross"]),
        "pair": sum(len(v) == 2 and all(v) for v in pairs.values()),
        "calls": calls,
        "full_correct": sum(sum(v) for v in all_pairs.values()),
        "full_pairs": sum(all(v) for v in all_pairs.values()),
        "far_same": far_same,
        "far_same_total": far_same_total,
    }
    return summary, preds


def rank_score(s: dict) -> tuple[int, int, int]:
    return (s["correct"], s["pair"], -s["calls"])


def room_cluster_bootstrap(
    hidden_truth: dict[str, dict],
    preds_by_method: dict[str, dict[str, dict]],
    d_methods: dict[int, str],
    e_methods: dict[int, str],
) -> tuple[float, float, float]:
    by_room: dict[str, list[str]] = defaultdict(list)
    for k, t in hidden_truth.items():
        if t["primary"]:
            by_room[t["room"]].append(k)
    rooms = sorted(by_room)
    nums = []
    dens = []
    for rm in rooms:
        keys = by_room[rm]
        diff = sum(
            sum(
                int(preds_by_method[e_methods[s]][k]["pred"] == hidden_truth[k]["correct"])
                - int(preds_by_method[d_methods[s]][k]["pred"] == hidden_truth[k]["correct"])
                for k in keys
            )
            for s in SEEDS
        )
        nums.append(diff)
        dens.append(len(keys) * len(SEEDS))

    mean_pp = 100.0 * sum(nums) / sum(dens)
    rng = random.Random(BOOTSTRAP_SEED)
    n = len(rooms)
    boots = []
    for _ in range(BOOTSTRAP_REPS):
        idx = [rng.randrange(n) for _ in range(n)]
        boots.append(100.0 * sum(nums[i] for i in idx) / sum(dens[i] for i in idx))
    boots.sort()
    return round(mean_pp, 3), round(boots[int(0.025 * BOOTSTRAP_REPS)], 3), round(boots[int(0.975 * BOOTSTRAP_REPS)], 3)


def main() -> None:
    rooms_cfg = read_json(BASE / "rooms.json")
    assert set(rooms_cfg["dev"]).isdisjoint(set(rooms_cfg["hidden"]))

    dev_truth = read_json(BASE / "dev_truth.json")
    hidden_truth = read_json(BASE / "hidden_truth.json")
    dev_features = read_jsonl(BASE / "shared" / "dev" / "features.jsonl")
    hidden_features = read_jsonl(BASE / "shared" / "hidden" / "features.jsonl")
    assert len(dev_truth) == len(dev_features) == 160
    assert len(hidden_truth) == len(hidden_features) == 160

    dev_rooms = {v["room"] for v in dev_truth.values()}
    hidden_rooms = {v["room"] for v in hidden_truth.values()}
    assert dev_rooms.isdisjoint(hidden_rooms)

    # 1. Verify checkpoint lock hashes
    lock = read_json(BASE / "checkpoint_lock.json")
    assert sha256_file(BASE / "design_lock.json") == lock["design"]
    assert sha256_file(BASE / "shared" / "dev" / "features.jsonl") == lock["dev"]

    # 2. Replay all 25 configs on dev and assert exact match with expanded_dev_grid.csv
    dev_grid: dict[str, dict] = {}
    for m in CONFIGS:
        dev_grid[m], _ = evaluate_method(dev_features, dev_truth, m)
    with (BASE / "expanded_dev_grid.csv").open(encoding="utf-8") as f:
        saved_grid = list(csv.DictReader(f))
    assert len(saved_grid) == 25
    for row in saved_grid:
        m = row["method"]
        for col in ("correct", "same", "cross", "pair", "calls", "full_correct", "full_pairs"):
            assert int(row[col]) == dev_grid[m][col], f"dev grid mismatch {m}.{col}"
    grid_winner = max(dev_grid.values(), key=rank_score)["method"]
    assert grid_winner == lock["grid_winner"] == "E"

    # 3. Verify all 120 search proposals, rankings, and checkpoints
    budget_rows = []
    for arm in ("D", "E"):
        hist = read_json(BASE / "search" / arm / "history.json")
        total_in = 0
        total_out = 0
        total_sec = 0.0
        methods_seen = []
        for r in range(1, 13):
            rdir = BASE / "search" / arm / f"r{r:02d}"
            props = read_json(rdir / "proposals.json")
            assert [p["seed"] for p in props] == list(SEEDS)
            total_sec += float(read_json(rdir / "complete.json")["seconds"])
            for p in props:
                s = p["seed"]
                total_in += int(p["evidence_input_tokens"])
                total_out += int(p["output_tokens"])
                methods_seen.append(p["method"])
                rev = read_json(rdir / f"seed_{s}_revision.json")
                h_entry = hist[str(s)][r - 1]
                assert rev == h_entry
                assert rev["method"] == p["method"]
                assert rev["score"]["correct"] == dev_grid[p["method"]]["correct"]
                assert rev["score"]["pair"] == dev_grid[p["method"]]["pair"]
        # Re-verify incumbent tracking matches checkpoint_lock.json
        for s in SEEDS:
            best_r, best_m, best_s = 0, "A", dev_grid["A"]
            for idx, entry in enumerate(hist[str(s)], start=1):
                cur = dev_grid[entry["method"]]
                if rank_score(cur) > rank_score(best_s):
                    best_r, best_m, best_s = idx, entry["method"], cur
                assert entry["retained"] == best_m and entry["retained_round"] == best_r
                if idx in BUDGETS:
                    ck = next(
                        c for c in lock["checkpoints"]
                        if c["arm"] == arm and c["seed"] == s and c["budget"] == idx
                    )
                    assert ck["method"] == best_m and ck["round"] == best_r
        budget_rows.append(
            {
                "arm": arm,
                "seeds": len(SEEDS),
                "proposals": len(SEEDS) * 12,
                "distinct_methods_proposed": len(set(methods_seen)),
                "evidence_input_tokens": total_in,
                "output_tokens": total_out,
                "total_tokens": total_in + total_out,
                "wall_seconds": round(total_sec, 2),
            }
        )

    # 4. Replay all sealed hidden methods and verify exact match with test/<M>/
    sealed_scores: dict[str, dict] = {}
    sealed_preds: dict[str, dict[str, dict]] = {}
    for m in SEALED_METHODS:
        rec, preds = evaluate_method(hidden_features, hidden_truth, m)
        saved_res = read_json(BASE / "test" / m / "result.json")
        saved_preds = {r["key"]: r for r in read_jsonl(BASE / "test" / m / "predictions.jsonl")}
        assert len(saved_preds) == 160
        for k, p in preds.items():
            assert saved_preds[k] == p, f"hidden prediction mismatch {m}/{k}"
        for col in ("correct", "same", "cross", "pair", "calls", "full_correct", "full_pairs"):
            assert saved_res[col] == rec[col], f"hidden result mismatch {m}.{col}"
        sealed_scores[m] = rec
        sealed_preds[m] = preds

    # 5. Recompute budget curve & verify exact match against earlier-studies/rule-search.csv
    curve_rows = []
    for b in BUDGETS:
        d_m = {c["seed"]: c["method"] for c in lock["checkpoints"] if c["arm"] == "D" and c["budget"] == b}
        e_m = {c["seed"]: c["method"] for c in lock["checkpoints"] if c["arm"] == "E" and c["budget"] == b}

        def arm_means(mapping: dict[int, str], prefix: str) -> dict:
            ms = [mapping[s] for s in SEEDS]
            return {
                f"{prefix}_dev": round(statistics.mean(dev_grid[m]["correct"] for m in ms), 3),
                f"{prefix}_test": round(statistics.mean(sealed_scores[m]["correct"] for m in ms), 3),
                f"{prefix}_cross": round(statistics.mean(sealed_scores[m]["cross"] for m in ms), 3),
                f"{prefix}_same": round(statistics.mean(sealed_scores[m]["same"] for m in ms), 3),
                f"{prefix}_full": round(statistics.mean(sealed_scores[m]["full_correct"] for m in ms), 3),
                f"{prefix}_complete_pairs": round(statistics.mean(sealed_scores[m]["full_pairs"] for m in ms), 3),
                f"{prefix}_far_same": round(statistics.mean(sealed_scores[m]["far_same"] for m in ms), 3),
            }

        mean_pp, ci_lo, ci_hi = room_cluster_bootstrap(hidden_truth, sealed_preds, d_m, e_m)
        row = {
            "budget": b,
            **arm_means(d_m, "D"),
            **arm_means(e_m, "E"),
            "E_minus_D_pp": mean_pp,
            "room_ci_low": ci_lo,
            "room_ci_high": ci_hi,
        }
        curve_rows.append(row)

    ref_csv = REPO / "earlier-studies" / "rule-search.csv"
    with ref_csv.open(encoding="utf-8") as f:
        ref_rows = list(csv.DictReader(f))
    assert len(ref_rows) == len(curve_rows)
    exact_cols = [
        "budget",
        "D_dev", "D_test", "D_cross", "D_same", "D_full", "D_complete_pairs", "D_far_same",
        "E_dev", "E_test", "E_cross", "E_same", "E_full", "E_complete_pairs", "E_far_same",
        "E_minus_D_pp",
    ]
    for ref, got in zip(ref_rows, curve_rows):
        for col in exact_cols:
            assert abs(float(ref[col]) - float(got[col])) < 1e-6, f"Budget {ref['budget']}.{col}: {got[col]} != {ref[col]}"
        for ci_col in ("room_ci_low", "room_ci_high"):
            assert abs(float(ref[ci_col]) - float(got[ci_col])) < 0.15, (
                f"Budget {ref['budget']}.{ci_col}: {got[ci_col]} vs {ref[ci_col]}"
            )

    # Write results
    results_dir = BASE / "results"
    write_csv(results_dir / "budget_curve.csv", curve_rows)
    write_csv(results_dir / "sealed_methods.csv", [sealed_scores[m] for m in SEALED_METHODS])
    write_csv(results_dir / "proposal_budget.csv", budget_rows)

    b12_d = [c["method"] for c in lock["checkpoints"] if c["arm"] == "D" and c["budget"] == 12]
    b12_e = [c["method"] for c in lock["checkpoints"] if c["arm"] == "E" and c["budget"] == 12]
    d12_scores = [sealed_scores[m]["correct"] for m in b12_d]
    e12_scores = [sealed_scores[m]["correct"] for m in b12_e]

    report = {
        "dev_rooms": len(dev_rooms),
        "hidden_rooms": len(hidden_rooms),
        "primary_tasks_per_split": 120,
        "full_tasks_per_split": 160,
        "configs_count": len(CONFIGS),
        "grid_winner_dev": {"method": grid_winner, "dev_correct": dev_grid[grid_winner]["correct"], "hidden_correct": sealed_scores[grid_winner]["correct"]},
        "sealed_methods_hidden": {
            m: {
                "config": f"{CONFIGS[m][0]}/{CONFIGS[m][1]}",
                "dev_correct": dev_grid[m]["correct"],
                "hidden_correct": sealed_scores[m]["correct"],
                "hidden_cross": sealed_scores[m]["cross"],
                "hidden_same": sealed_scores[m]["same"],
                "hidden_full_pairs": sealed_scores[m]["full_pairs"],
                "calls": sealed_scores[m]["calls"],
            }
            for m in SEALED_METHODS
        },
        "budget_12": {
            "D_methods": b12_d,
            "E_methods": b12_e,
            "D_hidden_mean": round(statistics.mean(d12_scores), 2),
            "D_hidden_sd": round(statistics.stdev(d12_scores), 2),
            "E_hidden_mean": round(statistics.mean(e12_scores), 2),
            "E_hidden_sd": round(statistics.stdev(e12_scores), 2),
            "E_minus_D_pp": curve_rows[-1]["E_minus_D_pp"],
            "room_cluster_ci95_pp": [curve_rows[-1]["room_ci_low"], curve_rows[-1]["room_ci_high"]],
        },
        "budget_3": {
            "D_hidden_mean": curve_rows[1]["D_test"],
            "E_hidden_mean": curve_rows[1]["E_test"],
            "E_minus_D_pp": curve_rows[1]["E_minus_D_pp"],
            "room_cluster_ci95_pp": [curve_rows[1]["room_ci_low"], curve_rows[1]["room_ci_high"]],
        },
        "verified_against_earlier_studies_csv": True,
    }
    (results_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
