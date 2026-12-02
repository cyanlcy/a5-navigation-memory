"""Offline pure-stdlib audit for Experiment 1 (Photo-Selection Rule Search).

Verifies:
1. Dataset construction coverage & 100% simulator physical-turn checks.
2. Deterministic photo-selection replay via `src/reacquisition_methods.py` on all
   32 dev tasks and 56 hidden tasks across baselines and search rounds.
3. Frozen winner SHA-256 hashes in `search/frozen_versions.json` and full 36-round
   dev search provenance (`D_11..E_47`).
4. Exact reproduction of `earlier-studies/photo-selection.csv`, plus paired room-cluster
   bootstrap 95% CI (10,000 resamples, seed 20261124), token/latency budget, and
   single-photo swap causal diagnostics.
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

import reacquisition_methods as methods  # noqa: E402

SEEDS = (11, 29, 47)
BASELINES = ("current", "recent", "clip", "both_sides")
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


def check_dataset(split: str, expected_ok: int, expected_total: int) -> tuple[dict, dict]:
    d = BASE / "dataset" / split
    with (d / "construction.csv").open(encoding="utf-8") as f:
        cons = list(csv.DictReader(f))
    ok_rooms = [r["scene"] for r in cons if r["status"] == "ok"]
    assert len(cons) == expected_total, f"{split}: expected {expected_total} candidate rooms, got {len(cons)}"
    assert len(ok_rooms) == expected_ok, f"{split}: expected {expected_ok} valid rooms, got {len(ok_rooms)}"

    with (d / "physical_turns.csv").open(encoding="utf-8") as f:
        turns = list(csv.DictReader(f))
    assert len(turns) == expected_ok * 4, f"{split}: expected {expected_ok * 4} physical turn rows, got {len(turns)}"
    assert all(r["passed"] == "True" for r in turns), f"{split}: physical turn check failed"

    inputs = {row["key"]: row for row in read_json(d / "inputs.json")}
    labels = {row["key"]: row for row in read_json(d / "labels.json")}
    assert len(inputs) == len(labels) == expected_ok * 2
    assert set(inputs) == set(labels)
    assert {v["room"] for v in labels.values()} == set(ok_rooms)
    return inputs, labels


def score_predictions(
    preds: list[dict],
    inputs: dict[str, dict],
    labels: dict[str, dict],
    expected_method: str,
) -> tuple[dict, dict[str, list[int]]]:
    assert len(preds) == len(labels) == len({p["key"] for p in preds})
    by_room: dict[str, list[int]] = defaultdict(list)
    by_side = {"left": 0, "right": 0}
    correct = 0
    for row in preds:
        key = row["key"]
        inp = inputs[key]
        lab = labels[key]
        assert row["method"] == expected_method, f"method mismatch: {row['method']} != {expected_method}"
        replayed = methods.select(expected_method, inp["entries"], inp["visual_distance"])
        assert row["indices"] == replayed, f"{key}/{expected_method}: {row['indices']} != {replayed}"
        hit = int(row["prediction"] == lab["label"])
        correct += hit
        by_side[lab["label"]] += hit
        by_room[lab["room"]].append(hit)
    assert all(len(v) == 2 for v in by_room.values())
    summary = {
        "method": expected_method,
        "rooms": len(by_room),
        "tasks": len(preds),
        "correct": correct,
        "correct_left": by_side["left"],
        "correct_right": by_side["right"],
        "both_correct": sum(all(v) for v in by_room.values()),
    }
    return summary, by_room


def room_cluster_ci(
    d_rooms: dict[int, dict[str, list[int]]],
    e_rooms: dict[int, dict[str, list[int]]],
) -> tuple[float, float, float]:
    rooms = sorted(d_rooms[SEEDS[0]].keys())
    deltas = []
    for room in rooms:
        room_diffs = [
            (sum(e_rooms[s][room]) - sum(d_rooms[s][room])) / len(d_rooms[s][room])
            for s in SEEDS
        ]
        deltas.append(sum(room_diffs) / len(SEEDS))
    mean_pp = 100.0 * sum(deltas) / len(deltas)
    rng = random.Random(BOOTSTRAP_SEED)
    n = len(deltas)
    boots = []
    for _ in range(BOOTSTRAP_REPS):
        sample = [deltas[rng.randrange(n)] for _ in range(n)]
        boots.append(100.0 * sum(sample) / n)
    boots.sort()
    lo = boots[int(0.025 * BOOTSTRAP_REPS)]
    hi = boots[int(0.975 * BOOTSTRAP_REPS)]
    return round(mean_pp, 3), round(lo, 3), round(hi, 3)


def main() -> None:
    dev_inputs, dev_labels = check_dataset("dev", expected_ok=16, expected_total=18)
    hid_inputs, hid_labels = check_dataset("hidden", expected_ok=28, expected_total=30)

    frozen = read_json(BASE / "search" / "frozen_versions.json")
    assert len(frozen["versions"]) == 10
    assert sha256_file(BASE / "search" / "candidates.csv") == frozen["candidate_sha256"]

    # Verify all 36 dev search rounds & winners + aggregate proposal budgets
    budget_rows = []
    dev_winners: dict[str, dict] = {}
    for arm in ("D", "E"):
        total_in = 0
        total_out = 0
        total_sec = 0.0
        unique_methods = []
        for seed in SEEDS:
            run_name = f"{arm}_{seed}"
            run_dir = BASE / "search" / run_name
            winner = read_json(run_dir / "winner.json")
            fentry = next(v for v in frozen["versions"] if v["name"] == run_name)
            assert sha256_file(run_dir / "winner.json") == fentry["winner_sha256"]
            assert winner["round"] == fentry["round"]
            assert winner["results"]["method"] == fentry["method"]

            hist = []
            for r in range(1, 7):
                rdir = run_dir / f"r{r}"
                prop = read_json(rdir / "proposal" / "proposal.json")
                res = read_json(rdir / "result.json")
                preds = read_jsonl(rdir / "evaluation" / "predictions.jsonl")
                recomputed, _ = score_predictions(preds, dev_inputs, dev_labels, prop["method"])
                assert recomputed["correct"] == res["correct"]
                assert recomputed["both_correct"] == res["pairs"]
                assert recomputed["correct_left"] == res["by_side"]["left"]
                assert recomputed["correct_right"] == res["by_side"]["right"]
                total_in += int(prop["input_tokens"])
                total_out += int(prop["output_tokens"])
                total_sec += float(prop["seconds"])
                unique_methods.append((seed, prop["method"]))
                hist.append((r, recomputed))

            best_round, best_res = max(hist, key=lambda x: (x[1]["correct"], x[1]["both_correct"]))
            assert best_round == winner["round"]
            assert best_res["method"] == winner["results"]["method"]
            dev_winners[run_name] = best_res

        budget_rows.append(
            {
                "arm": arm,
                "seeds": len(SEEDS),
                "proposals": len(SEEDS) * 6,
                "distinct_methods_across_runs": len({m for _, m in unique_methods}),
                "input_tokens": total_in,
                "output_tokens": total_out,
                "total_tokens": total_in + total_out,
                "proposal_seconds": round(total_sec, 2),
            }
        )

    # Build full summary table matching earlier-studies/photo-selection.csv
    summary_rows: list[dict] = []
    for name in BASELINES:
        preds = read_jsonl(BASE / "evaluation" / "dev" / name / "predictions.jsonl")
        rec, _ = score_predictions(preds, dev_inputs, dev_labels, name)
        saved = read_json(BASE / "evaluation" / "dev" / name / "score.json")
        assert rec["correct"] == saved["correct"] and rec["both_correct"] == saved["pairs"]
        summary_rows.append({"split": "dev", "name": name, **rec})

    for seed in SEEDS:
        for arm in ("D", "E"):
            run_name = f"{arm}_{seed}"
            summary_rows.append({"split": "dev", "name": run_name, **dev_winners[run_name]})

    d_hid_rooms: dict[int, dict[str, list[int]]] = {}
    e_hid_rooms: dict[int, dict[str, list[int]]] = {}
    hid_scores: dict[str, dict] = {}
    for name in (*BASELINES, "D_11", "E_11", "D_29", "E_29", "D_47", "E_47"):
        fentry = next(v for v in frozen["versions"] if v["name"] == name)
        method = fentry["method"]
        preds = read_jsonl(BASE / "evaluation" / "hidden" / name / "predictions.jsonl")
        rec, by_room = score_predictions(preds, hid_inputs, hid_labels, method)
        saved = read_json(BASE / "evaluation" / "hidden" / name / "score.json")
        assert rec["correct"] == saved["correct"] and rec["both_correct"] == saved["pairs"]
        summary_rows.append({"split": "hidden", "name": name, **rec})
        hid_scores[name] = rec
        if name.startswith("D_"):
            d_hid_rooms[int(name.split("_")[1])] = by_room
        elif name.startswith("E_"):
            e_hid_rooms[int(name.split("_")[1])] = by_room

    # Verify exact match with earlier-studies/photo-selection.csv
    ref_csv = REPO / "earlier-studies" / "photo-selection.csv"
    with ref_csv.open(encoding="utf-8") as f:
        ref_rows = list(csv.DictReader(f))
    assert len(ref_rows) == len(summary_rows)
    for ref, got in zip(ref_rows, summary_rows):
        for k, v in ref.items():
            assert str(got[k]) == v, f"Mismatch on {ref['split']}/{ref['name']}.{k}: {got[k]} != {v}"

    # Paired room-cluster bootstrap & swap diagnostics
    e_minus_d_pp, ci_lo, ci_hi = room_cluster_ci(d_hid_rooms, e_hid_rooms)
    d_vals = [hid_scores[f"D_{s}"]["correct"] for s in SEEDS]
    e_vals = [hid_scores[f"E_{s}"]["correct"] for s in SEEDS]

    with (BASE / "swaps" / "pairs.csv").open(encoding="utf-8") as f:
        swaps = list(csv.DictReader(f))
    swap_improved = sum(
        int(r["d_action"] != r["expected"] and r["swap_action"] == r["expected"]) for r in swaps
    )
    swap_worsened = sum(
        int(r["d_action"] == r["expected"] and r["swap_action"] != r["expected"]) for r in swaps
    )
    swap_unchanged = len(swaps) - swap_improved - swap_worsened

    results_dir = BASE / "results"
    write_csv(results_dir / "summary.csv", summary_rows)
    write_csv(results_dir / "budget.csv", budget_rows)

    report = {
        "dev_rooms": 16,
        "dev_candidate_rooms": 18,
        "hidden_rooms": 28,
        "hidden_candidate_rooms": 30,
        "hidden_baselines": {
            b: {"correct": hid_scores[b]["correct"], "total": 56, "acc_pct": round(100 * hid_scores[b]["correct"] / 56, 2)}
            for b in BASELINES
        },
        "hidden_arms": {
            "D": {
                "per_seed": d_vals,
                "mean": round(statistics.mean(d_vals), 2),
                "sd": round(statistics.stdev(d_vals), 2),
                "acc_pct": round(100 * statistics.mean(d_vals) / 56, 2),
            },
            "E": {
                "per_seed": e_vals,
                "mean": round(statistics.mean(e_vals), 2),
                "sd": round(statistics.stdev(e_vals), 2),
                "acc_pct": round(100 * statistics.mean(e_vals) / 56, 2),
            },
        },
        "E_minus_D_hidden_pp": e_minus_d_pp,
        "room_cluster_ci95_pp": [ci_lo, ci_hi],
        "swap_diagnostic": {
            "total": len(swaps),
            "improved": swap_improved,
            "unchanged": swap_unchanged,
            "worsened": swap_worsened,
        },
        "verified_against_earlier_studies_csv": True,
    }
    (results_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
