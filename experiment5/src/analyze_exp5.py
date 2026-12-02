"""Offline analyzer for Experiment 5 (pure Python stdlib, zero GPU required).

Verifies source hashes, reconstructs multi-scale & protocol comparison tables
with cross-seed variance, overfitting gaps, compliance/feature-adoption rates,
cost-per-success metrics, room-cluster bootstrap intervals, and 10-seed mentor
transfer results.
"""
import argparse
import collections
import csv
import hashlib
import json
import random
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP5 = HERE.parent
REPO = EXP5.parent
EXP3 = REPO / "experiment3"


def read_json(p):
    return json.loads(p.read_text())


def sha_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def parse_arm_seed(run_name):
    m = re.match(r"^([A-Za-z_]+?)(\d+)$", run_name)
    if not m:
        raise ValueError(f"Cannot parse arm/seed from {run_name!r}")
    return m.group(1), int(m.group(2))


def uses_offset_in_code(src):
    var_names = []
    for ln in src.splitlines():
        st = ln.strip()
        if not st or st.startswith("#"):
            continue
        if "right_of_end_m" in st and "=" in st and not any(op in st for op in ("+", "-", "*", ">", "<")):
            lhs = st.split("=")[0]
            for tok in lhs.replace(",", " ").split():
                if tok.isidentifier():
                    var_names.append(tok)
        elif "right_of_end_m" in st or any(v in st for v in var_names):
            return True
    return False


def analyze_matrix(runs_root, lock_path, hidden_dir, out_dir):
    if not lock_path.exists():
        print(f"[analyze_exp5] Skipping matrix analysis ({lock_path} not found yet).")
        return None

    lock = read_json(lock_path)
    ds = {s: read_json(EXP3 / "dataset" / s / "truth.json") for s in ("dev", "hidden")}
    ep = {s: read_json(EXP3 / "dataset" / s / "endpoint_pairs.json") for s in ("dev", "hidden")}

    hidden_scores = {}
    for h in lock["sources"]:
        hp = hidden_dir / f"{h}.json"
        if not hp.exists():
            hp = EXP3 / "formal" / "hidden_results" / f"{h}.json"
        assert hp.exists(), f"Missing hidden result for {h}"
        doc = read_json(hp)
        assert doc["hash"] == h and len(doc["rows"]) == 120
        hidden_scores[h] = {r["key"]: bool(r["ok"]) for r in doc["rows"]}

    def measure(scores, split):
        t = ds[split]
        groups = collections.defaultdict(list)
        for k, v in scores.items():
            groups[t[k]["pair"]].append(v)
        return dict(
            correct=sum(scores.values()),
            both_targets=sum(all(g) for g in groups.values()),
            both_endpoints=sum(all(scores[k] for k in grp) for grp in ep[split].values()),
            cross=sum(v for k, v in scores.items() if t[k]["relation"] == "cross"),
            same=sum(v for k, v in scores.items() if t[k]["relation"] == "same"),
        )

    dev_cache = {}
    for bname, bh in lock["baselines"].items():
        # Compute dev baseline scores from r00 or evaluation
        pass

    per_seed = []
    cost_groups = collections.defaultdict(collections.Counter)

    for key_prefix, meta in sorted(lock["runs"].items()):
        mtag, sname, rname = meta["model_tag"], meta["start"], meta["run"]
        arm, seed = parse_arm_seed(rname)
        run_dir = runs_root / mtag / f"start_{sname}" / rname
        docs = [read_json(run_dir / f"r{i:02d}.json") for i in range(meta["rounds"] + 1)]
        for r, d in enumerate(docs):
            h = d["hash"]
            assert sha_text(d["source"]) == h
            scores = {x["key"]: bool(x["ok"]) for x in d["rows"]}
            dev_cache[h] = scores
            if r > 0:
                cg = cost_groups[(mtag, sname, arm)]
                all_inv = all(x["action"] is None for x in d["rows"])
                bud_err = (not all_inv and False) or (
                    all_inv and d["rows"] and "visual budget exceeded" in (d["rows"][0].get("error") or "")
                )
                cg.update(
                    dict(
                        proposals=1,
                        input_tokens=d["input_tokens"],
                        output_tokens=d["output_tokens"],
                        generation_seconds=d["generation_seconds"],
                        all_invalid=int(all_inv),
                        budget_exceeded_fail=int(bool(bud_err)),
                        uses_camera_offset=int(not all_inv and uses_offset_in_code(d["source"])),
                        uses_pinhole_trig=int(not all_inv and "calibration" in d["source"] and ("tan(" in d["source"] or "atan(" in d["source"])),
                        accepted_dev_revisions=int(bool(d["accepted"])),
                    )
                )

        max_b = meta["rounds"]
        sel_r = meta["best_by_round"][max_b]
        sel_h = docs[sel_r]["hash"]
        start_h = docs[0]["hash"]
        per_seed.append(
            dict(
                model_tag=mtag,
                start=sname,
                arm=arm,
                seed=seed,
                budget=max_b,
                selected_round=sel_r,
                start_dev=sum(dev_cache[start_h].values()),
                start_hidden=sum(hidden_scores[start_h].values()),
                final_hash=sel_h,
                **{"dev_" + k: v for k, v in measure(dev_cache[sel_h], "dev").items()},
                **{"hidden_" + k: v for k, v in measure(hidden_scores[sel_h], "hidden").items()},
            )
        )

    write_csv(out_dir / "exp5_paired_seeds.csv", per_seed)

    grouped = collections.defaultdict(list)
    for row in per_seed:
        grouped[(row["model_tag"], row["start"], row["arm"])].append(row)

    main_rows = []
    cost_rows = []
    for (mtag, sname, arm), pool in sorted(grouped.items()):
        b_dev = pool[0]["start_dev"]
        b_hid = pool[0]["start_hidden"]
        d_vals = [r["dev_correct"] for r in pool]
        h_vals = [r["hidden_correct"] for r in pool]
        dg = [(v - b_dev) * 100.0 / 120.0 for v in d_vals]
        hg = [(v - b_hid) * 100.0 / 120.0 for v in h_vals]
        gaps = [a - b for a, b in zip(dg, hg)]
        sd_fn = lambda xs: round(statistics.stdev(xs), 2) if len(xs) >= 2 else 0.0
        var_fn = lambda xs: round(statistics.variance(xs), 2) if len(xs) >= 2 else 0.0

        main_rows.append(
            dict(
                model_tag=mtag,
                start=sname,
                arm=arm,
                seeds=len(pool),
                baseline_dev=b_dev,
                baseline_hidden=b_hid,
                dev_correct=round(statistics.mean(d_vals), 2),
                dev_correct_sd=sd_fn(d_vals),
                dev_correct_var=var_fn(d_vals),
                hidden_correct=round(statistics.mean(h_vals), 2),
                hidden_correct_sd=sd_fn(h_vals),
                hidden_correct_var=var_fn(h_vals),
                dev_gain_pp=round(statistics.mean(dg), 2),
                hidden_gain_pp=round(statistics.mean(hg), 2),
                overfit_gap_pp=round(statistics.mean(gaps), 2),
                overfit_gap_pp_sd=sd_fn(gaps),
                hidden_both_targets=round(statistics.mean(r["hidden_both_targets"] for r in pool), 2),
                hidden_both_endpoints=round(statistics.mean(r["hidden_both_endpoints"] for r in pool), 2),
                hidden_cross=round(statistics.mean(r["hidden_cross"] for r in pool), 2),
                hidden_same=round(statistics.mean(r["hidden_same"] for r in pool), 2),
            )
        )

        c = cost_groups[(mtag, sname, arm)]
        tot_tok = c["input_tokens"] + c["output_tokens"]
        val_p = c["proposals"] - c["all_invalid"]
        acc = c["accepted_dev_revisions"]
        hid_wins = sum(v > b_hid for v in h_vals)
        cost_rows.append(
            dict(
                model_tag=mtag,
                start=sname,
                arm=arm,
                proposals=c["proposals"],
                input_tokens=c["input_tokens"],
                output_tokens=c["output_tokens"],
                total_tokens=tot_tok,
                generation_seconds=round(c["generation_seconds"], 2),
                valid_proposals=val_p,
                valid_rate_pct=round(100.0 * val_p / c["proposals"], 2) if c["proposals"] else 0.0,
                budget_exceeded_fail=c["budget_exceeded_fail"],
                uses_camera_offset=c["uses_camera_offset"],
                uses_pinhole_trig=c["uses_pinhole_trig"],
                accepted_dev_revisions=acc,
                tokens_per_accepted_dev=round(tot_tok / acc, 1) if acc else "inf",
                seeds_beating_hidden_baseline=hid_wins,
                proposals_per_hidden_win=round(c["proposals"] / hid_wins, 2) if hid_wins else "inf",
                tokens_per_hidden_win=round(tot_tok / hid_wins, 1) if hid_wins else "inf",
            )
        )

    write_csv(out_dir / "exp5_main_matrix.csv", main_rows)
    write_csv(out_dir / "exp5_cost_and_compliance.csv", cost_rows)

    # Paired room-cluster bootstrap intervals within each (model_tag, start)
    rooms = collections.defaultdict(list)
    for k, t in ds["hidden"].items():
        rooms[t["room"]].append(k)
    room_keys = sorted(rooms)
    intervals = []
    by_ms = collections.defaultdict(dict)
    for row in per_seed:
        by_ms[(row["model_tag"], row["start"])].setdefault(row["arm"], {})[row["seed"]] = row["final_hash"]

    rng = random.Random(20261202)
    for (mtag, sname), arm_map in sorted(by_ms.items()):
        pairs_to_test = [("D", "B"), ("D", "A"), ("C_agg", "C"), ("B", "A")]
        for a, b in pairs_to_test:
            if a not in arm_map or b not in arm_map:
                continue
            shared_seeds = sorted(set(arm_map[a]) & set(arm_map[b]))
            if not shared_seeds:
                continue
            totals = {
                rm: sum(
                    int(hidden_scores[arm_map[a][s]][k]) - int(hidden_scores[arm_map[b][s]][k])
                    for s in shared_seeds
                    for k in rooms[rm]
                )
                for rm in room_keys
            }
            boot = []
            for _ in range(10000):
                picked = rng.choices(room_keys, k=len(room_keys))
                boot.append(100.0 * sum(totals[rm] for rm in picked) / (len(shared_seeds) * sum(len(rooms[rm]) for rm in picked)))
            boot.sort()
            intervals.append(
                dict(
                    model_tag=mtag,
                    start=sname,
                    comparison=f"{a}-{b}",
                    seeds=len(shared_seeds),
                    difference_pp=round(100.0 * sum(totals.values()) / (120.0 * len(shared_seeds)), 2),
                    low_95=round(boot[249], 2),
                    high_95=round(boot[9749], 2),
                )
            )
    write_csv(out_dir / "exp5_paired_room_intervals.csv", intervals)
    return {"main": main_rows, "cost": cost_rows, "intervals": intervals}


def analyze_mentor_runs(mentor_root, out_dir):
    if not mentor_root.exists():
        return []
    rows = []
    for exp_dir in sorted(p for p in mentor_root.iterdir() if p.is_dir()):
        mp = exp_dir / "sealed_holdout" / "metrics.json"
        if not mp.exists():
            continue
        metrics = read_json(mp)
        seed_dirs = sorted([p for p in exp_dir.iterdir() if p.is_dir() and p.name.isdigit()], key=lambda x: int(x.name))
        retained = sum(int(read_json(sd / "guide_lock.json")["retained"]) for sd in seed_dirs if (sd / "guide_lock.json").exists())
        valid_g = sum(int(read_json(sd / "guide_lock.json")["valid"]) for sd in seed_dirs if (sd / "guide_lock.json").exists())
        for start_name in ("direct", "identify"):
            b_final, c_final, wins, losses = [], [], 0, 0
            for sd in seed_dirs:
                s = sd.name
                kb, kc = f"{s}/{start_name}/B", f"{s}/{start_name}/C"
                if kb not in metrics or kc not in metrics:
                    continue
                vb = metrics[kb]["curve_whole_pairs"][-1]
                vc = metrics[kc]["curve_whole_pairs"][-1]
                tot_p = metrics[kb]["total_pairs"]
                b_final.append(vb)
                c_final.append(vc)
                wins += int(vc > vb)
                losses += int(vc < vb)
            if b_final:
                rows.append(
                    dict(
                        exp_tag=exp_dir.name,
                        start=start_name,
                        seeds=len(b_final),
                        valid_guides=valid_g,
                        retained_guides=retained,
                        total_holdout_pairs=tot_p,
                        arm_B_mean_pairs=round(statistics.mean(b_final), 2),
                        arm_C_mean_pairs=round(statistics.mean(c_final), 2),
                        delta_pairs=round(statistics.mean(c_final) - statistics.mean(b_final), 2),
                        seed_wins_C_gt_B=wins,
                        seed_losses_C_lt_B=losses,
                    )
                )
    write_csv(out_dir / "exp5_mentor_transfer.csv", rows)
    return rows


def main():
    ap = argparse.ArgumentParser(description="Analyze Experiment 5 outputs offline.")
    ap.add_argument("--runs-root", type=Path, default=EXP5 / "runs")
    ap.add_argument("--lock-path", type=Path, default=EXP5 / "candidate_lock.json")
    ap.add_argument("--hidden-dir", type=Path, default=EXP5 / "hidden_results")
    ap.add_argument("--mentor-root", type=Path, default=EXP5 / "mentor_runs")
    ap.add_argument("--out-dir", type=Path, default=EXP5 / "results")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    mat = analyze_matrix(args.runs_root, args.lock_path, args.hidden_dir, args.out_dir)
    men = analyze_mentor_runs(args.mentor_root, args.out_dir)
    out_summary = {"matrix": mat, "mentor_transfer": men}
    (args.out_dir / "exp5_summary.json").write_text(json.dumps(out_summary, indent=2))
    print(json.dumps(out_summary, indent=2))


if __name__ == "__main__":
    main()
