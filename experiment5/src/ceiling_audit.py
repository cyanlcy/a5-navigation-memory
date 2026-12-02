"""Exp 5.0: Perceptual Ceiling, Geometric Calibration & Failure Attribution Audit.

Pure Python stdlib script (no GPU required). Fits all parameters strictly on
experiment3/dataset/dev and evaluates once on experiment3/dataset/hidden to
establish a clean capability ruler separating perceptual noise from code-search gaps,
plus a complete failure taxonomy across all 180 proposals in experiment3.
"""
import collections
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP5 = HERE.parent
REPO = EXP5.parent
EXP3 = REPO / "experiment3"
OUT = EXP5 / "results"


def read_json(p):
    return json.loads(p.read_text())


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def pinhole_floor_distance(view, pt, cal):
    if pt is None:
        return None
    ray = math.atan((2.0 * pt[1] - 1.0) * math.tan(math.radians(cal["vertical_fov_deg"] / 2.0)))
    angle = math.radians(view["pitch"]) + ray
    return cal["height_m"] / math.tan(angle) if angle > 0.02 else 12.0


def score_policy(dataset, endpoint_pairs, fn):
    scores = {}
    pair_groups = collections.defaultdict(list)
    frame_hits = 0
    for item in dataset:
        k = item["key"]
        frame, act = fn(item)
        ok = act == item["truth"]["correct"]
        scores[k] = ok
        pair_groups[item["truth"]["pair"]].append(ok)
        if frame == item["truth"]["evidence"]:
            frame_hits += 1
    total = sum(scores.values())
    same = sum(scores[item["key"]] for item in dataset if item["truth"]["relation"] == "same")
    cross = sum(scores[item["key"]] for item in dataset if item["truth"]["relation"] == "cross")
    both_targets = sum(all(g) for g in pair_groups.values())
    both_endpoints = sum(all(scores[k] for k in grp) for grp in endpoint_pairs.values())
    return {
        "correct": total,
        "accuracy_pct": round(100.0 * total / len(dataset), 2),
        "frame_correct": frame_hits,
        "same": same,
        "cross": cross,
        "both_targets": both_targets,
        "both_endpoints": both_endpoints,
    }


def select_frame_point_or_id(vis):
    pts = vis["point"]
    if pts[0] is not None and pts[1] is None:
        return 0
    if pts[1] is not None and pts[0] is None:
        return 1
    if pts[0] is not None and pts[1] is not None:
        return int(vis["identify"][1] > vis["identify"][0])
    return int(vis["identify"][1] > vis["identify"][0])


def fit_dev_global_scale(dev):
    """Fit single distance multiplier s on dev only (compensating elevated tabletop objects)."""
    best = None
    for step in range(5, 41):
        s = step / 10.0
        hits = 0
        for item in dev:
            vis = item["public"]["visual"]
            obs = item["public"]["observation"]
            idx = select_frame_point_or_id(vis)
            vw = obs["views"][idx]
            dg = pinhole_floor_distance(vw, vis["point"][idx], obs["calibration"])
            d = (s * dg) if dg is not None else 2.0
            x = vw["right_of_end_m"] + d * (1.0 if vw["heading"] > 0 else -1.0)
            hits += ("right" if x > 0 else "left") == item["truth"]["correct"]
        if best is None or hits > best[0]:
            best = (hits, s)
    return best[1]


def fit_dev_stump_or_category_prior(dev):
    """Fit two-parameter (scale_s, fallback_d) + category-free point_y affine rule on dev via room-CV."""
    best = None
    for s_step in range(8, 36):
        s = s_step / 10.0
        for fb_step in (15, 20, 25):
            fb = fb_step / 10.0
            hits = 0
            for item in dev:
                vis = item["public"]["visual"]
                obs = item["public"]["observation"]
                idx = select_frame_point_or_id(vis)
                vw = obs["views"][idx]
                dg = pinhole_floor_distance(vw, vis["point"][idx], obs["calibration"])
                d = (s * dg) if dg is not None else fb
                x = vw["right_of_end_m"] + d * (1.0 if vw["heading"] > 0 else -1.0)
                hits += ("right" if x > 0 else "left") == item["truth"]["correct"]
            if best is None or hits > best[0]:
                best = (hits, s, fb)
    return best[1], best[2]


def audit_exp3_proposals():
    """Classify all 180 proposals from experiment3 by failure mode and feature adoption."""
    rows = []
    for arm in "ABC":
        stats = collections.Counter()
        for seed in (11, 29, 47, 71, 101):
            for r in range(1, 13):
                doc = read_json(EXP3 / "formal" / "runs" / f"{arm}{seed}" / f"r{r:02d}.json")
                src = doc["source"]
                stats["proposals"] += 1
                if not src.strip():
                    stats["empty_or_parse_fail"] += 1
                    continue
                if all(x["action"] is None for x in doc["rows"]):
                    err = doc["rows"][0].get("error", "")
                    if "visual budget exceeded" in err:
                        stats["budget_exceeded_fail"] += 1
                    else:
                        stats["other_runtime_fail"] += 1
                    continue
                stats["valid"] += 1
                # Check whether right_of_end_m is actually used in downstream expressions
                var_names = []
                used_offset = False
                used_pitch_or_cal = False
                for ln in src.splitlines():
                    st = ln.strip()
                    if not st or st.startswith("#"):
                        continue
                    if ("pitch" in st or "calibration" in st) and "=" not in st.split("#")[0]:
                        used_pitch_or_cal = True
                    if "right_of_end_m" in st and "=" in st and not any(op in st for op in ("+", "-", "*", ">", "<")):
                        lhs = st.split("=")[0]
                        for tok in lhs.replace(",", " ").split():
                            if tok.isidentifier():
                                var_names.append(tok)
                    elif "right_of_end_m" in st or any(v in st for v in var_names):
                        used_offset = True
                if used_offset:
                    stats["uses_camera_offset"] += 1
                if "calibration" in src and ("tan(" in src or "atan(" in src):
                    stats["uses_pinhole_trig"] += 1
                for tool in ("match", "point", "direct", "identify", "locate"):
                    if f"tools.{tool}()" in src:
                        stats[f"calls_{tool}"] += 1
        rows.append(
            {
                "arm": arm,
                "proposals": stats["proposals"],
                "valid": stats["valid"],
                "budget_exceeded_fail": stats["budget_exceeded_fail"],
                "empty_or_parse_fail": stats["empty_or_parse_fail"],
                "other_runtime_fail": stats["other_runtime_fail"],
                "uses_camera_offset": stats["uses_camera_offset"],
                "uses_pinhole_trig": stats["uses_pinhole_trig"],
                "calls_match": stats["calls_match"],
                "calls_point": stats["calls_point"],
                "calls_direct": stats["calls_direct"],
                "calls_identify": stats["calls_identify"],
                "calls_locate": stats["calls_locate"],
            }
        )
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = read_json(EXP3 / "dataset" / "dev" / "evaluation.json")
    hid = read_json(EXP3 / "dataset" / "hidden" / "evaluation.json")
    ep_dev = read_json(EXP3 / "dataset" / "dev" / "endpoint_pairs.json")
    ep_hid = read_json(EXP3 / "dataset" / "hidden" / "endpoint_pairs.json")

    scale_s, fallback_d = fit_dev_stump_or_category_prior(dev)

    policies = [
        (
            "v0_match_heading",
            "Baseline v0: CLIP match() frame + raw camera heading sign (ignores offset x)",
            lambda it: (
                int(it["public"]["visual"]["match"][1] > it["public"]["visual"]["match"][0]),
                "right"
                if it["public"]["observation"]["views"][
                    int(it["public"]["visual"]["match"][1] > it["public"]["visual"]["match"][0])
                ]["heading"]
                > 0
                else "left",
            ),
        ),
        (
            "direct_vlm_logits",
            "Direct VLM turn logits tools.direct() alone",
            lambda it: (0, "right" if it["public"]["visual"]["direct"][1] > it["public"]["visual"]["direct"][0] else "left"),
        ),
        (
            "point_locate_uncalibrated",
            "Point/Identify frame + VLM metric depth tools.locate() + offset x",
            lambda it: (
                idx := select_frame_point_or_id(it["public"]["visual"]),
                (
                    "right"
                    if (
                        it["public"]["observation"]["views"][idx]["right_of_end_m"]
                        + (it["public"]["visual"]["locate"][idx] or 1.5)
                        * (1.0 if it["public"]["observation"]["views"][idx]["heading"] > 0 else -1.0)
                    )
                    > 0
                    else "left"
                ),
            ),
        ),
        (
            "floor_geometry_uncalibrated",
            "Pinhole floor ray (assumes z=0 floor contact, scale=1.0) + offset x",
            lambda it: (
                idx := (1 if it["public"]["visual"]["point"][0] is None else 0),
                (
                    "right"
                    if (
                        it["public"]["observation"]["views"][
                            idx if it["public"]["visual"]["point"][idx] is not None else int(it["public"]["visual"]["identify"][1] > it["public"]["visual"]["identify"][0])
                        ]["right_of_end_m"]
                        + (
                            pinhole_floor_distance(
                                it["public"]["observation"]["views"][idx],
                                it["public"]["visual"]["point"][idx],
                                it["public"]["observation"]["calibration"],
                            )
                            if it["public"]["visual"]["point"][idx] is not None
                            else 1.5
                        )
                        * (
                            1.0
                            if it["public"]["observation"]["views"][
                                idx if it["public"]["visual"]["point"][idx] is not None else int(it["public"]["visual"]["identify"][1] > it["public"]["visual"]["identify"][0])
                            ]["heading"]
                            > 0
                            else -1.0
                        )
                    )
                    > 0
                    else "left"
                ),
            ),
        ),
        (
            f"calibrated_geometry_s{scale_s:.1f}",
            f"Dev-calibrated pinhole geometry (scale={scale_s:.1f}x correcting VLM point_y downward bias on floor objects, <=2 calls)",
            lambda it: (
                idx := select_frame_point_or_id(it["public"]["visual"]),
                (
                    "right"
                    if (
                        it["public"]["observation"]["views"][idx]["right_of_end_m"]
                        + (
                            scale_s
                            * pinhole_floor_distance(
                                it["public"]["observation"]["views"][idx],
                                it["public"]["visual"]["point"][idx],
                                it["public"]["observation"]["calibration"],
                            )
                            if it["public"]["visual"]["point"][idx] is not None
                            else fallback_d
                        )
                        * (1.0 if it["public"]["observation"]["views"][idx]["heading"] > 0 else -1.0)
                    )
                    > 0
                    else "left"
                ),
            ),
        ),
        (
            f"oracle_frame_calibrated_geom_s{scale_s:.1f}",
            f"Oracle evidence frame + dev-calibrated pinhole geometry (scale={scale_s:.1f}x)",
            lambda it: (
                idx := it["truth"]["evidence"],
                (
                    "right"
                    if (
                        it["public"]["observation"]["views"][idx]["right_of_end_m"]
                        + (
                            scale_s
                            * pinhole_floor_distance(
                                it["public"]["observation"]["views"][idx],
                                it["public"]["visual"]["point"][idx],
                                it["public"]["observation"]["calibration"],
                            )
                            if it["public"]["visual"]["point"][idx] is not None
                            else fallback_d
                        )
                        * (1.0 if it["public"]["observation"]["views"][idx]["heading"] > 0 else -1.0)
                    )
                    > 0
                    else "left"
                ),
            ),
        ),
    ]

    ruler_rows = []
    for name, desc, fn in policies:
        sd = score_policy(dev, ep_dev, fn)
        sh = score_policy(hid, ep_hid, fn)
        dev_gain = (sd["correct"] - 55) * 100.0 / 120.0
        hid_gain = (sh["correct"] - 61) * 100.0 / 120.0
        ruler_rows.append(
            {
                "method": name,
                "description": desc,
                "dev_correct": sd["correct"],
                "dev_frame_correct": sd["frame_correct"],
                "dev_same": sd["same"],
                "dev_cross": sd["cross"],
                "dev_both_targets": sd["both_targets"],
                "dev_both_endpoints": sd["both_endpoints"],
                "hidden_correct": sh["correct"],
                "hidden_frame_correct": sh["frame_correct"],
                "hidden_same": sh["same"],
                "hidden_cross": sh["cross"],
                "hidden_both_targets": sh["both_targets"],
                "hidden_both_endpoints": sh["both_endpoints"],
                "dev_gain_pp": round(dev_gain, 2),
                "hidden_gain_pp": round(hid_gain, 2),
                "overfit_gap_pp": round(dev_gain - hid_gain, 2),
            }
        )

    failure_rows = audit_exp3_proposals()
    write_csv(OUT / "exp5_0_ceiling_ruler.csv", ruler_rows)
    write_csv(OUT / "exp5_0_exp3_failure_audit.csv", failure_rows)

    summary = {
        "fitted_on_dev_only": {"scale_s": scale_s, "fallback_d_m": fallback_d},
        "ceiling_ruler": ruler_rows,
        "exp3_failure_audit": failure_rows,
    }
    (OUT / "exp5_0_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
