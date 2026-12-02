"""AI2-THOR 5.0 No-Shortcut Paired Dataset Collector + Dual-5090 Feature Sharder.

Builds `experiment5/dataset/noshortcut_v2` across 16 unseen AI2-THOR rooms
(4 rooms per split: learn, calibrate, adapt, holdout -> 96 questions / 48 pairs,
2x the scale of experiment4/dataset/pilot and 100% room-disjoint from experiment4).

Every room contributes three physically verified paired challenges:
1. `target` pair: same trajectory & old photos, two distinct targets seen only in
   frame 0 vs frame 1 requiring opposite endpoint turns (`left` vs `right`).
2. `endpoint` pair: same old photos & target, two endpoints along the lateral corridor
   where translation flips the true target turn from `left` to `right` (or vice versa).
3. `reliability` pair: target visible in both old photos (`frames=[0,1]`), paired with an
   occluded twin where the lower 75% (`y >= 128`) of one photo is masked gray `(80,80,80)`.

Run in two steps on the 2x RTX 5090 Linux server:
  Step A (simulator env `simenv`):
    python3 experiment5/src/collect_noshortcut.py collect
  Step B (inference env `policyenv`, dual-5090 sharded):
    CUDA_VISIBLE_DEVICES=0 python3 experiment5/src/collect_noshortcut.py features --shard 0 --shards 2 &
    CUDA_VISIBLE_DEVICES=1 python3 experiment5/src/collect_noshortcut.py features --shard 1 --shards 2 &
    wait
"""
import argparse
import collections
import hashlib
import json
import math
import re
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP5 = HERE.parent
REPO = EXP5.parent

# Candidate pools (100% disjoint from experiment4/dataset/pilot: 17, 29, 212, 216, 222, 223, 319, 327)
# Collector picks the first 16 rooms that yield all 3 physically verified pair families (4 per split).
CANDIDATE_ROOMS = [
    # Kitchens
    "FloorPlan2", "FloorPlan4", "FloorPlan6", "FloorPlan15", "FloorPlan24", "FloorPlan27",
    "FloorPlan7", "FloorPlan8", "FloorPlan9", "FloorPlan10", "FloorPlan14", "FloorPlan16",
    # Living rooms
    "FloorPlan204", "FloorPlan209", "FloorPlan211", "FloorPlan218", "FloorPlan225",
    "FloorPlan202", "FloorPlan207", "FloorPlan208", "FloorPlan210", "FloorPlan215", "FloorPlan219",
    # Bedrooms
    "FloorPlan304", "FloorPlan307", "FloorPlan318", "FloorPlan321", "FloorPlan323",
    "FloorPlan301", "FloorPlan302", "FloorPlan305", "FloorPlan306", "FloorPlan308", "FloorPlan310",
]

FRIENDLY_CATEGORY = {
    "GarbageCan": "garbage can",
    "HousePlant": "house plant",
    "CoffeeMachine": "coffee machine",
    "SideTable": "side table",
    "DiningTable": "dining table",
    "DeskLamp": "desk lamp",
    "FloorLamp": "floor lamp",
    "TissueBox": "tissue box",
    "AlarmClock": "alarm clock",
    "LaundryHamper": "laundry hamper",
    "Television": "television",
    "Microwave": "microwave",
    "Laptop": "laptop",
    "Pillow": "pillow",
    "Stool": "stool",
    "Chair": "chair",
    "Bowl": "bowl",
    "Kettle": "kettle",
    "Toaster": "toaster",
    "Pot": "pot",
    "Pan": "pan",
    "Box": "box",
    "Vase": "vase",
    "BasketBall": "basketball",
}


def make_id(seed_str):
    return hashlib.sha256(seed_str.encode()).hexdigest()[:18]


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def visible_categories(event, min_pixels=350):
    """Return {friendly_name: pixel_count} of uniquely identifiable objects in current frame."""
    masks = getattr(event, "instance_masks", {}) or {}
    objs = {o["objectId"]: o for o in event.metadata["objects"]}
    by_cat = collections.defaultdict(list)
    for oid, mask in masks.items():
        if oid not in objs:
            continue
        o = objs[oid]
        cat = o["objectType"]
        if cat not in FRIENDLY_CATEGORY:
            continue
        px = int(mask.sum())
        if px >= min_pixels:
            by_cat[FRIENDLY_CATEGORY[cat]].append((oid, px))
    # Keep categories with a single dominant visible instance so queries are unambiguous
    return {cat: items[0][1] for cat, items in by_cat.items() if len(items) == 1}


def pose_relative_to_end(pose, end_pose):
    """Compute (heading_rel_deg, right_of_end_m, forward_of_end_m) matching experiment3/4 convention."""
    yaw_end = math.radians(end_pose["yaw"])
    # AI2-THOR axes: yaw=0 faces +Z, yaw=90 faces +X (right vector at yaw=0 is +X, forward is +Z)
    fwd_x, fwd_z = math.sin(yaw_end), math.cos(yaw_end)
    right_x, right_z = math.cos(yaw_end), -math.sin(yaw_end)
    dx = pose["x"] - end_pose["x"]
    dz = pose["z"] - end_pose["z"]
    right_m = round(dx * right_x + dz * right_z, 3)
    fwd_m = round(dx * fwd_x + dz * fwd_z, 3)
    dh = ((pose["yaw"] - end_pose["yaw"] + 180) % 360) - 180
    return int(round(dh)), right_m, fwd_m


def collect_dataset(args):
    import numpy as np
    from PIL import Image
    from ai2thor.controller import Controller
    from ai2thor.platform import CloudRendering

    out = args.dataset_dir
    (out / "rgb").mkdir(parents=True, exist_ok=True)

    ctrl = Controller(
        scene="FloorPlan2",
        gridSize=0.25,
        snapToGrid=False,
        rotateStepDegrees=90,
        visibilityDistance=12,
        renderInstanceSegmentation=True,
        width=512,
        height=512,
        fieldOfView=80,
        platform=CloudRendering,
    )

    inputs = []
    truth = {}
    accepted_rooms = []

    for room in CANDIDATE_ROOMS:
        if len(accepted_rooms) >= args.target_rooms:
            break
        ev = ctrl.reset(scene=room)
        reach = ctrl.step(action="GetReachablePositions").metadata["actionReturn"]
        pos_set = {(round(p["x"], 2), round(p["z"], 2)): p["y"] for p in reach}

        # Find longest straight lateral corridors along cardinal axes
        corridors = []
        for (x0, z0), y0 in sorted(pos_set.items()):
            for yaw, step_dx, step_dz in [(0, -0.25, 0.0), (90, 0.0, 0.25), (180, 0.25, 0.0), (270, 0.0, -0.25)]:
                pts = []
                for k in range(14):
                    xk, zk = round(x0 + k * step_dx, 2), round(z0 + k * step_dz, 2)
                    if (xk, zk) in pos_set:
                        pts.append((xk, y0, zk))
                    else:
                        break
                if len(pts) >= 7:
                    corridors.append((len(pts), yaw, pts))
        corridors.sort(key=lambda t: -t[0])
        if not corridors:
            print(f"[collect] SKIP {room}: no >=7-step corridor", flush=True)
            continue

        def snap_photo(x, y, z, yaw, pitch):
            e = ctrl.step(action="TeleportFull", position=dict(x=x, y=y, z=z), rotation=dict(x=0, y=yaw, z=0), horizon=pitch, standing=True)
            return e, Image.fromarray(e.frame), visible_categories(e)

        def save_route_images(route_id, im0, im1, imc):
            d = out / "rgb" / route_id
            d.mkdir(parents=True, exist_ok=True)
            im0.save(d / "old0.png")
            im1.save(d / "old1.png")
            imc.save(d / "current.png")

        found = {"target": False, "endpoint": False, "reliability": False}
        room_inputs = []
        room_truth = {}
        room_images = []

        for _, base_yaw, pts in corridors:
            if all(found.values()):
                break
            n = len(pts)
            cand_triples = [(1, 3, n - 1), (0, 2, n - 1), (1, 4, n - 2), (0, 3, n - 2)]
            for i0, i1, ie in cand_triples:
                if ie >= n or i1 >= ie:
                    continue
                p0, p1, pe = pts[i0], pts[i1], pts[ie]
                e0, im0, vis0 = snap_photo(*p0, (base_yaw - 90) % 360, 30)
                e1, im1, vis1 = snap_photo(*p1, (base_yaw + 90) % 360, 30)
                ec, imc, visc = snap_photo(*pe, base_yaw, 45)
                el, _, vis_left = snap_photo(*pe, (base_yaw - 90) % 360, 30)
                er, _, vis_right = snap_photo(*pe, (base_yaw + 90) % 360, 30)

                pose0 = dict(x=p0[0], z=p0[2], yaw=(base_yaw - 90) % 360, pitch=30, step=2 + i0 * 3)
                pose1 = dict(x=p1[0], z=p1[2], yaw=(base_yaw + 90) % 360, pitch=30, step=5 + i1 * 3)
                pose_end = dict(x=pe[0], z=pe[2], yaw=base_yaw, pitch=45)

                def make_views(pend):
                    out_v = []
                    for pv in (pose0, pose1):
                        h, rm, fm = pose_relative_to_end(pv, pend)
                        out_v.append(dict(step=pv["step"], heading=h, pitch=pv["pitch"], right_of_end_m=rm, forward_of_end_m=fm))
                    return out_v

                movement_log = [["start", 1], ["RotateLeft", 1], ["LookDown", 1], ["LookUp", 1], ["RotateRight", 2], ["MoveLeft", ie - i0]]
                cal_meta = dict(height_m=1.575, vertical_fov_deg=80)

                if not found["target"]:
                    only0 = [c for c in vis0 if c not in vis1 and c not in visc]
                    only1 = [c for c in vis1 if c not in vis0 and c not in visc]
                    pair_match = None
                    for ta in only0:
                        turn_a = "left" if (ta in vis_left and ta not in vis_right) else ("right" if (ta in vis_right and ta not in vis_left) else None)
                        if not turn_a:
                            continue
                        for tb in only1:
                            turn_b = "left" if (tb in vis_left and tb not in vis_right) else ("right" if (tb in vis_right and tb not in vis_left) else None)
                            if turn_b and turn_b != turn_a:
                                pair_match = (ta, turn_a, tb, turn_b)
                                break
                        if pair_match:
                            break
                    if pair_match:
                        ta, turn_a, tb, turn_b = pair_match
                        pair_id = make_id(f"{room}:target:{base_yaw}:{i0}:{i1}:{ie}")
                        room_images.append((pair_id, im0, im1, imc))
                        views = make_views(pose_end)
                        for idx_m, (tgt, trn, frms) in enumerate([(ta, turn_a, [0]), (tb, turn_b, [1])]):
                            qid = make_id(f"{pair_id}:{idx_m}:{tgt}")
                            room_inputs.append(dict(key=qid, route=pair_id, observation=dict(target=tgt, views=views, movement=movement_log, endpoint_pitch=45, calibration=cal_meta)))
                            room_truth[qid] = dict(pair=pair_id, kind="target", room=room, correct=trn, frames=frms)
                        found["target"] = True

                if not found["endpoint"]:
                    for mid_e in range(i1 + 1, ie):
                        pm = pts[mid_e]
                        _, imc_m, visc_m = snap_photo(*pm, base_yaw, 45)
                        _, _, vis_l_m = snap_photo(*pm, (base_yaw - 90) % 360, 30)
                        _, _, vis_r_m = snap_photo(*pm, (base_yaw + 90) % 360, 30)
                        for f_idx, cand_vis in [(1, vis1), (0, vis0)]:
                            other_vis = vis0 if f_idx == 1 else vis1
                            for tgt in cand_vis:
                                if tgt in other_vis or tgt in visc or tgt in visc_m:
                                    continue
                                t1 = "left" if (tgt in vis_l_m and tgt not in vis_r_m) else ("right" if (tgt in vis_r_m and tgt not in vis_l_m) else None)
                                t2 = "left" if (tgt in vis_left and tgt not in vis_right) else ("right" if (tgt in vis_right and tgt not in vis_left) else None)
                                if t1 and t2 and t1 != t2:
                                    pair_id = make_id(f"{room}:endpoint:{base_yaw}:{mid_e}:{ie}:{tgt}")
                                    pose_m = dict(x=pm[0], z=pm[2], yaw=base_yaw, pitch=45)
                                    for tag, pend, im_end, trn in [("a", pose_m, imc_m, t1), ("b", pose_end, imc, t2)]:
                                        qid = make_id(f"{pair_id}:{tag}")
                                        room_images.append((qid, im0, im1, im_end))
                                        room_inputs.append(dict(key=qid, route=qid, observation=dict(target=tgt, views=make_views(pend), movement=movement_log, endpoint_pitch=45, calibration=cal_meta)))
                                        room_truth[qid] = dict(pair=pair_id, kind="endpoint", room=room, correct=trn, frames=[f_idx])
                                    found["endpoint"] = True
                                    break
                            if found["endpoint"]:
                                break
                        if found["endpoint"]:
                            break

                if not found["reliability"]:
                    e0_same, im0_same, vis0_s = snap_photo(*p0, (base_yaw + 90) % 360, 30)
                    shared = [c for c in vis0_s if c in vis1 and c not in visc]
                    for tgt in shared:
                        trn = "left" if (tgt in vis_left and tgt not in vis_right) else ("right" if (tgt in vis_right and tgt not in vis_left) else None)
                        if not trn:
                            continue
                        pair_id = make_id(f"{room}:reliability:{base_yaw}:{i0}:{i1}:{ie}:{tgt}")
                        pose0_s = dict(x=p0[0], z=p0[2], yaw=(base_yaw + 90) % 360, pitch=30, step=2 + i0 * 3)
                        views_s = []
                        for pv in (pose0_s, pose1):
                            h, rm, fm = pose_relative_to_end(pv, pose_end)
                            views_s.append(dict(step=pv["step"], heading=h, pitch=pv["pitch"], right_of_end_m=rm, forward_of_end_m=fm))
                        arr_occ = np.array(im0_same).copy()
                        arr_occ[128:, :, :] = 80
                        im0_occ = Image.fromarray(arr_occ)
                        for tag, img_first, frms in [("clean", im0_same, [0, 1]), ("occluded", im0_occ, [1])]:
                            qid = make_id(f"{pair_id}:{tag}")
                            room_images.append((qid, img_first, im1, imc))
                            room_inputs.append(dict(key=qid, route=qid, observation=dict(target=tgt, views=views_s, movement=movement_log, endpoint_pitch=45, calibration=cal_meta)))
                            room_truth[qid] = dict(pair=pair_id, kind="reliability", room=room, correct=trn, frames=frms)
                        found["reliability"] = True
                        break

        print(f"[collect] {room}: {found} (accepted={len(accepted_rooms)}/{args.target_rooms})", flush=True)
        if all(found.values()):
            for rid, i0m, i1m, icm in room_images:
                save_route_images(rid, i0m, i1m, icm)
            inputs.extend(room_inputs)
            truth.update(room_truth)
            accepted_rooms.append(room)

    ctrl.stop()
    assert len(accepted_rooms) == args.target_rooms and args.target_rooms % 4 == 0, f"Only collected {len(accepted_rooms)} rooms"
    k = args.target_rooms // 4
    # Interleave accepted rooms across the 4 phases so room types stay balanced
    split_obj = {
        "learn": accepted_rooms[0::4],
        "calibrate": accepted_rooms[1::4],
        "adapt": accepted_rooms[2::4],
        "holdout": accepted_rooms[3::4],
    }
    (out / "split.json").write_text(json.dumps(split_obj, indent=2))
    (out / "inputs.json").write_text(json.dumps(inputs, indent=1))
    (out / "truth.json").write_text(json.dumps(truth, indent=1))
    print(f"[collect] Done! Wrote {len(inputs)} questions ({len(inputs)//2} pairs) across {len(accepted_rooms)} rooms to {out}")


def extract_features(args):
    """Exact frozen Qwen2.5-VL-7B + CLIP feature extractor supporting dual-5090 sharding."""
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoProcessor, CLIPModel, Qwen2_5_VLForConditionalGeneration

    src = args.dataset_dir
    data = json.loads((src / "inputs.json").read_text())
    proc = AutoProcessor.from_pretrained(args.vlm_model, local_files_only=args.local_only)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.vlm_model,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        local_files_only=args.local_only,
    ).eval()
    cp = AutoProcessor.from_pretrained(args.clip_model, local_files_only=args.local_only)
    clip = CLIPModel.from_pretrained(args.clip_model, local_files_only=args.local_only).eval()
    torch.set_num_threads(4)

    out = src / "features"
    out.mkdir(exist_ok=True)
    for row in data[args.shard :: args.shards]:
        p = out / f"{row['key']}.json"
        if p.exists():
            continue
        start = time.monotonic()
        files = [src / "rgb" / row["route"] / f"{n}.png" for n in ("old0", "old1", "current")]
        ims = [Image.open(f).convert("RGB") for f in files]
        obs = row["observation"]
        word = obs["target"]

        def batch(parts, photos):
            prompt = proc.apply_chat_template([dict(role="user", content=parts)], tokenize=False, add_generation_prompt=True)
            return proc(text=[prompt], images=photos, return_tensors="pt").to("cuda:0")

        def binary(parts, photos, options):
            b = batch(parts, photos)
            ids = [proc.tokenizer.encode(t, add_special_tokens=False) for t in options]
            assert all(len(i) == 1 for i in ids)
            return model(**b, use_cache=False, logits_to_keep=1).logits[0, -1, [i[0] for i in ids]].float().tolist()

        pair = [dict(type="text", text="Photographs from a home. First old photo:"), dict(type="image"), dict(type="text", text="Second old photo:"), dict(type="image")]
        with torch.inference_mode():
            v = clip.get_image_features(**cp(images=ims[:2], return_tensors="pt"))
            t = clip.get_text_features(**cp(text="a photo of a " + word, return_tensors="pt"))
            match = (torch.nn.functional.normalize(v, dim=-1) @ torch.nn.functional.normalize(t, dim=-1)[0]).tolist()
            identify = binary(pair + [dict(type="text", text=f"Which photograph actually shows the {word}? Answer first or second.")], ims[:2], ["first", "second"])
            direct = binary(
                pair
                + [
                    dict(type="text", text="Endpoint facing forward:"),
                    dict(type="image"),
                    dict(
                        type="text",
                        text=f"Old camera poses relative to the endpoint: {json.dumps(obs['views'])}; movement: {obs['movement']}. "
                        f"Final camera pitch down in degrees: {obs.get('endpoint_pitch', 0)}. Which 90 degree turn reveals the {word}? Answer left or right.",
                    ),
                ],
                ims,
                ["left", "right"],
            )
            parts = pair + [
                dict(
                    type="text",
                    text=f"Find the {word} in the old photographs. In which single photo is it most clearly visible? "
                    "Give a point at the bottom center of the visible object, just inside its lower boundary, x and y as percentages 0 to 100 from top-left. "
                    "Estimate horizontal distance from that camera to the object in metres. "
                    "Answer only one JSON object with numeric fields frame (1 or 2), x, y, meters.",
                )
            ]
            b = batch(parts, ims[:2])
            n = b.input_ids.shape[1]
            gen = model.generate(**b, max_new_tokens=94, do_sample=False)
            raw = proc.tokenizer.decode(gen[0, n:], skip_special_tokens=True)

        ranges = [0.0, 0.0]
        point = None
        try:
            d = json.loads(re.search(r"\{[^{}]*\}", raw)[0])
            i = int(d["frame"]) - 1
            x = float(d["x"])
            y = float(d["y"])
            m = float(d["meters"])
            if i in (0, 1) and 0 <= x <= 100 and 0 <= y <= 100 and 0 < m <= 15:
                ranges[i] = m
                point = [i, x, y]
        except Exception:
            pass

        rgb = [np.asarray(im.resize((24, 24), Image.Resampling.BILINEAR)).tolist() for im in ims]
        coords = [None, None]
        if point is not None:
            coords[point[0]] = [point[1] / 100.0, point[2] / 100.0]
        result = dict(
            key=row["key"],
            observation=dict(**obs, rgb=rgb),
            visual=dict(match=match, identify=identify, direct=direct, locate=ranges, point=coords),
            point=point,
            raw=raw,
            images=[sha_bytes(f.read_bytes()) for f in files],
            seconds=time.monotonic() - start,
        )
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, separators=(",", ":")))
        tmp.replace(p)
        print(f"[shard {args.shard}/{args.shards}] {row['key']} ({result['seconds']:.2f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Collect AI2-THOR no-shortcut v2 dataset and extract frozen VLM/CLIP features.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c1 = sub.add_parser("collect", help="Collect paired routes in AI2-THOR 5.0.")
    c1.add_argument("--dataset-dir", type=Path, default=EXP5 / "dataset" / "noshortcut_v2")
    c1.add_argument("--target-rooms", type=int, default=16, help="Number of complete rooms to collect (must be multiple of 4).")

    c2 = sub.add_parser("features", help="Extract frozen Qwen2.5-VL-7B + CLIP features (supports 2x 5090 sharding).")
    c2.add_argument("--dataset-dir", type=Path, default=EXP5 / "dataset" / "noshortcut_v2")
    c2.add_argument("--vlm-model", default=str(REPO / "models" / "qwen-vl"), help="Path or HF id for Qwen2.5-VL-7B-Instruct.")
    c2.add_argument("--clip-model", default=str(REPO / "models" / "clip"), help="Path or HF id for CLIP model.")
    c2.add_argument("--shard", type=int, default=0)
    c2.add_argument("--shards", type=int, default=1)
    c2.add_argument("--local-only", action="store_true")

    args = ap.parse_args()
    if args.cmd == "collect":
        collect_dataset(args)
    else:
        extract_features(args)


if __name__ == "__main__":
    main()
