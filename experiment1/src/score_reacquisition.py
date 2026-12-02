"""Run input-matched two-way action probes on fixed RGB. The scorer holds the answer."""
import argparse
import csv
import json
import time
from pathlib import Path

import torch
from PIL import Image
from nav_worker import Navigator


@torch.inference_mode()
def predict(nav, target, views, pixels):
    content=[{"type":"text","text":f"The robot previously looked around for a {target}. "
             "It is now facing forward. Turn LEFT or RIGHT once (90 degrees) to see the object again. "
             "Each historical camera heading is recorded relative to the current heading. "
             "Inspect what object each image actually shows."}]
    for j,v in enumerate(views):
        heading={0:"forward",90:"right",-90:"left"}[v["relative_yaw"]]
        kind="Current" if j==len(views)-1 else "Past"
        content.extend([{"type":"text","text":f"{kind} photograph at step {v['step']}, looking {heading}, camera pitch {v['pitch']}."},
                        {"type":"image"}])
    content.append({"type":"text","text":"Which way should you turn to see the requested object? Answer with one word: left or right."})
    prompt=nav.processor.apply_chat_template([{"role":"user","content":content}],tokenize=False,add_generation_prompt=True)
    batch=nav.processor(text=[prompt],images=pixels,return_tensors="pt").to("cuda")
    ids=[nav.processor.tokenizer.encode(word,add_special_tokens=False) for word in ("left","right")]
    assert all(len(x)==1 for x in ids)
    logits=nav.model(**batch,use_cache=False,logits_to_keep=1).logits[0,-1,[x[0] for x in ids]].float().tolist()
    return ("left","right")[logits[1]>logits[0]],logits,prompt


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--shard",type=int,choices=[0,1],required=True)
    args=p.parse_args()
    torch.set_num_threads(2)
    nav=Navigator()
    files=sorted(args.root.glob("*/case.json"))
    if not files: raise RuntimeError("No constructed rooms")
    with args.output.open("x") as out:
        for file in files[args.shard::2]:
            data=json.loads(file.read_text())
            pictures={}
            for case in data["cases"]:
                rgb=[]
                views=[]
                for t,view in enumerate(case["views"]):
                    name=view["rgb"]
                    if name not in pictures:
                        with Image.open(file.parent/name) as f: pictures[name]=f.convert("RGB")
                    rgb.append(pictures[name])
                    views.append(dict(step=t,relative_yaw=view["relative_yaw"],pitch=view["pitch"]))
                now=len(rgb)-1
                # Candidate methods below see only the instruction, RGB and public motion labels.
                with torch.inference_mode():
                    query=nav.clip_processor(text="a photo of a "+data["target"],return_tensors="pt")
                    q=torch.nn.functional.normalize(nav.clip.get_text_features(**query),dim=-1)[0]
                    feats=[nav.encode_frame(im) for im in rgb[:-1]]
                    similarities=[float(f@q) for f in feats]
                    primary=max(range(now),key=similarities.__getitem__)
                    others=sorted((i for i in range(now) if i!=primary),reverse=True)
                    second=next((i for i in others if float(feats[i]@feats[primary])<0.95),
                                min(others,key=lambda i:float(feats[i]@feats[primary])))
                sides=sorted(next(i for i,v in enumerate(views) if v["relative_yaw"]==d and v["pitch"]==0)
                             for d in (-90,90))
                oracle=case["oracle"]
                conditions=dict(current=[],recent=[now-2,now-1],clip=sorted([primary,second]),
                                both_sides=sides,oracle=oracle,swapped=oracle)
                for group,indices in conditions.items():
                    pixel_order=list(reversed(indices)) if group=="swapped" else indices
                    start=time.monotonic()
                    pred,logits,prompt=predict(nav,data["target"],[views[i] for i in [*indices,now]],
                                               [rgb[i] for i in [*pixel_order,now]])
                    row=dict(scene=data["scene"],group=group,correct_turn=case["label"],predicted=pred,
                             correct=pred==case["label"],indices=indices,pixel_order=pixel_order,
                             logits=logits,seconds=time.monotonic()-start,prompt=prompt)
                    out.write(json.dumps(row)+"\n");out.flush()


if __name__=="__main__":
    main()
