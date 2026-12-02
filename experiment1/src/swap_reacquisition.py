"""Select development disagreements by fixed order and test single-frame replacements."""
import argparse
import csv
import json
from pathlib import Path

from PIL import Image
import torch
from nav_worker import Navigator
from reacquisition_methods import select
from score_reacquisition import predict

ROOT=Path(__file__).resolve().parents[1]/'retrieval'


def main():
    args=argparse.ArgumentParser()
    args.add_argument('--out',type=Path,required=True)
    out=args.parse_args().out
    out.mkdir(parents=True,exist_ok=True)
    assets=ROOT/'assets_dev'
    tasks=json.loads((assets/'inputs.json').read_text()); labels={x['key']:x for x in json.loads((assets/'labels.json').read_text())}
    winners={v['name']:v['method'] for v in json.loads((ROOT/'search/frozen_versions.json').read_text())['versions']}
    decisions=[];eligible=0;seen=set()
    for task in tasks:
        for seed in (11,29,47):
            d,e=(select(winners[f'{a}_{seed}'],task['entries'],task['visual_distance']) for a in 'DE')
            if d==e:continue
            eligible+=1
            room=labels[task['key']]['room']
            if room in seen or len(decisions)>=8:continue
            drop=next(i for i in d if i not in e);add=next(i for i in e if i not in d)
            changed=sorted((set(d)-{drop})|{add})
            decisions.append(dict(key=task['key'],room=room,seed=seed,d=d,e=e,swap=changed))
            seen.add(room)
    (out/'choices.json').write_text(json.dumps(dict(eligible_task_seed_disagreements=eligible,decisions=decisions),indent=2))
    if not decisions:return
    torch.set_num_threads(2);nav=Navigator()
    tasks={t['key']:t for t in tasks}
    with (out/'pairs.csv').open('x',newline='') as f:
        writer=None
        for c in decisions:
            t=tasks[c['key']]; entries=t['entries']; now=len(entries)
            row=dict(**c,expected=labels[c['key']]['label'])
            for label in ('d','swap'):
                ix=c[label]
                v=[dict(step=i,relative_yaw=entries[i]['yaw'],pitch=entries[i]['pitch']) for i in ix]
                v.append(dict(step=now,relative_yaw=0,pitch=0));ims=[]
                for i in [*ix,now]:
                    with Image.open(assets/t['key']/f'{i:02d}.png') as im:ims.append(im.convert('RGB'))
                pred,logits,_=predict(nav,t['target'],v,ims)
                row[label+'_action']=pred;row[label+'_logits']=logits
            if writer is None:writer=csv.DictWriter(f,fieldnames=row);writer.writeheader()
            writer.writerow(row);f.flush()


if __name__=='__main__':main()
