"""Read one fixed policy and a single split; generate all predictions in a fresh process."""
import argparse
import json
import time
from pathlib import Path

from PIL import Image
import torch

from nav_worker import Navigator
from reacquisition_methods import select
from score_reacquisition import predict


def main():
    p=argparse.ArgumentParser()
    p.add_argument('assets',type=Path);p.add_argument('method')
    p.add_argument('output',type=Path)
    args=p.parse_args()
    torch.set_num_threads(2);nav=Navigator()
    with args.output.open('x') as stream:
        for task in json.loads((args.assets/'inputs.json').read_text()):
            e=task['entries'];now=len(e)
            indices=select(args.method,e,task['visual_distance'])
            assert sorted(set(indices))==indices and all(0<=i<now for i in indices) and len(indices)<=2
            views=[dict(step=i,relative_yaw=e[i]['yaw'],pitch=e[i]['pitch']) for i in indices]
            views.append(dict(step=now,relative_yaw=0,pitch=0))
            images=[]
            for i in [*indices,now]:
                with Image.open(args.assets/task['key']/f'{i:02d}.png') as im: images.append(im.convert('RGB'))
            start=time.monotonic()
            answer,logits,prompt=predict(nav,task['target'],views,images)
            stream.write(json.dumps(dict(key=task['key'],method=args.method,indices=indices,
                         prediction=answer,logits=logits,seconds=time.monotonic()-start,prompt=prompt))+'\n')
            stream.flush()


if __name__=='__main__':main()
