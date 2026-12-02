"""Budget-matched outer loop. Only the scorer joins predictions to private labels."""
import argparse
import csv
import json
import os
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
INITIAL=("On pilot rooms current-only got 9/22, recent 10/22, CLIP relevance plus diverse frame 10/22, "
         "fixed opposite horizontal views 13/22. Useful older visual evidence can change the action. "
         "Baseline often predicts right. Starting incumbent uses relevance and angular coverage equally (recipe C).")


def namespace(mode,source,output,arg):
    output.mkdir(parents=True,exist_ok=True)
    command=['unshare','--user','--map-root-user','--mount','--net','bash','scripts/isolated_reacquisition.sh',
             mode,str(source.resolve()),str(output.resolve()),str(arg)]
    with (output/(mode+'.log')).open('a') as log:
        subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)


def score(asset,output,method):
    preds=output/'predictions.jsonl'
    if not preds.exists():namespace('score',asset,output,method)
    guesses=[json.loads(x) for x in preds.read_text().splitlines()]
    truth={x['key']:x for x in json.loads((asset/'labels.json').read_text())}
    assert len(guesses)==len(truth)==len({x['key'] for x in guesses})
    by_room={}; errors=[]; n=0; per_side=dict(left=0,right=0)
    for row in guesses:
        tar=truth[row['key']]
        assert row['method']==method and row['prediction'] in per_side
        hit=row['prediction']==tar['label'];n+=hit;per_side[tar['label']]+=hit
        by_room.setdefault(tar['room'],[]).append(hit)
        if not hit and len(errors)<2:
            errors.append(dict(expected=tar['label'],predicted=row['prediction'],indices=row['indices']))
    return dict(method=method,correct=n,total=len(guesses),pairs=sum(all(x) for x in by_room.values()),
                by_side=per_side,examples=errors)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('assets',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--arm',choices=['D','E'],required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--rounds',type=int,required=True)
    args=p.parse_args()
    hist=[];output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    for r in range(args.rounds):
        folder=output/f'r{r+1}'
        context=INITIAL
        if args.arm=='E' and hist:
            best=max(hist,key=lambda x:(x['correct'],x['pairs']))
            context+='\nCurrent best is '+best['method']+'. Earlier attempts and sampled errors:\n'
            context+='\n'.join(json.dumps(h,separators=(',',':')) for h in hist)
        inp=folder/'input';inp.mkdir(parents=True,exist_ok=True)
        (inp/'context.txt').write_text(context)
        proposal_dir=folder/'proposal'
        prop=proposal_dir/'proposal.json'
        if not prop.is_file():namespace('propose',inp,proposal_dir,args.seed*100+r)
        recipe=json.loads(prop.read_text())['method']
        result=score(args.assets,folder/'evaluation',recipe)
        (folder/'result.json').write_text(json.dumps(result,indent=2))
        hist.append(result)
    best=max(range(len(hist)),key=lambda i:(hist[i]['correct'],hist[i]['pairs']))
    (output/'winner.json').write_text(json.dumps(dict(arm=args.arm,seed=args.seed,
                                          round=best+1,results=hist[best]),indent=2))


if __name__=='__main__':main()
