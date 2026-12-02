"""Construct a complete fixed room wave before deciding whether more rooms are necessary."""
import argparse,concurrent.futures,json,subprocess,sys,time
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiment2/expanded'
def run(split,room,layout):
    folder=BASE/'logs'/split;folder.mkdir(parents=True,exist_ok=True)
    with (folder/f'{room}_{layout}.log').open('a') as log:
        for attempt in range(3):
            ret=subprocess.run([sys.executable,'scripts/expanded_build.py',split,str(room),str(layout)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            if ret.returncode==0:return
        raise RuntimeError(f'{split} {room} layout {layout} failed')
def counts(split):
    count=Counter()
    for f in (BASE/'bank'/split).glob('*/layout*/*/case.json'):
        case=json.loads(f.read_text());count[any(q['relation']=='cross' for q in case['questions'])]+=1
    return count
def main():
    p=argparse.ArgumentParser();p.add_argument('split');p.add_argument('--workers',type=int,default=3);args=p.parse_args()
    order=json.loads((BASE/'rooms.json').read_text())[args.split]
    if args.split=='hidden':
        # Interleave the unseen kitchens/living rooms/bedrooms with previously unused bathrooms.
        mainrooms=[r for r in order if r<400];baths=[r for r in order if r>=400]
        order=[x for batch in zip(mainrooms[::2],mainrooms[1::2],baths) for x in batch]+baths[len(mainrooms)//2:]
    for layout in range(4):
        for i in range(0,len(order),12):
            batch=order[i:i+12]
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                list(pool.map(lambda room:run(args.split,room,layout),batch))
            count=counts(args.split)
            print('completed wave',args.split,layout,i,len(batch),count,flush=True)
            if count[True]>=60 and count[False]>=20:
                (BASE/f'{args.split}_bank_ready.json').write_text(json.dumps(dict(layout=layout,wave=i,rooms=batch,mixed=count[True],ordinary=count[False])))
                return
    raise RuntimeError('bank target unmet')
if __name__=='__main__':main()
