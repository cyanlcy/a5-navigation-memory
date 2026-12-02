"""Freeze a room-balanced, score-blind public route bank and a stratified primary question list."""
import argparse
import collections
import hashlib
import json
import re
import shutil
from itertools import groupby
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]/'experiment2/expanded'
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,indent=2))
def round_robin(items,n,room,tie,initial=None):
    counts=collections.Counter(initial or {})
    result=[]
    pool=list(items)
    for _ in range(n):
        ix=min(range(len(pool)),key=lambda i:(counts[room(pool[i])],tie(pool[i])))
        item=pool.pop(ix);result.append(item);counts[room(item)]+=1
    return result
def export(split):
    (BASE/'assets'/split).mkdir(parents=True,exist_ok=True)
    assert (BASE/f'{split}_bank_ready.json').exists()
    entries=[]
    signatures=set()
    for p in sorted((BASE/'bank'/split).glob('*/layout*/*/case.json')):
        c=read(p);views=c['views'];qs=c['questions']
        # Reject duplicates within a room, including opposite visit order at identical observation poses.
        pos=[]
        for v in views:
            a=c['actions'][v['step']]
            pos.append((round(a['position']['x'],1),round(a['position']['z'],1),round(a['yaw'])%360,round(a['pitch'])))
        end=c['actions'][-1]
        signature=(c['scene'],c['layout'],tuple(sorted(pos)),round(end['yaw'])%360,round(end['position']['x'],1),round(end['position']['z'],1))
        if signature in signatures:continue
        signatures.add(signature)
        assert {q['label'] for q in qs}=={'left','right'}
        for q in qs:
            iy=q['evidence'];ic=int(q['label']=='right')
            assert q['old_px'][iy]>=500 and q['old_px'][1-iy]==0 and not any(q['recent_px'])
            assert q['end_turn_px'][ic]>=500 and q['end_turn_px'][1-ic]==0
            assert (q['relation']=='same')==((views[iy]['heading']>0)==bool(ic))
            actual=c['turn_verification'][2*ic]
            assert abs((actual['yaw']-end['yaw']-(-90,90)[ic]+180)%360-180)<.01
        crossed=[q for q in qs if q['relation']=='cross']
        rid=sha(str(p.relative_to(BASE)))[:16]
        entries.append(dict(path=p,room=c['scene'],mixed=bool(crossed),side=crossed[0]['label'] if crossed else '',rid=rid))
    mixed=[e for e in entries if e['mixed']];ordinary=[e for e in entries if not e['mixed']]
    def room(e):return e['room']
    def tie(e):return e['rid']
    picked=[];used=collections.Counter()
    # Primary left and right cross strata are drawn without replacement and jointly maximize room coverage.
    sides=collections.Counter()
    for _ in range(60):
        best=min(mixed,key=lambda e:(sides[e['side']],used[e['room']],e['rid']))
        mixed.remove(best);picked.append(best);used[best['room']]+=1;sides[best['side']]+=1
    picked+=round_robin(ordinary,20,room,tie,used)
    public=[];truth={};manifest={}
    for e in picked:
        c=read(e['path']);rid=e['rid'];dest=BASE/'assets'/split/rid;dest.mkdir(exist_ok=True)
        for name in ('old0.png','old1.png','current.png'):shutil.copyfile(e['path'].parent/name,dest/name)
        manifest[rid]=str(e['path'].relative_to(BASE))
        for q in c['questions']:
            word=re.sub(r'(?<=[a-z])(?=[A-Z])',' ',q['target']).lower()
            key=sha(rid+' '+word)[:20]
            movement=[(a,len(list(seq))) for a,seq in groupby(s['action'] for s in c['actions'])]
            public.append(dict(key=key,route=rid,target=word,views=c['views'],movement=movement))
            truth[key]=dict(room=e['room'],route=rid,correct=q['label'],relation=q['relation'],evidence=q['evidence'],mixed=e['mixed'],primary=q['relation']=='cross')
    for mixed_flag in (True,False):
        pool=[k for k,v in truth.items() if v['relation']=='same' and v['mixed']==mixed_flag]
        seenrooms=collections.Counter(v['room'] for v in truth.values() if v['primary'])
        labels=collections.Counter();routes=collections.Counter()
        for _ in range(30):
            k=min(pool,key=lambda k:(labels[truth[k]['correct']],routes[truth[k]['route']],seenrooms[truth[k]['room']],k))
            pool.remove(k);v=truth[k];v['primary']=True
            labels[v['correct']]+=1;routes[v['route']]+=1;seenrooms[v['room']]+=1
    assert len(truth)==160 and sum(v['primary'] for v in truth.values())==120
    write(BASE/f'{split}_truth.json',truth);write(BASE/f'{split}_manifest.json',manifest)
    write(BASE/'assets'/split/'inputs.json',sorted(public,key=lambda r:r['key']))
    return len({v['room'] for v in truth.values()})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split');print('selected rooms:',export(p.parse_args().split))
