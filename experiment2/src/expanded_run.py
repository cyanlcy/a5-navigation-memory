"""Budget sweep with per-room sampling, score-blind locked checkpoints and cached frozen-model measurements."""
import argparse,collections,csv,hashlib,json,os,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from expanded_assets import BASE,export,read,write
from route_rsi_methods import CONFIGS,decision
from run_route_rsi import isolated,output

ROOT=BASE.parents[1]
SEEDS=(11,29,47,71,101)
BUDGETS=(1,3,6,12)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def lines(p):return [json.loads(l) for l in p.read_text().splitlines()]
def csvfile(name,rows):
    with (BASE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def lock_design():
    paths=[ROOT/'scripts'/n for n in ('expanded_build.py','expanded_build_driver.py','expanded_assets.py','expanded_run.py','expanded_choices.py','expanded_isolate.sh','route_rsi_isolate.sh','route_rsi_worker.py','route_rsi_methods.py','build_crossing_routes.py','diagnose_route_bias.py')]
    paths += [BASE/'protocol.md',BASE/'rooms.json',ROOT/'protocol/model.sha256']
    hashes={str(p.relative_to(ROOT)):digest(p) for p in paths}
    f=BASE/'design_lock.json'
    if f.exists():assert read(f)==hashes
    else:write(f,hashes)
def prepare(split):
    export(split)
    def cachecard(g):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g))
        subprocess.run([sys.executable,__file__,'cache',split,str(g)],env=env,check=True)
    with ThreadPoolExecutor(2) as pool:list(pool.map(cachecard,(0,1)))
    d=BASE/'shared'/split;d.mkdir(parents=True,exist_ok=True)
    raw=[r for g in (0,1) for r in lines(output(BASE/'primitives'/split/f'g{g}','rows.jsonl'))]
    assert len(raw)==160 and {r['key'] for r in raw}==set(read(BASE/f'{split}_truth.json'))
    (d/'features.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in sorted(raw,key=lambda x:x['key'])))
def stats(rows,truth,parent=None):
    byrel=collections.defaultdict(list);pairs=collections.defaultdict(list);allpairs=collections.defaultdict(list)
    hits={};example={};calls=0
    for r in rows:
        k=r['key'];t=truth[k];h=t['correct']==r['pred']
        allpairs[t['route']].append(h)
        if not t['primary']:continue
        hits[k]=h;calls+=r['calls'];byrel[t['relation']].append(h);pairs[t['route']].append(h)
        if not h or (parent is not None and not parent[k]):
            kind='fixed' if h else 'new_error' if parent and parent[k] else 'still_wrong'
            example.setdefault(kind,dict(truth=t['correct'],pred=r['pred'],relation=t['relation'],
                              evidence='direct' if r['chosen'] is None else 'yes' if r['chosen']==t['evidence'] else 'no'))
    assert len(hits)==120 and set(map(len,byrel.values()))=={60}
    summary=dict(correct=sum(hits.values()),same=sum(byrel['same']),cross=sum(byrel['cross']),pair=sum(len(v)==2 and all(v) for v in pairs.values()),calls=calls,
       full_correct=sum(sum(v) for v in allpairs.values()),full_pairs=sum(all(v) for v in allpairs.values()),examples=example)
    return summary,hits
def score(split,method,dest,parent=None):
    isolated('score',BASE/'shared'/split,dest,method)
    rows=lines(output(dest,'predictions.jsonl'));truth=read(BASE/f'{split}_truth.json')
    assert len(rows)==160 and {r['key'] for r in rows}==set(truth)
    s,h=stats(rows,truth,parent);write(dest/'result.json',s);return s,h
def rank(s):return (s['correct'],s['pair'],-s['calls'])
def summary(s):
    return {k:s[k] for k in ('correct','same','cross','pair','calls','examples')}
def grid():
    truth=read(BASE/'dev_truth.json');rows=lines(BASE/'shared/dev/features.jsonl');results=[]
    for m in CONFIGS:
        ss,_=stats([dict(key=r['key'],**decision(r,m)) for r in rows],truth)
        results.append(dict(method=m,**{k:v for k,v in ss.items() if k!='examples'}))
    csvfile('expanded_dev_grid.csv',results)
    return max(results,key=rank)['method']
def compact(h):
    s=h['score']
    return [h['round'],h['method'],s['correct'],s['cross'],s['same'],h['retained'],
            [[kind,x['relation'],x['truth'],x['pred'],x['evidence']] for kind,x in s['examples'].items()]]
def search(arm):
    parentdir=BASE/'search'/arm;parentdir.mkdir(parents=True,exist_ok=True)
    base,bhits=score('dev','A',parentdir/'base')
    histories={s:[] for s in SEEDS};winners={s:(0,'A',base,bhits) for s in SEEDS}
    for i in range(1,13):
        folder=parentdir/f'r{i:02d}';inp=folder/'in';inp.mkdir(parents=True,exist_ok=True)
        jobs=[]
        for s in SEEDS:
            ctx="Initial A (120 primary, half cross): "+json.dumps(summary(base),separators=(',',':'))
            if arm=='E' and i>1:
                ctx+="\nIncumbent "+winners[s][1]+". Rows=[round,proposed,total,cross,same,retained,examples(kind,relation,truth,pred,evidenceCorrect)].\n"
                ctx+='\n'.join(json.dumps(compact(h),separators=(',',':')) for h in histories[s])
            jobs.append(dict(seed=s,random_seed=s*100+i,context=ctx))
        jfile=inp/'jobs.json'
        if jfile.exists():assert read(jfile)==jobs
        else:write(jfile,jobs)
        proposal=folder/'proposal';proposal.mkdir(exist_ok=True)
        if not (proposal/'complete.json').exists():
            run=proposal/f"attempt{1+len(list(proposal.glob('attempt*')))}";run.mkdir()
            t=time.monotonic();g=(i+int(arm=='E'))%2
            import fcntl
            # Opposite arms can finish a round at different times. Serialize use of each physical card.
            with (BASE/f'gpu{g}.lock').open('a') as reservation,(run/'log').open('w') as log:
                fcntl.flock(reservation,fcntl.LOCK_EX)
                t=time.monotonic()
                subprocess.run(['unshare','--user','--map-root-user','--mount','--net','bash','scripts/expanded_isolate.sh',str(inp),str(run)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g)))
            write(proposal/'complete.json',dict(attempt=run.name,seconds=time.monotonic()-t,gpu=g))
        props=read(output(proposal,'proposals.json'));assert [p['seed'] for p in props]==list(SEEDS)
        for prop in props:
            s=prop['seed'];best_r,best_m,best,hits=winners[s]
            st,h=score('dev',prop['method'],folder/str(s),hits if arm=='E' else bhits)
            if rank(st)>rank(best):winners[s]=(i,prop['method'],st,h)
            best_r,best_m,best,_=winners[s]
            rev=dict(round=i,seed=s,method=prop['method'],score=st,retained=best_m,retained_round=best_r,best_score=best)
            histories[s].append(rev);write(folder/str(s)/'revision.json',rev)
        print(arm,i,flush=True)
    write(parentdir/'history.json',histories)
def seal():
    lock_design();checkpoints=[]
    for a in ('D','E'):
        h=read(BASE/'search'/a/'history.json')
        for s in SEEDS:
            for b in BUDGETS:
                r=h[str(s)][b-1]
                checkpoints.append(dict(arm=a,seed=s,budget=b,method=r['retained'],round=r['retained_round']))
    payload=dict(checkpoints=checkpoints,grid_winner=grid(),design=digest(BASE/'design_lock.json'),dev=digest(BASE/'shared/dev/features.jsonl'))
    path=BASE/'checkpoint_lock.json'
    if path.exists():assert read(path)==payload
    else:write(path,payload)
def test():
    lock=read(BASE/'checkpoint_lock.json')
    for m in sorted({'A','E','Y',lock['grid_winner']}|{r['method'] for r in lock['checkpoints']}):
        score('hidden',m,BASE/'test'/m)
def wait_for(p):
    while not p.exists():time.sleep(10)
def main():
    cmd=sys.argv[1]
    if cmd=='cache':
        split,g=sys.argv[2:];isolated('features',BASE/'assets'/split,BASE/'primitives'/split/f'g{g}',g)
    elif cmd=='search':search(sys.argv[2])
    elif cmd=='freeze':lock_design()
    elif cmd=='all':
        lock_design();wait_for(BASE/'dev_bank_ready.json');print('dev bank ready',flush=True)
        prepare('dev');grid();print('dev cache and sweep ready',flush=True)
        with ThreadPoolExecutor(2) as pool:list(pool.map(lambda a:subprocess.run([sys.executable,__file__,'search',a],check=True),('D','E')))
        seal();print('all budgets sealed',flush=True)
        wait_for(BASE/'hidden_bank_ready.json');prepare('hidden');test();print('test complete',flush=True)
if __name__=='__main__':main()
