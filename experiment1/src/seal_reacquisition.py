"""Check every development run and protocol hash before opening the held-out split."""
import csv
import hashlib
import json
from pathlib import Path
from reacquisition_methods import RECIPES
from search_reacquisition import score, ROOT

R=ROOT/'retrieval'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    protocol=ROOT/'protocol/freeze.json'
    freeze=json.loads(protocol.read_text())
    for name,h in freeze['files'].items():
        assert sha(ROOT/name)==h,name
    records=[]
    versions=[dict(name=g,method=g) for g in ('current','recent','clip','both_sides')]
    for seed in freeze['formal_seeds']:
        for arm in 'DE':
            run=R/'search'/f'{arm}_{seed}'
            outcomes=[]
            for i in range(1,7):
                folder=run/f'r{i}';p=folder/'proposal/proposal.json'
                proposal=json.loads(p.read_text());method=proposal['method']
                assert proposal['seed']==seed*100+i-1 and proposal['weights']==list(RECIPES[method])
                assert (folder/'evaluation/predictions.jsonl').is_file()
                result=score(R/'assets_dev',folder/'evaluation',method)
                assert result==json.loads((folder/'result.json').read_text())
                outcomes.append(result)
                records.append(dict(arm=arm,seed=seed,round=i,method=method,correct=result['correct'],
                                     total=result['total'],pairs=result['pairs'],input_tokens=proposal['input_tokens'],
                                     output_tokens=proposal['output_tokens'],hypothesis=proposal['rationale'],
                                     configuration=str(RECIPES[method]),proposal_sha256=sha(p)))
            best=max(range(6),key=lambda i:(outcomes[i]['correct'],outcomes[i]['pairs']))
            choice=json.loads((run/'winner.json').read_text())
            assert choice['round']==best+1 and choice['results']==outcomes[best]
            versions.append(dict(name=f'{arm}_{seed}',method=choice['results']['method'],round=best+1,
                                 winner_sha256=sha(run/'winner.json')))
    with (R/'search/candidates.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    publication=dict(protocol_sha256=sha(protocol),candidate_sha256=sha(R/'search/candidates.csv'),versions=versions)
    lock=R/'search/frozen_versions.json'
    if lock.exists():assert json.loads(lock.read_text())==publication
    else:lock.write_text(json.dumps(publication,indent=2)+'\n')


if __name__=='__main__':main()
