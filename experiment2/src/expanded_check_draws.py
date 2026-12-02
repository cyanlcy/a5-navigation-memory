"""Replay all stochastic configuration choices from saved scores with the original torch RNG."""
import json
import torch
from expanded_run import BASE,SEEDS,CONFIGS,read,output
def main():
    checked=0
    for a in ('D','E'):
        for i in range(1,13):
            path=BASE/'search'/a/f'r{i:02d}'/'proposal'
            rows=read(output(path,'proposals.json'))
            for s,r in zip(SEEDS,rows):
                assert r['random_seed']==s*100+i and r['seed']==s
                logits=torch.tensor(r['choice_logits'],dtype=torch.float32)
                probs=(logits/.85).softmax(0)
                values,order=probs.sort(descending=True)
                probs[order[values.cumsum(0)-values>=.98]]=0
                rng=torch.Generator(device='cpu').manual_seed(s*100+i)
                actual=list(CONFIGS)[int(torch.multinomial(probs,1,generator=rng))]
                assert r['method']==actual
                checked+=1
    assert checked==120
    (BASE/'choice_replay.json').write_text(json.dumps(dict(reproduced=checked,torch_version=torch.__version__,seed_rule='100*seed+round'),indent=2))
    print(checked)
if __name__=='__main__':main()
