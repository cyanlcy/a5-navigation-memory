"""Sample a constrained decision field per independent prompt, then generate its short explanation."""
import argparse,json,time
from pathlib import Path
import torch
from diagnose_route_bias import load
from route_rsi_methods import CONFIGS,GUIDE

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('src',type=Path);ap.add_argument('out',type=Path);args=ap.parse_args()
    proc,model=load()
    tok=proc.tokenizer;tok.padding_side='left'
    jobs=json.loads((args.src/'jobs.json').read_text())
    labels=list(CONFIGS);ids=[tok.encode(k,add_special_tokens=False) for k in labels]
    assert all(len(v)==1 for v in ids)
    prompts=[]
    for j in jobs:
        text=("Choose one complete controller for target reacquisition to improve on A. The route's two targets "
              "are on opposite sides at the endpoint. Give one configuration identifier in the decision field, "
              "then briefly explain the failure it addresses. "+GUIDE+"\nAllowed configurations: "+
              ' '.join(f'{k}={a}/{b}' for k,(a,b) in CONFIGS.items())+
              "\nDevelopment evidence:\n"+j['context']+"\nFill in the field and explain.\nConfiguration identifier:")
        prompts.append(proc.apply_chat_template([dict(role='user',content=[dict(type='text',text=text)])],tokenize=False,add_generation_prompt=True))
    results=[]
    for offset in range(0,len(jobs),3):
        t=time.monotonic();strings=prompts[offset:offset+3]
        b=tok(strings,return_tensors='pt',padding=True).to('cuda:0')
        lengths=b.attention_mask.sum(dim=1).tolist();assert max(lengths)<=2800,lengths
        logits=model(**b,use_cache=False,logits_to_keep=1).logits[:,-1,[v[0] for v in ids]].float().cpu()
        chosen=[]
        for j,logit in zip(jobs[offset:offset+3],logits):
            probs=torch.softmax(logit/.85,dim=0)
            values,order=probs.sort(descending=True)
            probs[order[values.cumsum(0)-values>=.98]]=0
            rng=torch.Generator(device='cpu').manual_seed(j['random_seed'])
            chosen.append(int(torch.multinomial(probs,1,generator=rng)))
        suffix=tok.encode('\nReason:',add_special_tokens=False)
        tails=torch.tensor([[ids[i][0],*suffix] for i in chosen],device='cuda:0')
        inputs=torch.cat([b.input_ids,tails],dim=1)
        mask=torch.cat([b.attention_mask,torch.ones_like(tails)],dim=1)
        outputs=model.generate(input_ids=inputs,attention_mask=mask,do_sample=False,max_new_tokens=24)
        dt=time.monotonic()-t
        for z,ix in enumerate(chosen):
            tail=outputs[z,inputs.shape[1]:].tolist()
            ends={tok.eos_token_id,tok.pad_token_id}
            used=next((i+1 for i,v in enumerate(tail) if v in ends),len(tail))
            job=jobs[offset+z]
            results.append(dict(seed=job['seed'],random_seed=job['random_seed'],method=labels[ix],prompt=strings[z],
                evidence_input_tokens=lengths[z],explanation_prefill_tokens=lengths[z]+tails.shape[1],output_tokens=1+used,
                explanation=tok.decode(tail[:used],skip_special_tokens=True),batch_seconds=dt,batch_size=len(strings),choice_logits=logits[z].tolist()))
    (args.out/'proposals.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
