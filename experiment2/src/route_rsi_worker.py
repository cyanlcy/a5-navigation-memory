"""Offline workers for public primitives, one-call AI proposals, and clean deterministic candidate evaluation."""
import argparse
import json
import os
import time
from pathlib import Path
from route_rsi_methods import CONFIGS,GUIDE,decision

def features(src,out,shard):
    import torch
    from PIL import Image
    from transformers import AutoProcessor,CLIPModel
    from nav_worker import ENC
    from diagnose_route_bias import load,ask
    proc,model=load()
    cp=AutoProcessor.from_pretrained(ENC,local_files_only=True);clip=CLIPModel.from_pretrained(ENC,local_files_only=True).eval()
    data=json.loads((src/'inputs.json').read_text())
    with (out/'rows.jsonl').open('x') as f,torch.inference_mode():
        for row in data[shard::2]:
            start=time.monotonic()
            ims=[Image.open(src/row['route']/f'{name}.png').convert('RGB') for name in ('old0','old1','current')]
            vi=clip.get_image_features(**cp(images=ims[:2],return_tensors='pt'));tx=clip.get_text_features(**cp(text='a photo of a '+row['target'],return_tensors='pt'))
            row['clip']=(torch.nn.functional.normalize(vi,dim=-1)@torch.nn.functional.normalize(tx,dim=-1)[0]).tolist()
            for name in ('direct','identify','locate'):
                txt=lambda t:dict(type='text',text=t)
                content=[txt(f"After walking in a room you are asked to find the {row['target']}.")]
                for j,v in enumerate(row['views']):
                    d='right' if v['heading']>0 else 'left'
                    content.extend([txt(f"Old photo {j+1}, step {v['step']}, looking {d}, camera pitch {v['pitch']} degrees. "
                       f"Relative to the endpoint its camera was {v['right_of_end_m']:+.1f} m right and {v['forward_of_end_m']:+.1f} m forward."),dict(type='image')])
                if name=='direct':
                    content.extend([txt(f"Motion trace (action, repeats): {row['movement']}. Endpoint facing forward:"),dict(type='image'),
                           txt("Which 90-degree turn from here reveals the requested object? Answer with one word: left or right.")])
                    ans=ask(proc,model,content,ims,['left','right'])
                else:
                    wording="Which old photo shows the requested object?" if name=='identify' else "Compare the object's visual appearance in both photos. In which photo can you see the actual object?"
                    content.append(txt(wording+" Answer with one word: first or second."))
                    ans=ask(proc,model,content,ims[:2],['first','second'])
                row[name]=ans
            row['feature_seconds']=time.monotonic()-start
            f.write(json.dumps(row)+'\n');f.flush()

def propose(src,out,seed):
    import torch
    from diagnose_route_bias import load
    proc,model=load()
    prompt=("You are the AI researcher improving a frozen robot controller. Your budget is one proposal. "
            "Robot inspects two places then turns once from its endpoint. Aim to generalize across rooms. "
            "Start method A. Output the letter of a complete decision configuration followed by an explanation of the error it should fix. "
            +GUIDE+" Configurations: "+' '.join(f'{k}={a}/{b}' for k,(a,b) in CONFIGS.items())+
            "\nDevelopment evidence:\n"+(src/'context.txt').read_text())
    formatted=proc.apply_chat_template([dict(role='user',content=[dict(type='text',text=prompt)])],tokenize=False,add_generation_prompt=True)
    batch=proc.tokenizer(formatted,return_tensors='pt').to('cuda:0')
    n=batch.input_ids.shape[1]; assert n<=2400,n
    ids=[proc.tokenizer.encode(k,add_special_tokens=False) for k in CONFIGS]
    assert all(len(i)==1 for i in ids)
    vocab=None
    # At the first sampling step constrain the answer to the declared configuration alphabet.
    from transformers import LogitsProcessor
    class Choice(LogitsProcessor):
        def __call__(self,input_ids,scores):
            if input_ids.shape[-1]==n:
                keep=[i[0] for i in ids]; result=torch.full_like(scores,-float('inf'));result[:,keep]=scores[:,keep];return result
            return scores
    torch.manual_seed(seed)
    start=time.monotonic()
    with torch.inference_mode(): generated=model.generate(**batch,do_sample=True,temperature=.85,top_p=.98,
          logits_processor=[Choice()],max_new_tokens=72)
    new=generated[0,n:]; choice=list(CONFIGS)[[i[0] for i in ids].index(new[0].item())]
    (out/'proposal.json').write_text(json.dumps(dict(method=choice,seed=seed,prompt=prompt,
        output=proc.tokenizer.decode(new,skip_special_tokens=True),input_tokens=n,output_tokens=len(new),seconds=time.monotonic()-start),indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument('mode');p.add_argument('src',type=Path);p.add_argument('out',type=Path);p.add_argument('arg')
    a=p.parse_args()
    if a.mode=='features':return features(a.src,a.out,int(a.arg))
    if a.mode=='propose':return propose(a.src,a.out,int(a.arg))
    assert a.mode=='score'
    with (a.out/'predictions.jsonl').open('x') as f:
        for line in (a.src/'features.jsonl').read_text().splitlines():
            row=json.loads(line)
            f.write(json.dumps(dict(key=row['key'],method=a.arg,**decision(row,a.arg)))+'\n')
if __name__=='__main__':main()
