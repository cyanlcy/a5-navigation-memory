"""A frozen local model proposes an allowed selector and a testable prediction."""
import argparse
import json
import time
from pathlib import Path

import torch
from nav_worker import Navigator
from reacquisition_methods import RECIPES


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("context",type=Path);p.add_argument("output",type=Path);p.add_argument("--seed",type=int,required=True)
    args=p.parse_args();torch.set_num_threads(2);torch.manual_seed(args.seed)
    nav=Navigator();enc=nav.processor.tokenizer
    context=args.context.read_text()
    descriptions=" ".join(f"{k}={list(v)}" for k,v in RECIPES.items())
    prompt=("You design a memory selector for a frozen visual robot that must turn back to an object it saw. "
            "It sees at most two old images and the current view. Choose one recipe to maximize correct turns. "
            "Each recipe scores a pair with 5 weights: normalized text-to-image relevance, angular coverage, "
            "CLIP visual distance, preference for level pitch (negative favors tilted views), recency. "
            "Earlier indices break ties. Recipes: "+descriptions+"\nEvidence available:\n"+context+
            "\nGive one specific failure hypothesis and a prediction for the proposed change, in at most 45 words.")
    def tokens(text):
        s=nav.processor.apply_chat_template([{'role':'user','content':[{'type':'text','text':text}]}],
                    tokenize=False,add_generation_prompt=True)
        return enc(s,return_tensors='pt').to('cuda')
    start=time.monotonic()
    b=tokens(prompt)
    generated=nav.model.generate(**b,do_sample=True,temperature=.85,top_p=.95,max_new_tokens=72)
    rest=generated[0,b.input_ids.shape[1]:]
    rationale=enc.decode(rest,skip_special_tokens=True).strip()
    second=prompt+"\nProposed change: "+rationale+"\nPick your recipe. Output only its single capital letter."
    action=tokens(second)
    choices=list(RECIPES)
    ids=[enc.encode(k,add_special_tokens=False) for k in choices]
    assert all(len(x)==1 for x in ids)
    logits=nav.model(**action,use_cache=False,logits_to_keep=1).logits[0,-1,[x[0] for x in ids]].float()
    idx=torch.multinomial(torch.softmax(logits/.85,dim=0),1).item()
    method=choices[idx]
    row=dict(seed=args.seed,method=method,weights=RECIPES[method],rationale=rationale,
             prompt=prompt,choice_prompt=second,input_tokens=b.input_ids.shape[1]+action.input_ids.shape[1],
             output_tokens=rest.numel()+1,seconds=time.monotonic()-start)
    assert b.input_ids.shape[1]<=2000 and action.input_ids.shape[1]<=2200
    with args.output.open('x') as f:json.dump(row,f,indent=2)


if __name__=='__main__':main()
