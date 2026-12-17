"""Small GPU check of pass/layer masking and adapter gradient routing."""
import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from evaluate import snapshot
from loop_masks import GateController
from train_lora import attach


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot",type=Path,required=True)
    args=parser.parse_args()
    base=json.loads(Path("baseline.json").read_text())
    cfg=json.loads(Path("lora.json").read_text())
    path=snapshot(base,args.snapshot)
    tok=Tokenizer.from_file(str(path/"tokenizer.json"))
    ids=torch.tensor([tok.encode("Question: What is 2+2?\nA. 3\nB. 4\nC. 5\nAnswer:",
                                 add_special_tokens=False).ids]*2,device="cuda")
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    model=AutoModelForCausalLM.from_pretrained(str(path),local_files_only=True,
                trust_remote_code=True,dtype=torch.bfloat16,attn_implementation="sdpa",use_safetensors=True).to("cuda").eval()
    def forward():
        _,states,_=model.model(input_ids=ids,use_cache=False)
        return torch.stack([model.lm_head(s[:,-1])[:,base["letter_ids"]] for s in states],dim=1).float()
    with torch.no_grad():
        reference=forward()
    params=attach(model,cfg)
    with torch.no_grad():
        for name,p in params.items():
            if name.endswith(".up"):
                p.normal_(0,0.003)
        original_adapter=forward()
    controller=GateController(model)
    with torch.no_grad():
        controller.set_mask("1111","1"*24)
        controller.trace=[]
        torch.testing.assert_close(forward(),original_adapter,rtol=0,atol=0)
        assert controller.trace==[(loop,layer) for loop in range(4) for layer in range(24)]
        controller.trace=None
        controller.set_mask("0000","1"*24)
        torch.testing.assert_close(forward(),reference,rtol=0,atol=0)
        controller.set_mask("1111","1"*8+"0"*16)
        first=forward()
        controller.set_mask("1111","0"*16+"1"*8)
        last=forward()
        assert not torch.equal(first,last)
        mask=torch.zeros(2,4,24,device="cuda")
        mask[0,:,:8]=1
        mask[1,:,16:]=1
        controller.set_batch(mask)
        batched=forward()
        torch.testing.assert_close(batched[0],first[0],rtol=0,atol=0.125)
        torch.testing.assert_close(batched[1],last[1],rtol=0,atol=0.125)
    controller.set_mask("1100","1"*8+"0"*16)
    logits=forward()
    logits.square().mean().backward()
    active, inactive=0,0
    for name,p in params.items():
        layer=int(name.split(".")[2])
        if layer<8:
            active+=int(p.grad is not None and p.grad.abs().sum().item()>0)
        else:
            inactive+=int(p.grad is not None and p.grad.abs().sum().item()>0)
    assert active>0 and inactive==0,(active,inactive)
    print("PASS: 96 ordered layer calls, base/all-on identity, layer thirds, per-example masks, gradients",flush=True)


if __name__=="__main__":
    main()
