"""A small correctness test before launching concurrent routing experiments."""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from mcq import Question,prompt
from router_modules import RoutedOuro
from router_study import answer_loss,tensor_batch
from run_mask_study import DOMAINS,load_config,model_from


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot",type=Path,required=True)
    p.add_argument("--study",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.28,0)
    cfg,base,model_dir,encode=load_config(args.snapshot)
    torch.manual_seed(2026)
    model=model_from(model_dir)
    qs=[("medqa:smoke",Question("Which organ pumps blood?",("Heart","Lung","Skin"),"A")),
        ("aqua:smoke",Question("What is 2+2?",("3","4","5"),"B")),
        ("arc:smoke",Question("Which substance freezes at 0 degrees Celsius?",("Water","Gold","Iron"),"A"))]
    batch=[(i,q,encode(prompt(q))) for i,q in qs]
    letters=torch.tensor(base["letter_ids"],device="cuda")
    ids,mask,lengths,gold,domain=tensor_batch(batch,letters)
    with torch.no_grad():
        reference=answer_loss(model,ids,mask,lengths,gold)
    ctrl=RoutedOuro(model,cfg,DOMAINS)
    ctrl.set_mask("0000","1"*24)
    with torch.no_grad():
        torch.testing.assert_close(answer_loss(model,ids,mask,lengths,gold),reference,rtol=0,atol=0)
    ctrl.set_mask("1111","1"*24)
    model.train()
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=2e-4)
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        ctrl.set_batch_gates(torch.tensor([[2.,0.,2.,0.],[0.,2.,0.,2.],[2.,2.,0.,0.]],device="cuda"))
        loss=answer_loss(model,ids,mask,lengths,gold).mean()+0.2*F.cross_entropy(ctrl.last_logits,domain)
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum().item()>0 for p in ctrl.router.parameters())
        assert any(p.grad is not None and p.grad.abs().sum().item()>0 for p in ctrl.expert_parameters())
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        opt.step()
        print("JOINT step",step,float(loss.detach()),ctrl.last_selected.tolist(),flush=True)
    for i,d in enumerate(DOMAINS):
        path=args.study/"training"/f"pilot-{d}-dropout"
        done=json.load(open(path/"complete.json"))
        ctrl.load_expert(i,load_file(str(path/done["final"]),device="cpu"))
    ctrl.freeze_experts()
    opt.zero_grad(set_to_none=True)
    model.eval()
    ctrl.set_mask("1111","1"*24)
    with torch.no_grad():
        losses=[]
        for i in range(3):
            ctrl.force_expert(i)
            losses.append(answer_loss(model,ids,mask,lengths,gold))
        loss_matrix=torch.stack(losses,dim=1)
        target=F.softmax(-loss_matrix/.5,dim=1)
    ctrl.force_expert(None)
    features=ctrl.features(ids,mask)
    router_opt=torch.optim.AdamW(ctrl.router.parameters(),lr=3e-4)
    router_opt.zero_grad(set_to_none=True)
    soft_ce=-(target*F.log_softmax(ctrl.router(features),dim=1)).sum(dim=1).mean()
    soft_ce.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item()>0 for p in ctrl.router.parameters())
    assert all(p.grad is None for p in ctrl.expert_parameters())
    router_opt.step()
    print("FROZEN",float(soft_ce.detach()),"teacher nll",loss_matrix.tolist(),flush=True)
    assert torch.isfinite(loss_matrix).all()
    with torch.inference_mode():
        ctrl.set_mask("1111","1"*24)
        routed=answer_loss(model,ids,mask,lengths,gold)
        choices=ctrl.last_selected.clone()
        selected=loss_matrix[torch.arange(len(ids),device="cuda"),choices]
        torch.testing.assert_close(routed,selected,rtol=0,atol=.10)
    print("PASS: base identity, joint expert/router gradients, frozen router-only gradients, routed/forced losses",flush=True)


if __name__=="__main__":
    main()
