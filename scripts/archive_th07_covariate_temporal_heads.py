"""Reproduce the registered fitted residuals from saved source-held weights and archive each fold."""
import argparse
from pathlib import Path
import numpy as np
import torch
from scripts import fit_th07_visual_history_sft as human
from scripts.fit_th07_covariate_temporal_sft import HUMAN_REG, dump, nll, trained
from scripts.th07_retail_fragment_intake import PARENT, require, sha

def run(data, study, device):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    plan = human.load(study / "protocol.json")
    reference = human.load(study / "report.json")
    require(sha(study/"protocol.json")==reference["protocol_sha256"], "Study protocol changed")
    path = data/"chained-six-game-ppo/policy/policy.ts"
    require(sha(path)==PARENT, "Frozen parent changed")
    net = torch.jit.load(str(path),map_location=device).eval()
    folder = data/"th07-dual-resolution-human-train"
    roster = human.load(folder/"qualified-train.json")
    require(sha(folder/"qualified-train.json")==plan["human_list_sha256"], "Human roster changed")
    rows = [human.intake(folder,r,HUMAN_REG,net,device) for r in roster["rows"]]
    heads, checks = {}, []
    for i, held in enumerate(rows):
        training = rows[:i]+rows[i+1:]
        fold = human.load(study/f"fold-{i+1}.json")
        with np.load(study/f"fold-{i+1}-visual-weights.npz",allow_pickle=False) as artifact:
            require(artifact["train_authors"].tolist()==[r["author"] for r in training], "Training author order changed")
            require(np.array_equal(artifact["held_human_tick"],held["t"]), "Held ticks changed")
            w = artifact["train_weights"]
            mask = artifact["held_human_top_quartile"]
        for arm in ("current","wide"):
            for mode in ("uniform","weighted"):
                label = arm+"_"+mode
                model,curve=trained(training,arm,w if mode=="weighted" else np.ones_like(w),device)
                saved = fold["arms"][label]
                subset = nll(held,model,arm,device,dict(most_agent_quartile=mask))["most_agent_quartile"]
                max_nll = max(abs(subset[k]-saved["scores"]["most_agent_quartile"][k]) for k in ("movement","focus","joint"))
                max_curve = float(np.max(np.abs(np.array(curve)-np.array(saved["curve"]))))
                require(max(max_curve,max_nll)<1e-5,"Reproduced weights disagree with frozen score")
                heads[f"fold-{i+1}/{label}"] = {k:v.detach().cpu() for k,v in model.state_dict().items()}
                checks.append(dict(author=held["author"],arm=label,max_held_nll_error=max_nll,max_logged_loss_error=max_curve))
        print("VERIFIED",i+1,held["author"],flush=True)
    target = study/"source-held-residual-heads.pt"
    torch.save(heads,target)
    summary = dict(protocol_sha256=reference["protocol_sha256"],folds=8,models=len(heads),sha256=sha(target),
                   maximum_reproduction_difference=max(max(c["max_held_nll_error"],c["max_logged_loss_error"]) for c in checks),
                   semantics="32 source-held Movement/Focus residual state_dicts. The parent is supplied separately. No actor trained on all eight authors.",checks=checks)
    dump(study/"residual-reproduction.json",summary)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("study",type=Path)
    parser.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    args=parser.parse_args()
    run(args.data,args.study,args.device)
