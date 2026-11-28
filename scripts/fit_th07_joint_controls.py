"""Compare factorized and joint movement/Focus fits on exact TH07 TRAIN replays."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from scripts.fit_th07_focus_only import write
from scripts.fit_th07_stage1_movement_head import encode
from scripts.th07_retail_bank import training_stages
from scripts.th07_retail_fragment_intake import PARENT, require, sha


ACTION_PHASE = 500
RIDGE = .03
SEED = 21770700


def extract(parent, out, banks):
    require(sha(parent) == PARENT, "The frozen original movement/Focus actor changed")
    out.mkdir()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    started = time.monotonic()
    model = torch.jit.load(str(parent), map_location="cpu").eval()
    final = list(model.camera.policy.children())[-1]
    rows = []
    for study, source, index in banks:
        for stage in training_stages(study, source, index, stage_number=1, optimizer_cap=False):
            features, parity = encode(model, stage.images, "cpu")
            with torch.inference_mode():
                logits = final(features)[:, :11].clone()
                direct = [model(frames.float() / 255)[:2]
                          for frames in torch.from_numpy(stage.images[::16]).split(128)]
                direct = torch.cat([torch.cat(heads, dim=1) for heads in direct])
            torch.testing.assert_close(logits[::16], direct, rtol=0, atol=3e-5)
            labels = torch.from_numpy(stage.actions[:, :2].copy()).long()
            rows.append(dict(author=stage.author, stage=stage.stage, encoder_error=parity, features=features,
                             logits=logits, labels=labels, ticks=torch.from_numpy(stage.native_tick.copy())))
            print(f"{stage.author} authenticated native decisions {len(labels)}", flush=True)
    require(len(rows) == 8 and len({row["author"].casefold() for row in rows}) == 8,
            "Movement/Focus fit requires eight distinct authenticated TRAIN authors")
    cache = out / "frozen-train-features.pt"
    torch.save(rows, cache)
    document = dict(role="train", parent_sha256=PARENT, source_bank_sha256=[row[2] for row in banks],
                    features_sha256=sha(cache), frozen_parameters=True, actual_train_decisions=sum(len(r["labels"]) for r in rows),
                    author_sizes={row["author"]:len(row["labels"]) for row in rows}, wall_seconds=time.monotonic()-started,
                    encoder_check_max=max(row["encoder_error"] for row in rows), torch_version=str(torch.__version__))
    write(out / "feature-provenance.json", document)
    print(json.dumps(document), flush=True)


def phase_shuffle(row):
    seed = int.from_bytes(hashlib.sha256(row["author"].encode()).digest()[:4], "little") + SEED
    rng = torch.Generator().manual_seed(seed)
    focus = row["labels"][:, 1].clone()
    bins = row["ticks"] // ACTION_PHASE
    for phase in bins.unique():
        ix = torch.where(bins == phase)[0]
        focus[ix] = focus[ix[torch.randperm(len(ix), generator=rng)]]
    return focus


def training_matrix(groups):
    x = torch.cat([r["features"] for r in groups]).double()
    base = torch.cat([r["logits"] for r in groups]).double()
    y = torch.cat([r["labels"] for r in groups])
    fake_focus = torch.cat([phase_shuffle(r) for r in groups])
    weights = torch.cat([torch.full((len(r["labels"]),), 1/len(r["labels"]),dtype=torch.float64) for r in groups])
    weights /= weights.sum()
    center = (x * weights[:, None]).sum(0)
    scale = ((x-center).square()*weights[:, None]).sum(0).sqrt().clamp_min(.05)
    return (x-center)/scale, base, y, fake_focus, weights, center, scale


def minimize(parameters, objective):
    lr = torch.optim.LBFGS(parameters, max_iter=50, line_search_fn="strong_wolfe",
                           tolerance_grad=1e-8, tolerance_change=1e-11)
    values = []

    def loss():
        lr.zero_grad()
        value = objective()
        value.backward()
        values.append(float(value.detach()))
        return value

    lr.step(loss)
    require(np.isfinite(values).all() and values[-1] <= values[0]+1e-9,
            "Nonfinite or increasing fit objective")
    return dict(closures=len(values), first=values[0], final=values[-1])


def fit_factorized(x, base, y, weights):
    coeff = torch.zeros((x.shape[1], 11),dtype=torch.float64,requires_grad=True)
    bias = torch.zeros(11,dtype=torch.float64,requires_grad=True)

    def objective():
        logits = base + x@coeff + bias
        movement = F.cross_entropy(logits[:, :9], y[:, 0], reduction="none")
        focus = F.cross_entropy(logits[:, 9:], y[:, 1], reduction="none")
        return ((movement+focus)*weights).sum()+RIDGE*coeff.square().sum()/2

    result = minimize([coeff,bias], objective)
    return dict(coeff=coeff.detach(),bias=bias.detach()), result


def focus_given_movement(move, focus_logit, relation):
    """Pin both original marginals while adding a centered conditional interaction."""
    with torch.no_grad():
        desired = focus_logit.sigmoid()
        least, greatest = -relation.max(dim=1).values, -relation.min(dim=1).values
        for _ in range(26):
            middle = (least+greatest)/2
            below = (move*(focus_logit[:, None]+relation+middle[:, None]).sigmoid()).sum(1) < desired
            least = torch.where(below,middle,least)
            greatest = torch.where(below,greatest,middle)
        offset = (least+greatest)/2
        p = (focus_logit[:, None]+relation+offset[:, None]).sigmoid()
        sensitivity = move*p*(1-p)
        slope = -sensitivity / sensitivity.sum(1,keepdim=True).clamp_min(1e-15)
    # Implicit derivative of the offset that keeps the marginal Focus rate constant.
    correction = (relation*slope).sum(1)
    return focus_logit[:, None]+relation+(offset+correction-correction.detach())[:, None]


def associate(x, coeff, bias):
    relation = x@coeff + bias
    return relation-relation.mean(1,keepdim=True)


def fit_coupling(x, logits, direction, focus, weights, state_dependent):
    basis = x if state_dependent else x[:, :0]
    coeff = torch.zeros((basis.shape[1], 9),dtype=torch.float64,requires_grad=True)
    bias = torch.zeros(9,dtype=torch.float64,requires_grad=True)
    move = logits[:, :9].softmax(1)
    focus_logit = logits[:, 10]-logits[:, 9]

    def objective():
        relation = focus_given_movement(move,focus_logit,associate(basis,coeff,bias))
        selected = relation.gather(1,direction[:, None]).flatten()
        nll = F.binary_cross_entropy_with_logits(selected,focus.double(),reduction="none")
        return (nll*weights).sum()+RIDGE*coeff.square().sum()/2

    report = minimize([coeff,bias],objective)
    return dict(coeff=coeff.detach(),bias=bias.detach()),report


def fit(groups):
    x, base, y, fake_focus, weights, center, scale = training_matrix(groups)
    factorized, diagnostics = fit_factorized(x,base,y,weights)
    logits = base+x@factorized["coeff"]+factorized["bias"]
    state, real = fit_coupling(x,logits,y[:, 0],y[:, 1],weights,True)
    shuffled, placebo = fit_coupling(x,logits,y[:, 0],fake_focus,weights,True)
    fixed, constant = fit_coupling(x,logits,y[:, 0],y[:, 1],weights,False)
    return dict(center=center,scale=scale,factorized=factorized,state=state,shuffled=shuffled,fixed=fixed), dict(
        factorized=diagnostics,state=real,shuffled=placebo,fixed=constant)


def joint(logits, interaction=None):
    move = logits[:, :9].softmax(1)
    focus_logit = logits[:, 10]-logits[:, 9]
    focus = focus_logit.sigmoid()
    if interaction is None:
        by_direction = focus[:, None].expand_as(move)
    else:
        by_direction = focus_given_movement(move,focus_logit,interaction).sigmoid()
    p = move[:, :, None]*torch.stack((1-by_direction,by_direction),dim=2)
    torch.testing.assert_close(p.sum(2),move,rtol=0,atol=2e-10)
    torch.testing.assert_close(p[:, :, 1].sum(1),focus,rtol=0,atol=5e-7)
    return p


def measure(groups, model):
    held = groups["labels"]
    old = groups["logits"].double()
    x = (groups["features"].double()-model["center"])/model["scale"]
    margins = model["factorized"]
    current = old+x@margins["coeff"]+margins["bias"]
    probability = dict(parent=joint(old),factorized=joint(current))
    for variant in ("state","shuffled","fixed"):
        value = model[variant]
        dims = value["coeff"].shape[0]
        probability[variant] = joint(current,associate(x[:, :dims],value["coeff"],value["bias"]))
    row = torch.arange(len(held))
    nll = {}
    for name,p in probability.items():
        selected = p[row,held[:, 0],held[:, 1]].clamp_min(1e-15)
        nll[name] = -selected.log()
    gain = nll["factorized"]-nll["state"]
    bins = groups["ticks"]//ACTION_PHASE
    by_clock = {str(int(b)):dict(n=int((bins==b).sum()),average_gain=float(gain[bins==b].mean()))
                for b in bins.unique()}
    by_action = {}
    for direction in range(9):
        for focus in (0,1):
            mask = (held[:, 0]==direction)&(held[:, 1]==focus)
            if mask.any():
                by_action[f"{direction}/{focus}"] = dict(n=int(mask.sum()),mean_joint_gain=float(gain[mask].mean()))
    worst_marginal_shift = max(float((probability[k].sum(dim)-probability["factorized"].sum(dim)).abs().max())
                               for k in ("state","shuffled","fixed") for dim in (1,2))
    return dict(n=len(held), joint_nll={name:float(v.mean()) for name,v in nll.items()},
                max_joint_arm_marginal_shift=worst_marginal_shift, by_500_tick_bin=by_clock,
                by_native_direction_and_focus=by_action)


def fit_study(study):
    started = time.monotonic()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    receipt = json.loads((study/"feature-provenance.json").read_bytes())
    features = study/"frozen-train-features.pt"
    require(sha(features) == receipt["features_sha256"] and receipt["role"] == "train"
            and receipt["parent_sha256"] == PARENT, "Original authenticated feature cache changed")
    rows = torch.load(features,map_location="cpu",weights_only=True)
    protocol = dict(role="train", provenance_sha256=sha(study/"feature-provenance.json"),
                    code_sha256=sha(Path(__file__)), l2=RIDGE, seed=SEED, held_role_count=0,
                    diagnostic_only=True, author_folds=len(rows),
                    control="Fit identical factorized marginals once per fold. All coupling arms preserve each input's movement and Focus marginals.",
                    state="Learn centered direction×Focus adjustment from frozen camera features.",
                    shuffled="Same state interaction and optimizer use Focus permuted within one author and 500 native tick only. Controls use the same true fitted marginals.",
                    fixed="Use true labels for the interaction, with a frame-independent fitted adjustment.",
                    decision="Support extra conditioning if the state interaction has at least .01 nats macro gain and 5/8 author wins versus factorized, exceeds shuffled by .005 nats with at least 6/8 wins, and improves on constant. Inspect within-bin and joint-action contribution separately.")
    write(study/"joint-fit-protocol.json",protocol)
    folds = {}
    for held in rows:
        model, diagnostics = fit([row for row in rows if row is not held])
        evaluated = measure(held,model)
        folds[held["author"]] = dict(**evaluated,fit=diagnostics)
        print(json.dumps({held["author"]:evaluated["joint_nll"]}),flush=True)
    comparisons = ("factorized","shuffled","fixed")
    macro = {name:float(np.mean([r["joint_nll"][name] for r in folds.values()]))
             for name in ("parent","factorized","state","shuffled","fixed")}
    gain = {name:macro[name]-macro["state"] for name in comparisons}
    wins = {name:sum(r["joint_nll"]["state"]<r["joint_nll"][name] for r in folds.values()) for name in comparisons}
    model, diagnostics = fit(rows)
    archive = study/"joint-fit-state.pt"
    torch.save(model,archive)
    report = dict(protocol=protocol, folds=folds, macro_joint_nll=macro, state_macro_gains=gain,
                  state_author_fold_wins=wins, all_train_fit=diagnostics, archive_sha256=sha(archive),
                  seconds=time.monotonic()-started,
                  passes_offline_main_thresholds=(gain["factorized"]>=.01 and wins["factorized"]>=5 and
                                                  gain["shuffled"]>.005 and wins["shuffled"]>=6 and gain["fixed"]>0))
    write(study/"joint-fit.json",report)
    print(json.dumps(dict(macro=macro,gain=gain,wins=wins,seconds=report["seconds"])),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action",required=True)
    extract_parser = modes.add_parser("extract")
    extract_parser.add_argument("parent", type=Path)
    extract_parser.add_argument("out", type=Path)
    extract_parser.add_argument("--bank", nargs=3, action="append", required=True, metavar=("STUDY", "SOURCE", "SHA256"))
    modes.add_parser("fit").add_argument("study",type=Path)
    args = parser.parse_args()
    if args.action=="extract":
        extract(args.parent,args.out,args.bank)
    else:
        fit_study(args.study)
