"""Merge independent same-parent PPO action layers and audit the result on real cameras."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.th07_retail_fragment_intake import HEADS, camera_rows, require, sha, table
from scripts.th08_camera_history import reconstruct
from scripts.train_th07_contact_timed_ppo import features_and_updates


HOSTS = ("accelerator", "endeavor", "momentum")


def load(path):
    return json.loads(path.read_bytes())


def head_parameters(actor):
    head = list(actor.camera.policy.children())[-1]
    parameters = [name for name, p in actor.named_parameters()
                  if p.data_ptr() in (head.weight.data_ptr(), head.bias.data_ptr())]
    require(len(parameters) == 2, "Expected exactly one shared affine output layer")
    return set(parameters)


def camera_bank(study):
    name = "th07-ordinary-contact-fast-read-extension"
    root = study / name
    plan = root / "protocol.json"
    for lane in load(plan)["lanes"]:
        folder = root / "raw" / f"{lane['seed']}-parent"
        transfer_path = folder / "source-transfer.json"
        transfer = load(transfer_path)
        require(transfer["protocol_sha256"] == sha(plan) and transfer["seed"] == lane["seed"]
                and all(sha(folder / file) == digest for file, digest in transfer["member_sha256"].items()),
                "Original shadow camera has changed")
        native, controls, applied = (table(folder / f) for f in ("native-input.csv", "controls.csv", "applied.csv"))
        with np.load(folder / "policy-trace.npz", allow_pickle=False) as trace:
            proof = camera_rows(native, controls, applied, trace)
            frames = trace["frames"]
        require(len(proof) == len(frames), "Short original shadow camera sequence")
        yield lane["seed"], torch.from_numpy(reconstruct(frames, 0, len(frames), 1)), sha(transfer_path)


def merge(study, parent, pooled_path, output, device):
    torch.set_num_threads(2)
    original = torch.jit.load(str(parent), map_location="cpu").eval()
    backbone, _ = features_and_updates(original)
    permitted = head_parameters(backbone)
    audit, models = {}, {}
    seeds = set()
    common_protocol = None
    for host in HOSTS:
        directory = study / f"th07-contact-ppo-federated-{host}"
        design = load(directory / "report.json")
        artifact = directory / "contact.ts"
        require(design["role"] == "train" and design["parent_sha256"] == sha(parent)
                and design["arms"]["contact"]["policy_sha256"] == sha(artifact)
                and design["protected"] and design["local_rollout_host"] == host, "A worker changed its shared starting point")
        shared = {k: design[k] for k in ("rosters", "epochs", "lr", "batch", "gamma_per_four_native_ticks",
                                         "lambda_per_four_native_ticks", "reward", "head_kl_caps", "bomb_spend_cost")}
        if common_protocol is None:
            common_protocol = shared
        require(common_protocol == shared, "PPO workers disagree on the update protocol")
        evidence = {row["seed"] for row in design["sources"]}
        require(not seeds.intersection(evidence), "Training originals overlap across host learners")
        seeds.update(evidence)
        model = torch.jit.load(str(artifact), map_location="cpu").eval()
        require(model.state_dict().keys() == backbone.state_dict().keys()
                and all(torch.equal(v, model.state_dict()[k])
                        for k, v in backbone.state_dict().items() if k not in permitted),
                "A worker changed the frozen features or critic")
        audit[host] = dict(originals=sorted(evidence), exact_decisions=design["original_decisions"],
                           fit_device=design["device"], artifact_sha256=sha(artifact), fit_sha256=sha(directory / "report.json"))
        models[host] = model
    total = sum(audit[host]["exact_decisions"] for host in HOSTS)
    weights = {host: audit[host]["exact_decisions"] / total for host in HOSTS}
    output.mkdir(exist_ok=False)
    assembled = torch.jit.load(str(study / f"th07-contact-ppo-federated-{HOSTS[0]}" / "contact.ts")).eval()
    with torch.no_grad():
        for name, parameter in assembled.named_parameters():
            if name in permitted:
                parameter.copy_(sum(model.state_dict()[name].double() * weights[host] for host, model in models.items()))
    exported = output / "contact.ts"
    assembled.save(str(exported))
    assembled = torch.jit.load(str(exported), map_location=device).eval()
    pooled_report = load(pooled_path.with_name("report.json"))
    require(pooled_report["parent_sha256"] == sha(parent)
            and pooled_report["arms"]["contact"]["policy_sha256"] == sha(pooled_path)
            and pooled_report["original_decisions"] == total, "Pooled comparison uses a different original roster")
    pooled = torch.jit.load(str(pooled_path), map_location=device).eval()
    original = original.to(device)
    models = {name: model.to(device) for name, model in models.items()}
    reports = []
    count = 0
    max_logit = 0.
    merged_to_pooled, merged_to_base = np.zeros(4), np.zeros(4)
    with torch.inference_mode():
        for seed, frames, tape in camera_bank(study):
            for batch in frames.split(64):
                x = batch.to(device).float() / 255.
                h = assembled(x)
                result, source = pooled(x), original(x)
                branch = {name: actor(x) for name, actor in models.items()}
                for j, width in enumerate(HEADS):
                    require(h[j].shape == (len(x), width), "Merged policy does not match native action ABI")
                    actual = sum(weights[k] * y[j] for k, y in branch.items())
                    max_logit = max(max_logit, float((actual - h[j]).abs().max()))
                    p, q, u = (logits.log_softmax(1) for logits in (h[j], result[j], source[j]))
                    merged_to_pooled[j] += float((p.exp() - q.exp()).abs().double().sum() / 2)
                    merged_to_base[j] += float((u.exp() * (u - p)).double().sum())
                require(torch.equal(h[4], result[4]), "Merged critic changed on original cameras")
            reports.append(dict(seed=seed, decisions=len(frames), source_sha256=tape))
            count += len(frames)
    require(max_logit < 1e-5, "Layer averaging failed to reproduce weighted worker logits")
    result = dict(role="offline merge and original shadow", parent_sha256=sha(parent), pooled_sha256=sha(pooled_path),
                  exported_sha256=sha(exported), workers=audit, sample_weights=weights,
                  local_optimizer_description="Three separately initialized optimizer processes. Each saw original rollouts "
                                              "from only its designated host. Optimizers themselves ran on the same learner machine.",
                  merged_original_decisions=total, shadow_decisions=count, shadow_sources=reports,
                  pooled_to_merged_tv_by_head=(merged_to_pooled / count).tolist(),
                  old_to_merged_kl_by_head=(merged_to_base / count).tolist(),
                  max_weighted_logit_reconstruction_error=max_logit)
    (output / "report.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "parent", "pooled_path", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    merge(**vars(p.parse_args()))
