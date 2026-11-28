"""Pretrain a stock encoder from recorded original TH07 Normal HUD crops."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.fit_th07_hud_adapter import SEED, metrics, train_decoder
from scripts.th07_hud_actor import HUD_SHAPE, HudActorCritic
from scripts.th07_retail_fragment_intake import PARENT, require, sha


EPOCHS = 100


def fit(dataset, receipt, parent_file, destination):
    meta = json.loads(receipt.read_bytes())
    source_sha = sha(dataset)
    require(meta["role"] == "train" and meta["runtime_dataset_sha256"] == source_sha
            and sha(parent_file) == PARENT, "Expected the verified original screen atlas and acting parent")
    with np.load(dataset, allow_pickle=False) as source:
        rgb, labels, seeds = source["rgb"], source["labels"].astype(np.int64), source["seeds"]
    require(rgb.dtype == np.uint8 and rgb.shape == (len(labels), *HUD_SHAPE) and labels.shape == (len(seeds), 2)
            and len(np.unique(seeds)) == meta["original_credit_ids"] and np.all((labels >= 0) & (labels < 9)),
            "Invalid paired original screen and visible resource labels")
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    parent = torch.jit.load(str(parent_file), map_location="cpu").eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    actor = HudActorCritic(parent).to(device)
    log = train_decoder(actor, device, rgb, labels, EPOCHS)
    actor.cpu().eval()
    destination.mkdir(parents=True, exist_ok=False)
    release = destination / "atlas-initialized.pt"
    torch.save(actor.state_dict(), release)
    with torch.inference_mode():
        observation = torch.from_numpy(rgb).float() / 255
        predicted = actor.decode_inventory(observation).argmax(-1).numpy()
    report = dict(
        atlas_sha256=source_sha, atlas_receipt_sha256=sha(receipt), parent_sha256=PARENT,
        checkpoint_sha256=sha(release), device=device, parameters=sum(p.numel() for p in actor.parameters()),
        credited_originals=len(np.unique(seeds)), cropped_images=len(rgb),
        exact_distinct_rgb_inputs=len(np.unique(rgb.reshape(len(rgb), -1), axis=0)),
        optimizer_steps=sum(epoch["updates"] for epoch in log), optimizer_epochs=log,
        same_atlas_train_only_metrics=metrics(labels, predicted),
        scope="Supervised stock encoder initialization. Camera actor and action residual remain frozen. The atlas shares the Normal HUD palette across screenshots."
    )
    (destination / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "receipt", "parent", "destination"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    fit(args.dataset, args.receipt, args.parent, args.destination)
