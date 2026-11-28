"""Publish the hand-reviewed original coordinate witnesses and paired RGB fit figure."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.fit_th07_contact_rgb_ladder import load
from scripts.fit_th07_focus_only import write
from scripts.th07_retail_fragment_intake import require, sha


# These are visual readings from the unmarked detailed images, rounded to half pixels.
# The marker is the visible torso/focus spot, whose location can vary with the animation.
BODY = [
    (46.0, 36.5), (12.5, 24.0), (22.5, 50.0), (46.5, 45.5), (7.5, 30.0),
    (2.5, 41.5), (22.5, 72.0), (45.5, 108.0), (14.5, 58.5), (38.5, 37.5),
    (13.5, 71.5), (23.5, 97.5), (2.5, 17.0), (50.5, 70.5), (37.5, 22.5),
    (25.5, 107.5), (45.5, 106.0), (78.5, 107.0), None, (16.5, 11.5),
]


def visual(path):
    manifest = load(path)
    witnesses = []
    distances = {lag: [] for lag in (0, 1, 4)}
    for row, body in zip(manifest["sources"], BODY, strict=True):
        position = np.array([row["exact_native_x_y"],row["exact_native_x_y_previous_tick"],row["exact_native_x_y_previous_camera"]])/4
        result = dict(label=row["label"],seed=row["seed"],native_tick=row["native_tick"],original_gray_sha256=row["image_sha256"],
                      visible_reimu_torso=body, raw_native_positions_div4=dict(zip(("t","t-1","t-4"),position.tolist(),strict=True)))
        if body is None:
            result["status"] = "unresolved dialogue overlays the right boundary and native Reimu position"
        else:
            delta = np.asarray(body)-position
            for lag,offset in zip(distances,delta,strict=True):
                distances[lag].append(offset)
            result.update(status="visible torso/focus spot",relative_offsets_low_pixels=dict(zip(("t","t-1","t-4"),delta.tolist(),strict=True)))
        witnesses.append(result)
    offsets = {}
    for lag,delta in distances.items():
        a = np.asarray(delta)
        radius = np.linalg.norm(a,axis=1)
        offsets[str(lag)] = dict(median_visual_minus_projected_xy=np.median(a,axis=0).tolist(),
                                 median_radial_error=float(np.median(radius)), within_3_low_pixels=int((radius<=3).sum()),
                                 maximum_low_pixels=float(radius.max()))
    return dict(visual_manifest_sha256=sha(path), total=len(witnesses), visible_count=len(distances[0]), coordinates_low_gray="96×112 pixels",
                protocol="Manual torso or Focus spot reading in unmarked crops selected from the signed original image. The reader had seen the nominal overlay, and the review measures gross correspondence rather than exact render timing.",
                limitations="Half-pixel entries are rounded visual landmarks, animation/clutter contribute uncertainty. One scout case has a dialogue overlay. Closest adjacent native label does not identify the internal rendered frame tick.",
                offsets_by_native_label_lag=offsets,witnesses=witnesses)


def figure(data,path):
    modes = ("low_gray","native_gray","low_rgb","half_rgb","native_rgb")
    labels = ("96×112 gray","384×448 gray","96×112 RGB","192×224 RGB","384×448 RGB")
    rmse = np.array([[r["scope"]["all"][m]["radial_rmse"] for m in modes] for r in data["folds"]])
    fig,ax=plt.subplots(figsize=(8.3,4.5))
    fig.patch.set_facecolor("#f6f8fc")
    ax.set_facecolor("#f6f8fc")
    fig.suptitle("Locating Reimu in original TH07 captures",ha="left",x=.12,y=.99,weight="bold",fontsize=16,color="#142f46")
    for x,y in enumerate(rmse):
        ax.plot(range(len(modes)),y,marker="o",lw=1.65,label=str(data["folds"][x]["held_seed"]),alpha=.80)
    mean=rmse.mean(0)
    ax.plot(range(len(modes)),mean,marker="D",lw=2.3,color="#142f46",label="Mean across originals")
    ax.set_xticks(range(len(modes)),labels,fontsize=9)
    ax.set_ylabel("Held-original radial RMSE (native pixels)")
    ax.legend(loc="upper right",frameon=False,ncols=2,fontsize=8)
    ax.grid(axis="y",alpha=.32)
    for spine in ("right","top"):
        ax.spines[spine].set_visible(False)
    fig.text(.12,.016,"521 matched frames · 3 independent originals · same 22,121-parameter head",color="#4d667f",fontsize=9)
    fig.tight_layout(rect=(.02,.045,.98,.93))
    fig.savefig(path,dpi=180,bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("overlay","compact","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    args=cli.parse_args()
    compact=load(args.compact)
    require(compact["protocol"]["input_rows"]==521 and len(compact["folds"])==3,"Unexpected matched fit source roster")
    args.output.mkdir(exist_ok=True)
    write(args.output/"manual-sprite-review.json",visual(args.overlay))
    figure(compact,args.output/"matched-localization.png")
