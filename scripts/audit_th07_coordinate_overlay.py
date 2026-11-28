"""Sample and plot authenticated original low-resolution Reimu coordinate witnesses."""

import argparse
import hashlib
from pathlib import Path
import struct

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.fit_th07_focus_only import write
from scripts.fit_th07_navigation_auxiliary import CORRECTED, G1, LETTY, load, sources
from scripts.score_th07_ordinary_contact_training import qualified_ticks
from scripts.th07_retail_fragment_intake import require, sha


REQUESTS=[
    *[(seed,"opening",512) for seed in range(21770621,21770627)],
    *[(seed,"late",4500) for seed in range(21770631,21770637)],
    (21770622,"left_edge",0),(21770623,"right_edge",0),
    (21770632,"upper_edge",0),(21770634,"lower_edge",0),
    (21770631,"visible_letty",128),(21770636,"visible_letty",192),
]


def selection(rows, kind, hint):
    x,y=rows["xy"].T
    clocks=rows["tick"]
    if kind=="opening":
        available=np.flatnonzero(clocks<=2000)
    elif kind=="late":
        available=np.flatnonzero(clocks>=4000)
    elif kind=="visible_letty":
        available=np.flatnonzero(rows["letty"])
        hint+=rows["proof"]["glyph_confirmed_letty"]["tick"]
    elif kind=="left_edge":
        return int(np.argmin(x))
    elif kind=="right_edge":
        return int(np.argmax(x))
    elif kind=="upper_edge":
        return int(np.argmin(y))
    elif kind=="lower_edge":
        return int(np.argmax(y))
    else:
        raise ValueError("Unknown snapshot enrollment")
    require(len(available),"Deterministically selected original stratum is empty")
    return int(available[np.argmin(abs(clocks[available]-hint))])


def panel(rows,frames,output,index):
    fig,axes=plt.subplots(3,4,figsize=(12.1,9.8))
    fig.patch.set_facecolor("#f6f8fc")
    fig.suptitle("Original TH07 grayscale coordinate witnesses",fontsize=17,weight="bold",x=.065,ha="left",color="#162d43")
    for axis in axes.flat[len(frames)*2:]:
        axis.set_axis_off()
    for j,(row,frame) in enumerate(zip(rows,frames,strict=True)):
        left,right=axes[j//2,(j%2)*2:(j%2)*2+2]
        for axis in (left,right):
            axis.imshow(frame,cmap="gray",vmin=0,vmax=255,interpolation="nearest",extent=(0,96,112,0))
            axis.set_xticks(np.arange(0,97,16))
            axis.set_yticks(np.arange(0,113,16))
            axis.tick_params(length=0,labelsize=6)
            axis.grid(alpha=.13,color="#aabfd1",linewidth=.4)
        left.set_title(f'{row["label"]} {row["kind"]}  ·  t{row["native_tick"]}',fontsize=9)
        right.set_title("Nominal position overlay",fontsize=9)
        cx,cy=row["image_coordinate_native_div4"]
        ax,ay=row["image_coordinate_previous_tick_div4"]
        right.scatter([cx],[cy],marker="o",facecolor="none",edgecolor="#ff7140",s=55,lw=1.0,zorder=4)
        right.scatter([ax],[ay],marker="+",color="#55d9fb",s=27,lw=.8,zorder=5)
        right.set_xlim(0,96)
        right.set_ylim(112,0)
    fig.text(.067,.04,"Orange ring: native x/4, y/4 at the actual camera tick. Blue plus: one native tick earlier.",
             color="#4d667f",fontsize=9)
    fig.tight_layout(rect=(.06,.065,.98,.94),w_pad=1.,h_pad=1.1)
    fig.savefig(output/f"coordinates-{index}.png",dpi=176,bbox_inches="tight")
    plt.close(fig)


def detail_panel(rows,frames,output,index):
    fig,axes=plt.subplots(2,5,figsize=(12,6),sharex=False,sharey=False)
    fig.suptitle("Original pixels near Reimu · no coordinate marks",fontsize=15,x=.06,ha="left")
    for axis,(row,frame) in zip(axes.flat,zip(rows,frames,strict=True)):
        x,y=row["image_coordinate_native_div4"]
        left=min(80,max(0,round(x)-8))
        top=min(96,max(0,round(y)-8))
        axis.imshow(frame,cmap="gray",vmin=0,vmax=255,interpolation="nearest",extent=(0,96,112,0))
        axis.set_xlim(left,left+16)
        axis.set_ylim(top+16,top)
        axis.set_xticks(np.arange(left,left+17,2))
        axis.set_yticks(np.arange(top,top+17,2))
        axis.grid(alpha=.23,color="#7393b3",linewidth=.5)
        axis.tick_params(length=0,labelsize=7)
        axis.set_title(f'{row["label"]} · {row["kind"]}',fontsize=9)
    fig.tight_layout(rect=(.035,.03,.98,.91),w_pad=1.,h_pad=1.)
    fig.savefig(output/f"unmarked-detail-{index}.png",dpi=176,bbox_inches="tight")
    plt.close(fig)


def run(args):
    require(sha(args.g1/"fit.json")==G1 and sha(args.g1/"corrected-six-transfer.json")==CORRECTED,
            "Original training camera receipts changed")
    require(sha(args.letty/"camera-template-calibration.json")==LETTY,"Original calibrated phase witness changed")
    base=load(args.g1/"fit.json")
    later=load(args.g1/"corrected-six-transfer.json")
    certified={row["seed"]:row for row in base["primary_custody"]+base["transfer_custody"]+later["source_originals"]}
    registry={r["seed"]:path for path in args.study for r in load(path/"protocol.json")["lanes"]}
    template_path=args.letty/"original-letty-camera-template.npz"
    require(sha(template_path)==load(args.letty/"camera-template-calibration.json")["template_sha256"],
            "Original calibrated phase reference changed")
    with np.load(template_path,allow_pickle=False) as file:
        templates=file["name"],file["tail"]
    cache={}
    manifest=[]
    frames=[]
    args.output.mkdir()

    def get_source(seed):
        if seed not in cache:
            study=registry[seed]
            source=sources(study,certified[seed],None,seed,templates)
            raw=study/"raw"/f"{seed}-parent"
            slots=list(struct.iter_unpack("<HH",(raw/"record-stage1.bin").read_bytes()[44:]))
            clock,_,_=qualified_ticks(raw/"contact-observer"/"original-contact.csv",slots)
            cache[seed]=source,clock
        return cache[seed]

    best_right=max(registry,key=lambda seed:float(get_source(seed)[0]["xy"][:,0].max()))
    best_upper=min(registry,key=lambda seed:float(get_source(seed)[0]["xy"][:,1].min()))
    requests=REQUESTS+[(best_right,"right_edge",0),(best_upper,"upper_edge",0)]
    for i,(seed,kind,hint) in enumerate(requests):
        source,clock=get_source(seed)
        point=selection(source,kind,hint)
        if i>=len(REQUESTS):
            kind="global_"+kind
        pixels=source["pixels"][point,0]
        t=int(source["tick"][point])
        grades=lambda k:[float(clock[k][key]) for key in ("x","y")]
        x,y=grades(t)
        px,py=grades(t-1)
        require(np.allclose(source["xy"][point],[x,y],rtol=0,atol=1e-4),"Actual raw actor camera and source coordinate disagree")
        manifest.append(dict(label=f"{i+1:02d}",seed=seed,kind=kind,native_tick=t,
             image_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
             original_policy_trace_sha256=source["proof"]["raw_legacy_camera_sha256"],
             exact_native_x_y=grades(t), exact_native_x_y_previous_tick=grades(t-1),
             exact_native_x_y_previous_camera=grades(t-4),
             image_coordinate_native_div4=[x/4,y/4],image_coordinate_previous_tick_div4=[px/4,py/4]))
        frames.append(pixels)
    for index in range(0,len(frames),6):
        panel(manifest[index:index+6],frames[index:index+6],args.output,index//6+1)
    for index in range(0,len(frames),10):
        detail_panel(manifest[index:index+10],frames[index:index+10],args.output,index//10+1)
    write(args.output/"signed-frame-overlay.json",dict(role="actual original TRAIN visual custody",examples=len(frames),sources=manifest))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--g1",type=Path,required=True)
    cli.add_argument("--letty",type=Path,required=True)
    cli.add_argument("--study",type=Path,action="append",required=True)
    cli.add_argument("--output",type=Path,required=True)
    run(cli.parse_args())
