"""Visualization of raw pixel differences after one originally captured TH07 snapshot."""
import argparse
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(raw,destination):
    schedule=json.loads((raw/"protocol.json").read_bytes())["restore_order"]
    cameras=[]
    for role in schedule:
        record=np.fromfile(raw/role/"native/guest-fixed-packets.bin",dtype=np.uint8)
        cameras.append(record.reshape(31,13856)[1:,32:32+10752])
    data=np.stack(cameras)
    fig,ax=plt.subplots(figsize=(9.2,3.4),layout="constrained")
    changed=(data!=data[:1]).sum(axis=2)/10752
    art=ax.imshow(changed,cmap="Blues",vmin=0,vmax=1,interpolation="nearest",aspect="auto")
    ax.set_yticks(range(6),["Guest 1 (reference)","SSH 1","SSH 2","Guest 2","Guest 3","SSH 3"])
    ax.set_xticks(range(0,30,3),[132+4*i for i in range(0,30,3)])
    ax.set_xlabel("Original Stage 1 clock")
    ax.set_title("TH07 playfield pixels changed from Guest 1 at the same native tick",loc="left",weight="bold")
    cb=fig.colorbar(art,ax=ax,pad=.02,fraction=.04);cb.set_ticks([0,.5,1],labels=["0%","50%","100%"])
    fig.savefig(destination,dpi=155)
    plt.close(fig)

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw",type=Path);cli.add_argument("destination",type=Path)
    a=cli.parse_args();plot(a.raw,a.destination)
