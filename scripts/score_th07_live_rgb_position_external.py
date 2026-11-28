"""Evaluate the frozen color and grayscale position probes on one untouched live original."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from scripts.audit_th07_factorized_dwell import glyph
from scripts.fit_th07_contact_rgb_ladder import load
from scripts.fit_th07_focus_only import write
from scripts.fit_th07_navigation_auxiliary import LETTY, errors
from scripts.fit_th07_rgb_position_probe import CameraPosition
from scripts.score_th07_ordinary_contact_training import qualified_ticks
from scripts.th07_retail_fragment_intake import PARENT, require, sha


SEED = 21771241
PROTOCOL = "45febd86602c60987fc0af6b42491e511a10ec83a3fba0c7cdeaed346489753f"
ARCHIVE = "0d887b7d45555a02e6168f796c0d70fc30256f14c7b019781c71c75612aeb7d2"
COLOR = "cd1d79107d76aa410cdec20cb4b3ed7b6559ab2315a77b47f57538cc9f48deb4"
FIT = "9e5b001fbe7c5986c3237b2680a375c4287579d8ee434c763004bd5b0e51f21a"
COMPACT = "ae57e3034f8595d528d665e016e688b9a2968e553842dba9234b8a10a0166e70"


def archived(archive, name, expected=None):
    member = f"record/{SEED}-parent/{name}"
    data = subprocess.check_output(["tar","-xOf", str(archive),member])
    if expected is not None:
        require(hashlib.sha256(data).hexdigest() == expected, f"Original archived appearance of {name} changed")
    return data


def rows(source):
    return list(csv.DictReader(io.StringIO(source.decode("utf-8"))))


def bind_tape(args):
    path = args.live
    require(sha(path/"protocol.json") == PROTOCOL and sha(path/"color-qualification.json") == COLOR,
            "Unexpected live RGB enrollment or independent camera attestation")
    protocol = load(path/"protocol.json")
    require(protocol["role"] == "train" and protocol["actor_sha256"] == PARENT
            and protocol["lanes"][0]["seed"] == SEED and protocol["original_start"]["rank"] == 1,
            "External data is not the registered live diagnostic")
    attestation = load(path/"color-qualification.json")
    require(attestation["registered_source_count"]==1 and attestation["formally_admitted_native_credits"]==0,
            "Live external tape is not an optimizer source")
    archive = path/f"original-rgb-shadow-{SEED}.tar.zst"
    require(sha(archive)==ARCHIVE, "Original RGB tape archive changed")
    contact = archived(archive,"contact-observer/original-contact.csv",attestation["sensor_sha256"])
    tape = archived(archive,"policy-trace.npz",attestation["policy_trace_sha256"])
    witness = archived(archive,"native-input.csv",attestation["native_log_sha256"])
    schedule = rows(archived(archive,"applied.csv"))
    native_slots = list(struct.iter_unpack("<HH",archived(archive,"record-stage1.bin")[44:]))
    with TemporaryDirectory() as loc:
        original = Path(loc)/"original-contact.csv"
        original.write_bytes(contact)
        qualified, conflicts, _ = qualified_ticks(original,native_slots)
    with np.load(io.BytesIO(tape),allow_pickle=False) as camera:
        gray,ticks,camera_ns = (camera[k] for k in ("frames","native_tick","camera_ns"))
    require(sha(path/"aligned-rgb96-and-xy.npz") == attestation["outputs_sha256"]["aligned-rgb96-and-xy.npz"],"Live paired RGB table changed")
    with np.load(path/"aligned-rgb96-and-xy.npz",allow_pickle=False) as decoded:
        rgb,label,end_ns,valid,state,stage,words = (decoded[k] for k in ("rgb","source_xy","source_xy_end_ns","source_xy_valid","player_state","stage","native_word"))
        require(np.array_equal(decoded["native_tick"],ticks) and np.array_equal(decoded["camera_ns"], camera_ns),"Live RGB and old actor camera clocks differ")
    count = len(ticks)
    require(count==attestation["accepted_rows"]==attestation["matched_gray_sha256_count"]==len(schedule)
            and len(set(ticks))==count and np.all(np.diff(ticks)>0) and rgb.shape==(count,3,112,96)
            and rgb.dtype==np.uint8 and np.array_equal(valid,np.isfinite(label).all(1))
            and valid.sum()==attestation["source_xy_pre_camera_causal_count"]
            and np.all(end_ns[valid]<=camera_ns[valid]), "Live camera or causal native labels invalid")
    for observation in attestation["exact_full_source_downsample_and_gray"]:
        i = observation["sequence"]
        require(ticks[i]==observation["tick"] and hashlib.sha256(rgb[i].tobytes()).hexdigest()==observation["rgb96_sha256"]
                and hashlib.sha256(gray[i].tobytes()).hexdigest()==observation["gray_sha256"],"Original RGB/gray image crosscheck changed")
    # Cross-check the pre-camera original flags on both history endpoints. All intervening tics
    # also need real playable flags and a contiguous independent native consumed-word witness.
    active_ticks = set()
    native = rows(witness)
    for row in native:
        t = int(row["tick"])
        if int(row["stage"])==1 and int(row["stageclock"])==t and int(row["flags"])&4 and int(row["retry"])==int(row["continues"])==0:
            active_ticks.add(t)
    times = np.array([int(r["ns"]) for r in native])
    require(np.all(np.diff(times)>=0),"Original independent native camera witness is not ordered")
    witness_indices = np.searchsorted(times,camera_ns,side="right")-1
    active_endpoint = []
    for i,(t,wix) in enumerate(zip(ticks,witness_indices,strict=True)):
        row = native[wix]
        active_endpoint.append(wix>=0 and (int(row["stage"]),int(row["stageclock"]),int(row["tick"]))==(1,t,t)
                               and int(row["word"])==words[i] and int(row["flags"])&4 and int(row["retry"])==int(row["continues"])==0)
    if args.letty:
        calibration=args.letty/"camera-template-calibration.json"
        template=args.letty/"original-letty-camera-template.npz"
        require(sha(calibration)==LETTY and sha(template)==load(calibration)["template_sha256"],"Original Letty glyph provenance changed")
        with np.load(template,allow_pickle=False) as reference:
            phase = glyph(gray,ticks,(reference["name"],reference["tail"]))
    else:
        phase = None
    counts = dict(physical_paired_camera_rows=count,causal_xy=int(valid.sum()),observer_clock_conflicts=conflicts,
                  exact_t_minus_4_adjacency=0,causal_xy_both=0,active_playable_both_and_continuous=0,
                  continuous_native_state0_no_bomb_or_miss=0,previous_window_all_consumed=0)
    eligible=[]
    for i,t in enumerate(ticks):
        if i==0 or ticks[i-1]!=t-4 or camera_ns[i-1]>=camera_ns[i]:
            continue
        counts["exact_t_minus_4_adjacency"]+=1
        if not (valid[i] and valid[i-1]):
            continue
        counts["causal_xy_both"]+=1
        interval = range(t-4,t+1)
        if stage[i]!=1 or stage[i-1]!=1 or not active_endpoint[i] or not active_endpoint[i-1] or not set(interval)<=active_ticks:
            continue
        counts["active_playable_both_and_continuous"]+=1
        if t not in qualified or state[i]!=0 or state[i-1]!=0 or any(s not in qualified or qualified[s]["state"]!=0 or qualified[s]["bomb_active"]
                                               or qualified[s]["misses"]!=qualified[t]["misses"] for s in interval):
            continue
        counts["continuous_native_state0_no_bomb_or_miss"]+=1
        require(np.allclose(label[i],[qualified[t]["x"],qualified[t]["y"]],atol=1e-4,rtol=0),"Independent current native XY differs")
        earlier = schedule[i-1]
        if int(earlier["frozen_tick"])!=t-4 or int(earlier["sequence"])!=i-1 or any(native_slots[s][0]!=int(earlier["requested_word"]) for s in range(t-3,t+1)):
            continue
        counts["previous_window_all_consumed"]+=1
        eligible.append(i)
    detail = path/"detail-rgb192.npz"
    require(sha(detail)==attestation["outputs_sha256"][detail.name],"Sparse live high-resolution samples changed")
    with np.load(detail,allow_pickle=False) as samples:
        sparse_ticks=samples["native_tick"]
    counts["sparse_half_rgb_rows"]=len(sparse_ticks)
    counts["sparse_half_rgb_exact_prior_rows"]=int(np.isin(sparse_ticks-4,sparse_ticks).sum())
    require(len(eligible)>0,"No fully supported causal pairs in the live source")
    chosen = np.array(eligible)
    return rgb,gray,ticks,label,chosen,counts,phase


def actual_pairs(frames,indices):
    x=frames[indices]
    y=frames[indices-1]
    difference=np.abs(x.astype(np.int16)-y).astype(np.uint8)
    return torch.from_numpy(np.stack((x,difference),axis=1))


def plot(path, metrics):
    keys=("whole_original","before_2000","2000_to_3999","from_4000")
    names=("All matched", "Before t2000", "t2000–3999", "From t4000")
    colors=("#118377","#70869a")
    fig,ax=plt.subplots(figsize=(7.8,4.6))
    fig.patch.set_facecolor("#f6f8fc")
    ax.set_facecolor("#f6f8fc")
    fig.suptitle("Frozen Reimu localization on an unseen live original",x=.12,ha="left",weight="bold",fontsize=15,color="#142f46")
    marks=np.arange(len(keys))
    for offset,mode,label,color in zip((-.18,.18),("low_rgb","low_gray_live"),("96×112 RGB","96×112 legacy gray"),colors,strict=True):
        values=[metrics[k]["metrics"][mode]["radial_rmse"] for k in keys]
        bars=ax.bar(marks+offset,values,width=.32,label=label,color=color)
        ax.bar_label(bars,fmt="%.1f",fontsize=8,padding=3)
    ax.set_xticks(marks,[f"{title}\n{metrics[key]['rows']} pairs" for title,key in zip(names,keys,strict=True)],fontsize=9)
    ax.set_ylabel("Radial RMSE (native pixels)")
    ax.set_ylim(0,132)
    ax.legend(loc="upper right",frameon=False,fontsize=9)
    ax.grid(axis="y",alpha=.25)
    ax.set_axisbelow(True)
    for spine in ("top","right"):
        ax.spines[spine].set_visible(False)
    fig.text(.12,.019,"Original 21771241 · Same capture, exact causal t−4 frame and native position · No refit",color="#4d667f",fontsize=8.6)
    fig.tight_layout(rect=(.02,.052,.99,.91))
    fig.savefig(path,dpi=180,bbox_inches="tight")
    plt.close(fig)


def run(args):
    torch.set_num_threads(2)
    require(sha(args.full/"report.json")==FIT and sha(args.compact/"report.json")==COMPACT,"Frozen probe receipts differ")
    full,compact=load(args.full/"report.json"),load(args.compact/"report.json")
    require(SEED not in full["protocol"]["registered_independent_origins"],"External tape leaked into fitted weights")
    frozen=compact["exports"]["low_rgb"]
    require(sha(args.compact/frozen["file"])==frozen["sha256"] and sha(args.full/"position-probe.pt")==full["checkpoint_sha256"],"Frozen position weights changed")
    rgb,gray,ticks,native,chosen,counts,phase=bind_tape(args)
    torch_rgb=torch.jit.load(str(args.compact/frozen["file"])).eval()
    torch_gray=CameraPosition().eval()
    torch_gray.load_state_dict(torch.load(args.full/"position-probe.pt",map_location="cpu",weights_only=True)["low_gray"])
    rgb_pairs=actual_pairs(rgb,chosen)
    gray_pairs=actual_pairs(gray[:,None],chosen)
    with torch.inference_mode():
        pred_rgb=torch.cat([torch_rgb(batch) for batch in rgb_pairs.split(48)]).numpy()
        pred_gray=torch.cat([torch_gray(batch)[0] for batch in gray_pairs.split(48)]).numpy()*np.array([384.,448.])
    eligible_ticks=ticks[chosen]
    actual=native[chosen]
    scopes={"whole_original":np.ones(len(chosen),dtype=bool),"before_2000":eligible_ticks<2000,
            "2000_to_3999":(eligible_ticks>=2000)&(eligible_ticks<4000),"from_4000":eligible_ticks>=4000}
    if phase is not None:
        scopes["from_confirmed_letty"] = eligible_ticks>=phase["tick"]
    metrics={}
    for name,pick in scopes.items():
        if pick.any():
            measures={}
            for label,est in (("low_rgb",pred_rgb),("low_gray_live",pred_gray)):
                ratio=np.linalg.norm(est[pick]-actual[pick],axis=1)
                measures[label]=dict(**errors(est[pick],actual[pick]),radius_quantiles_native_pixels=dict(zip(("median","p90","p95"),np.quantile(ratio,[.5,.90,.95]).tolist(),strict=True)),
                                     within_12_pixels=int((ratio<=12).sum()))
            metrics[name]=dict(rows=int(pick.sum()),source_tick_range=[int(eligible_ticks[pick][0]),int(eligible_ticks[pick][-1])],metrics=measures)
    args.output.mkdir()
    ticks_artifact=args.output/"frozen-external-predictions.npz"
    figure=args.output/"frozen-external-localization.png"
    np.savez_compressed(ticks_artifact,tick=eligible_ticks,sequence=chosen,actual_xy=actual,low_rgb_xy=pred_rgb,live_actor_gray_xy=pred_gray)
    plot(figure,metrics)
    report=dict(status="completed",source_seed=SEED,role="untouched external representation diagnostic on a registered original; no refit",
                source_enrollment_sha256=PROTOCOL,source_archive_sha256=ARCHIVE,source_color_qualification_sha256=COLOR,
                fit_origins=full["protocol"]["registered_independent_origins"],new_fits=0,frozen_low_rgb_sha256=frozen["sha256"],
                frozen_checkpoint_sha256=full["checkpoint_sha256"],source_exact_counts=counts,confirmed_letty_glyph=phase,
                metrics=metrics,predictions_sha256=sha(ticks_artifact),figure_sha256=sha(figure),code_sha256=sha(Path(__file__)),potential_temporal_render_offset_unresolved=True,
                half_rgb="Only decimated actual original exposures; exact t−4 predecessor required in the same resolution.",
                comparator="Grayscale uses the actual original actor input. RGB and gray use the same frame root, native label and own-resolution t−4 frame.",
                uncertainty="A single live original, with correlated repeated frames. No source-level interval.",
                physical_outcome="original Stage 1 game-over; independently correct camera evidence and known impure whole-game action timing")
    write(args.output/"report.json",report)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("live","full","compact","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--letty",type=Path)
    run(cli.parse_args())
