"""Pack strictly observed camera history indices and original H32/H64 contact outcomes."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import time

import numpy as np

from scripts.audit_th07_factorized_dwell import TEMPLATE_RECEIPT, glyph
from scripts.fit_th07_focus_only import write
from scripts.fit_th07_live_rgb_contact_risk import HORIZONS, load, load_source
from scripts.score_th07_ordinary_contact_training import events
from scripts.th07_retail_fragment_intake import require, sha


ROSTER_SHA = "1e18a6364cdaacb23e5aee17315da69db7a30b2bc888bb99caa07bc9df44f59c"
TRAIN = (21771242,21771251,21771252,21771253,21771351,21771352,21771353,21771354)
HISTORY = (-12,-8,-4,0)
PHASES = ("opening-clock", "pre-letty-clock", "late-clock-unwitnessed",
          "from-visible-letty", "crosses-audit-phase-boundary")
PRE_LETTY = (1500,5799)
CONTROL_RADIUS = 240
QUIET_PER_EVENT = 3


def actionable(item):
    return item is not None and item["state"]==0 and not item["bomb_active"] and not item["border"]


def phase(tick,entry):
    if entry is not None and tick>=entry:
        return 3
    if tick<PRE_LETTY[0]:
        return 0
    return 1 if tick<=PRE_LETTY[1] else 2


def quiet_matches(ticks, outcome, phases):
    """Match risks within one original, using only the frozen phase and clock rule."""
    matches=[]
    for event in np.unique(outcome[outcome>0]):
        positives=np.flatnonzero((outcome==event)&(phases!=4))
        if not len(positives):
            continue
        # Fix one physical positive per contact. Prefer 32 ticks of lead, then the earlier frame.
        positive=min(positives,key=lambda j:(abs(event-ticks[j]-32),ticks[j]))
        quiet=np.flatnonzero((outcome==-1)&(phases==phases[positive])&(np.abs(ticks-ticks[positive])<=CONTROL_RADIUS))
        options=sorted(quiet,key=lambda j:(abs(ticks[j]-ticks[positive]),ticks[j]))
        chosen=[]
        for candidate in options:
            if all(abs(ticks[candidate]-ticks[j])>=16 for j in chosen):
                chosen.append(candidate)
                if len(chosen)==QUIET_PER_EVENT:
                    break
        matches.extend((int(event),int(positive),int(j)) for j in chosen)
    return np.asarray(matches,dtype=np.int64).reshape(-1,3)


def count_strata(ticks, phases, outcome, label, clean, matched):
    result={}
    for key, mask in (("all",np.ones(len(ticks),dtype=bool)),("late_t5800_plus",ticks>=5800),
                      *((name,phases==i) for i,name in enumerate(PHASES))):
        y=label[mask]
        positives=outcome[mask]
        selected=np.asarray([mask[j] for j in matched[:,2]],dtype=bool)
        result[key]=dict(rows=int(mask.sum()),positive_decisions=y.sum(0).astype(int).tolist(),
                         positive_contact_groups=[len(np.unique(positives[y[:,i]])) for i in range(2)],
                         native_quiet_decisions=int(np.count_nonzero(positives==-1)),
                         clean_full_history=int(clean[mask].sum()),
                         matched_unique_quiet_decisions=len(set(matched[selected,2])))
    return result


def source(data,item,templates,output):
    """Read one immutable matched original. Export indices without copying original pixels."""
    base=load_source(data,item,with_images=False,include_history_custody=True)
    custody=base["history_custody"]
    all_ticks=custody["capture_tick"]
    all_stamps=custody["capture_ns"]
    clock=custody["clock"]
    active=custody["native_playable_ticks"]
    available={int(t):i for i,t in enumerate(all_ticks)}
    entry=glyph(custody["gray"],all_ticks,templates)
    first=entry["tick"] if entry else None
    accepted_t,native_y,known_event,history,clean,phase_ids,future_protected=[],[],[],[],[],[],[]
    exclusions=Counter()
    previous_labels=base["y"].numpy().astype(bool)
    for t,y,hit in zip(base["tick"],previous_labels,base["event"],strict=True):
        t=int(t)
        if not actionable(clock[t]):
            exclusions["active_border_at_prediction_clock"]+=1
            continue
        wanted=[available.get(t+lag) for lag in HISTORY]
        if any(i is None for i in wanted):
            exclusions["missing_exact_original_four_tick_history"]+=1
            continue
        if not (custody["capture_playable"][wanted].all() and (custody["stage"][wanted]==1).all()
                and (np.diff(all_stamps[wanted])>0).all()):
            exclusions["history_camera_not_bound_to_original_playable_clock"]+=1
            continue
        # Earlier frames are only camera features. This separate native mask audits the complete context.
        stable=all(s in active and actionable(clock.get(s)) for s in range(t+HISTORY[0],t+1))
        grouping=phase(t,first)
        accepted_t.append(t);native_y.append(y);known_event.append(hit);history.append(wanted);clean.append(stable)
        phase_ids.append(grouping if phase(t+HORIZONS[-1],first)==grouping else 4)
        future_protected.append(any(clock[s]["bomb_active"] or clock[s]["border"] for s in range(t+1,t+HORIZONS[-1]+1)))
    ticks=np.asarray(accepted_t,np.int64)
    label=np.asarray(native_y,dtype=bool)
    hit=np.asarray(known_event,np.int64)
    phase_ids=np.asarray(phase_ids,np.int8)
    clean=np.asarray(clean,dtype=bool)
    history=np.asarray(history,np.int32)
    require(ticks.size and np.array_equal(all_ticks[history],ticks[:,None]+np.asarray(HISTORY))
            and (label[:,0]<=label[:,1]).all() and np.array_equal(label[:,1],hit>0),
            "Chronological image indices or cumulative horizons differ")
    quiet=quiet_matches(ticks,hit,phase_ids)
    path=output/f"{base['seed']}-indices.npz"
    np.savez_compressed(path,history_indices=history,native_tick=ticks,camera_ns=all_stamps[history],
                        contact_within=label,first_contact_tick=hit,known_through_tick=ticks+HORIZONS[-1],
                        audit_phase=phase_ids,audit_history_all_normal=clean,
                        audit_future_bomb_or_border_active=np.asarray(future_protected,dtype=bool),quiet_matches=quiet)
    physical=events(clock)
    marked={int(h):int((hit==h).sum()) for h in np.unique(hit[hit>0])}
    contacts=[dict(tick=e["contact_tick"],disposition=e["disposition"],support_decisions=marked.get(e["contact_tick"],0),
                   in_native_tick_1500_5799=PRE_LETTY[0]<=e["contact_tick"]<=PRE_LETTY[1])
              for e in physical]
    return dict(seed=base["seed"],role="train",relative_capture_file=custody["capture_reference"],
                capture_sha256=custody["capture_reference_sha256"],capture_key="rgb",capture_shape=list(custody["rgb"].shape),
                indices=path.name,indices_sha256=sha(path),upstream=base["audit"],visual_letty_entry=entry,
                last_captured_stage1_tick=int(all_ticks[-1]),eligible_by_phase=count_strata(ticks,phase_ids,hit,label,clean,quiet),
                selected_quiet_control_links=len(quiet),quiet_matched_contacts=len(set(quiet[:,0])),
                physical_contacts=contacts,additional_exclusions=dict(exclusions))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    roots=args.data
    registry=roots/"th07-live-rgb-risk-full-roster.json"
    require(sha(registry)==ROSTER_SHA,"Original independent RGB TRAIN bank changed")
    sources=[item for item in load(registry)["cases"] if item["risk_role"]=="train"]
    require(tuple(item["seed"] for item in sources)==TRAIN,"Original source role or credit changed")
    references=roots/"th07-normal-letty-entry-audit"
    receipt=references/"camera-template-calibration.json"
    template_file=references/"original-letty-camera-template.npz"
    require(sha(receipt)==TEMPLATE_RECEIPT and sha(template_file)==load(receipt)["template_sha256"],
            "Known renderer glyph fixture changed")
    with np.load(template_file,allow_pickle=False) as references_npz:
        templates=tuple(references_npz[name].copy() for name in ("name","tail"))
    before=time.monotonic()
    args.output.mkdir()
    rows=[]
    for item in sources:
        row=source(roots,item,templates,args.output)
        rows.append(row)
        print(row["seed"],row["eligible_by_phase"]["all"],flush=True)
    full=sum(r["upstream"]["raw_camera_rows"] for r in rows)
    all_contacts=sum(len(r["physical_contacts"]) for r in rows)
    pre_count=sum(c["in_native_tick_1500_5799"] for r in rows for c in r["physical_contacts"])
    late=("late_t5800_plus","late-clock-unwitnessed","from-visible-letty")
    categories=("all", "opening-clock", "pre-letty-clock", *late,"crosses-audit-phase-boundary")
    aggregate={p:dict(rows=sum(r["eligible_by_phase"][p]["rows"] for r in rows),
                     positive_decisions=np.sum([r["eligible_by_phase"][p]["positive_decisions"] for r in rows],axis=0).tolist(),
                     positive_contact_groups=np.sum([r["eligible_by_phase"][p]["positive_contact_groups"] for r in rows],axis=0).tolist(),
                     quiet_decisions=sum(r["eligible_by_phase"][p]["native_quiet_decisions"] for r in rows),
                     clean_history=sum(r["eligible_by_phase"][p]["clean_full_history"] for r in rows),
                     matched_unique_quiet=sum(r["eligible_by_phase"][p]["matched_unique_quiet_decisions"] for r in rows)) for p in categories}
    source_folds=[dict(held_original=seed,train_originals=[other for other in TRAIN if other!=seed]) for seed in TRAIN]
    output=dict(schema="th07-factual-native-rgb-contact-readiness-v1",role="TRAIN-only lineage; no optimization or repository-held use",
                registry_sha256=ROSTER_SHA,source_code_sha256=sha(Path(__file__)),renderer_glyph_template_sha256=sha(template_file),
                original_color_shape=[3,112,96],chronological_history_native_offsets=list(HISTORY),horizons=list(HORIZONS),
                learnable_input="Only uint8 RGB read at history_indices from the checksummed original capture artifact. Clock, phase and native state are audit/label only.",
                estimand="First factual original 0-to-2 contact under actual parent controls. Both horizons share complete 64-tick observation and parent consumption support.",
                late_phase_definition="Late clock begins at 5800. From-visible-Letty needs three contiguous archived glyph witnesses. Unwitnessed is distinct, including controls near phase crossings.",
                phase_matched_quiet="Same original and audit phase, within 240 ticks of the recorded positive nearest lead 32, up to 3 quiet anchors separated by at least 16 ticks. Preserve all population rows.",
                splits=source_folds,admitted=rows,raw_camera_count=full,whole_original_contacts=all_contacts,
                native_1500_5799_contacts=pre_count,summary=aggregate,optimizer_updates=0,
                omitted_diagnostic=[21771241],known_native_gate_exclusion=[21771254],
                preparation_seconds=round(time.monotonic()-before,3))
    write(args.output/"manifest.json",output)
    print(pre_count,aggregate,flush=True)


if __name__=="__main__":
    main()
