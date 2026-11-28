"""Recompute recorded TH07 contact metrics directly from out-of-original predictions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def ap_from_positive_thresholds(labels, probability):
    p=probability[labels==1]
    levels,count=np.unique(p,return_counts=True)
    precision=[np.mean(labels[probability>=value]) for value in levels]
    return float(np.average(precision,weights=count))


def verify(path,protocol):
    result=json.loads((path/"report.json").read_bytes())
    authority=json.loads(protocol.read_bytes())
    source=json.loads((path/"source-audit.json").read_bytes())
    assert result["protocol_sha256"]==source["protocol_sha256"]==digest(protocol)
    for name,identity in result["artifacts_sha256"].items():
        assert digest(path/name)==identity,name
    ids=authority["training_credit_ids"]
    assert len(ids)==len(set(ids))==len(result["folds"])==8
    assert set(ids).isdisjoint(source["localizer_training_originals"])
    assert result["repository_held_sources"]==result["policy_deployments"]==0
    assert not result["causal_inference"] and result["optimizer_updates"]==7200
    weights=torch.load(path/"calibration-heads.pt",map_location="cpu",weights_only=True)
    assert set(weights)==set(ids)
    data={}
    checked=0
    with np.load(path/"out-of-original-predictions.npz",allow_pickle=False) as raw:
        for fold,proof in zip(result["folds"],source["originals"],strict=True):
            credit=fold["held_original"]
            assert credit==proof["seed"] and proof["role"]=="train"
            assert set(fold["training_originals"])==set(ids)-{credit}
            index_file=path/proof["indices_file"]
            assert digest(index_file)==proof["indices_sha256"]
            with np.load(index_file,allow_pickle=False) as exact:
                t,y,e,through=[exact[k] for k in ("ticks","labels","event","through")]
                np.testing.assert_array_equal(raw[f"{credit}_ticks"],t)
                np.testing.assert_array_equal(raw[f"{credit}_labels"],y)
                np.testing.assert_array_equal(raw[f"{credit}_original_contact_tick"],e)
            for j,h in enumerate(authority["horizons"]):
                positive=y[:,j]==1
                negative=y[:,j]==0
                assert ((e[positive]-t[positive]>=9)&(e[positive]-t[positive]<=h)).all()
                assert (through[negative]>=t[negative]+h).all()
            methods={key:raw[f"{credit}_{key}"] for key in fold["methods"]}
            for method,prediction in methods.items():
                assert np.isfinite(prediction).all() and ((prediction>=0)&(prediction<=1)).all()
                for j,h in enumerate(authority["horizons"]):
                    known=y[:,j]>=0
                    p=prediction[known,j]
                    ground=y[known,j]
                    np.testing.assert_allclose(ap_from_positive_thresholds(ground,p),
                                               fold["methods"][method][str(h)]["auprc"],rtol=0,atol=1e-12)
                    checked+=1
            assert weights[credit]["M2"]["linear_head"]["0.weight"].shape==weights[credit]["M4"]["linear_head"]["0.weight"].shape==(32,868)
            data[credit]=(t,y,e,methods)
    verified={}
    for column,h in enumerate(authority["horizons"]):
        scope=result["aggregate"][str(h)]
        table={}
        for method,warning in scope["retrospective_alerts"].items():
            threshold=warning["retrospective_threshold"]
            formal,detected,negative,false=set(),{},0,0
            for credit,(t,y,e,methods) in data.items():
                above=methods[method][:,column].astype(float)>=threshold
                quiet=y[:,column]==0
                negative+=np.count_nonzero(quiet)
                false+=np.count_nonzero(above&quiet)
                for i in np.flatnonzero(y[:,column]==1):
                    ref=credit,int(e[i])
                    formal.add(ref)
                    if above[i]:
                        lead=int(e[i]-t[i])
                        detected[ref]=max(lead,detected.get(ref,0))
            assert len(formal)==warning["contact_groups"] and len(detected)==warning["alerted_contact_groups"]
            assert negative==warning["negative_count"] and false==warning["false_alerts"]
            assert float(false/negative)==warning["actual_false_positive_rate"]<=.02
            assert sorted(detected.values())==sorted(warning["earliest_alert_lead_native_ticks"])
            table[method]=dict(negative_decisions=int(negative),false_alerts=int(false),contacts=len(formal),alerts=len(detected))
        verified[str(h)]=table
    primary=result["aggregate"]["32"]
    control=primary["primary_vs_B3"]
    ar=primary["retrospective_alerts"]["M4"]
    assert result["passes_registered_gate"]==bool(control["relative_gain"]>=.25
        and control["paired_whole_credit_90pct"][0]>0 and ar["event_recall"]>=.5 and ar["actual_false_positive_rate"]<=.02)
    return dict(report_sha256=digest(path/"report.json"),all_saved_artifact_sha256_checked=True,
                role_and_disjoint_frozen_encoder_checked=True,whole_original_prediction_tables=checked,
                folds=len(ids),primary_report_fields_match=True,exact_m2_m4_trainable_dimension=[32,868],
                reproduced_alert_counts=verified,passes_registered_gate=result["passes_registered_gate"],optimizer_updates_in_audit=0)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for field in ("fit","protocol","output"):
        cli.add_argument("--"+field,type=Path,required=True)
    args=cli.parse_args()
    audit=verify(args.fit,args.protocol)
    with args.output.open("xb") as stream:
        stream.write((json.dumps(audit,indent=2)+"\n").encode())
    print(json.dumps(audit),flush=True)
