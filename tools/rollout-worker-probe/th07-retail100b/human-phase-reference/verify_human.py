"""Audit the signed human replay and measured stage-2 transition without any policy fit."""
import argparse
import csv
import hashlib
import io
import json
import tarfile
from pathlib import Path
import sys
import numpy as np
from phase_signature import phase_signature

PHASES = ["nonspell1_sub38", "normal_spell1_id3", "nonspell2_sub39", "normal_final_spell_id7"]

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read(path):
    return json.loads(path.read_bytes())

def audit(case, source, prior, retail_tools):
    sys.path[:0] = [str(retail_tools), str(retail_tools.parents[2] / "replays")]
    from seal import source_info
    registration = read(case / "registration.json")
    custody = read(case / "source-custody.json")
    assert digest(source) == registration["replay_sha256"]
    assert digest(case / "phase-source.tar.gz") == custody["sha256"]
    assert digest(case / "registration.json") == custody["registration_sha256"]
    old = read(prior / "source-audit.json")
    assert digest(prior / "source-audit.json") == registration["earlier_stage1_proof_sha256"]
    assert old["role"] == "train" and old["author"] == "Green Spell" and old["source_sha256"] == digest(source)
    with tarfile.open(case / "phase-source.tar.gz") as z:
        raw = {m.name: z.extractfile(m).read() for m in z if m.isfile()}
    assert {n: hashlib.sha256(b).hexdigest() for n, b in raw.items()} == custody["members"]
    assert int(raw["replay/reader.exit"]) == 0
    words = [source_info(source, i)[0] for i in (1,2)]
    assert [hashlib.sha256(w.tobytes()).hexdigest() for w in words] == registration["stage_word_stream_sha256"]
    datasets = [list(csv.DictReader(io.StringIO(raw["replay/" + n].decode()))) for n in ("phase.csv","stage2.csv")]
    mapped = []
    for stage, (rows, stream) in enumerate(zip(datasets, words), 1):
        mapping = {int(r["tick"]): r for r in rows}
        assert len(mapping) == len(rows) and list(mapping) == sorted(mapping)
        for t, r in mapping.items():
            assert (int(r["word"]), int(r["previous"])) == (int(stream[t-1]), int(stream[t-2]))
            if stage == 2:
                assert (int(r["stage"]), int(r["stageclock"]), int(r["flags"]), int(r["rank"]), int(r["shot"]), int(r["continues"])) == (2,t,12,1,0,0)
                assert (int(r["record"]), int(r["previous_record"]), int(r["cursor_minus_block"])) == (int(r["word"]),int(r["previous"]),44 + 4*t)
        mapped.append(mapping)
    rs, second = mapped
    assert len(second) >= 128 and max(second) - min(second) + 1 == len(second)
    for name in ("clock.csv","native.bin"):
        assert digest(prior / name) == old["files_sha256"][name]
    clocks = np.loadtxt(prior / "clock.csv", delimiter=",", dtype=np.int64)
    xy = np.fromfile(prior / "native.bin",dtype="<f4").reshape(-1,5,2)[:,0]
    assert len(clocks) == len(xy)
    mismatches = []
    compared = 0
    for c, pos in zip(clocks, xy):
        t = int(c[0])
        if t in rs:
            compared += 1
            assert (int(c[1]),int(c[2])) == (int(rs[t]["word"]),int(rs[t]["previous"]))
            new = np.array([rs[t]["player_x"],rs[t]["player_y"]],dtype="<f4")
            if not np.array_equal(pos,new):
                mismatches.append(t)
    sig = {t: phase_signature(r) for t,r in rs.items()}
    by_phase = {}
    for name in PHASES:
        ts = [t for t in rs if sig.get(t-1) == sig[t] == name]
        assert ts
        first,last = ts[0],ts[-1]
        def sample(t):
            row=rs[t]
            return dict(tick=t,hp=int(row["hp"]),score_raw=int(row["score"]),lives=int(row["lives"]),bombs=int(row["bombs"]),bomb_spends=int(row["spent"]),misses=int(row["misses"]),player_xy=[float(row["player_x"]),float(row["player_y"])])
        by_phase[name] = dict(first=sample(first),last=sample(last),two_tick_direct_samples=len(ts),shoot_ticks=int(np.count_nonzero(words[0][first-1:last]&1)),X_ticks=int(np.count_nonzero(words[0][first-1:last]&2)),ticks_span=last-first+1)
        if name == "normal_spell1_id3":
            cap = int(rs[first]["hp"])
            checkpoints = []
            for elapsed in (0,120,240,360,480,518,571,960,1200,last-first):
                t = first + elapsed
                if sig.get(t) == name:
                    x = sample(t)
                    x.update(elapsed=elapsed,hp_removed=cap-x["hp"],score_gain_raw=x["score_raw"]-int(rs[first]["score"]))
                    checkpoints.append(x)
            by_phase[name].update(checkpoints=checkpoints,first_observed_health_decrease=min(t-first for t in ts if int(rs[t]["hp"]) < cap))
    return dict(author=old["author"],source_role=old["role"],reference_optimizer_rows=0,rank="Normal",shot="Reimu A",source_sha256=digest(source),registration_sha256=custody["registration_sha256"],phase_archive_sha256=custody["sha256"],stage1_native_rows=len(rs),stage1_first_last=[min(rs),max(rs)],stage1_missing_native_ticks=max(rs)-min(rs)+1-len(rs),stage1_held_X_words=int(np.count_nonzero(words[0]&2)),earlier_independent_stage1_pose_comparisons=compared,earlier_pose_mismatch_ticks=mismatches,phases=by_phase,stage2=dict(first=second[min(second)],last=second[max(second)],consecutive_samples=len(second),physical_transition=True),notes="Input words are decoded from the signed gameplay replay. Stage 2 has a new manager and directly measured clocks, resources and record pointers. Phase samples require adjacent matching native observations. Stage 1 sampling gaps and any cross-playback pose disagreement are retained.")
if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    for n in ["case","source","prior","retail_tools"]:
        parser.add_argument(n,type=Path)
    a=parser.parse_args(); out=audit(a.case,a.source,a.prior,a.retail_tools)
    (a.case/"human-phase-verification.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    print(out["earlier_independent_stage1_pose_comparisons"],len(out["earlier_pose_mismatch_ticks"]),out["phases"]["normal_spell1_id3"])

