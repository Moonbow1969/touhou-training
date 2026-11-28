"""Reconstruct stocked exposure and paired Stage 1 timing in the sealed ordinary TH07 held comparison."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


ARMS = ("parent", "ppo")
SEEDS = tuple(range(21753201, 21753205))
WINDOWS = ("full", "paired_common", "paired_first_life", "paired_pre_first_loss", "all_own_predeath",
           "sensitivity_before_final_miss", "sensitivity_common_before_final_miss")
DIRECTIONS = ("up_left", "up", "up_right", "left", "neutral", "right", "down_left", "down", "down_right")


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def direction(words):
    return 4 + ((words >> 7) & 1) - ((words >> 6) & 1) + 3 * (((words >> 5) & 1) - ((words >> 4) & 1))


class Credit:
    def __init__(self, study, seed, arm, index):
        path = study / "raw" / f"{seed}-{arm}"
        verified = study / "independent-intake" / f"{seed}-{arm}.json"
        require(sha(verified) == index[verified.name], "Independent original receipt changed")
        self.case = load(verified)
        transfer_file = path / "source-transfer.json"
        require(sha(transfer_file) == self.case["source_transfer_sha256"], "Physical receipt changed")
        transfer = load(transfer_file)
        for name, expected in transfer["member_sha256"].items():
            require(sha(path / name) == expected, f"Original file changed: {name}")
        require(self.case["role"] == "held" and self.case["seed"] == seed and self.case["arm"] == arm
                and self.case["qualified"] and self.case["native_slots_missing"] == 0
                and self.case["whole_stale_decisions"] == 0 and self.case["stage2_reached"] is False,
                "Unexpected held source or incomplete original control")
        self.seed = seed
        self.arm = arm
        self.end = self.case["stage_ranges"]["1"]["final_observed_tick"]
        native = np.genfromtxt(path / "native-input.csv", names=True, delimiter=",", dtype=np.int64)
        live = native[((native["flags"] & 4) != 0) & (native["stage"] == 1)]
        require(np.all(live["rank"] == 1) and np.all(live["shot"] == 0) and np.all(live["continues"] == 0)
                and np.all(live["tick"] == live["stageclock"]) and np.all(np.diff(live["tick"]) >= 0),
                "Original stage or native clock changed")
        # Several native observations may repeat one tick. Conflicting stocks at an identical tick remain unknown.
        self.stock = np.full(self.end + 3, -1, dtype=np.int16)
        self.misses = np.full(self.end + 3, -1, dtype=np.int16)
        self.spares = np.full(self.end + 3, -1, dtype=np.int16)
        for field, dest in (("bombs", self.stock), ("misses", self.misses), ("lives", self.spares)):
            dest[live["tick"]] = live[field]
            conflicting = np.flatnonzero((np.diff(live["tick"]) == 0) & (np.diff(live[field]) != 0))
            dest[live["tick"][conflicting]] = -1
        original = np.frombuffer((path / "record-stage1.bin").read_bytes(), "<u2", offset=44)[::2].astype(np.int64) & 247
        for field, offset in (("record_slot", 0), ("previous_slot", -1)):
            ticks = live["tick"] + offset
            ok = (ticks >= 0) & (ticks < len(original))
            require(np.array_equal(original[ticks[ok]], live[field][ok] & 247), "Physical current/previous slot mismatch")
        require(len(original) > self.end, "Missing original final recorded word")
        self.word = original
        with np.load(path / "policy-trace.npz", allow_pickle=False) as z:
            self.tick = z["native_tick"].astype(int)
            self.action = z["action"].astype(int)
            lp = z["logp"][:, 3].astype(float)
        self.start = int(self.tick[0])
        require(self.start == self.case["first_camera_tick"] == 4 and np.all(lp <= 0), "Unexpected first decision or logp")
        self.p_bomb = np.where(self.action[:, 3] == 1, np.exp(lp), -np.expm1(lp))
        with (path / "controls.csv").open() as stream:
            controls = list(csv.DictReader(stream))
        mask = (((self.action[:, 0] // 3 == 0) * 16) | ((self.action[:, 0] // 3 == 2) * 32)
                | ((self.action[:, 0] % 3 == 0) * 64) | ((self.action[:, 0] % 3 == 2) * 128)
                | (self.action[:, 1] * 4) | self.action[:, 2] | (self.action[:, 3] * 2))
        require(np.array_equal([int(r["requested"]) for r in controls], mask)
                and np.array_equal([int(r["tick"]) for r in controls], self.tick)
                and np.all([np.all(original[t + 1:min(next_t, self.end) + 1] == m)
                            for t, next_t, m in zip(self.tick, np.r_[self.tick[1:], self.end], mask)]),
                "Physical original window and requested command did not match")
        self.spends = np.zeros(self.end + 3, dtype=int)
        self.deaths = np.zeros(self.end + 3, dtype=int)
        for field, out, label in (("bombs_used", self.spends, "native_bomb_spend_events"),
                                  ("misses", self.deaths, "death_events")):
            increases = np.diff(live[field])
            require(np.all(increases >= 0), "Native use/death counter reset")
            for idx in np.flatnonzero(increases):
                out[live["tick"][idx + 1]] += int(increases[idx])
            expected = np.zeros_like(out)
            for e in self.case[label]:
                expected[e["native_stage_tick"]] += e["amount"]
            require(np.array_equal(out, expected), f"Independent {label} do not reproduce from native trace")
        self.loss_ticks = np.flatnonzero(self.deaths).tolist()
        require(len(self.loss_ticks) == 3 and not self.spends[:self.start + 1].any(), "Unexpected original stock events")

    def measure(self, intervals):
        # Native tick t receives the control sampled at a clock in [t-4,t). Endpoints are inclusive.
        time = np.arange(self.start + 1, self.end + 1, dtype=int)
        select = np.zeros(len(time), dtype=bool)
        decision = np.zeros(len(self.tick), dtype=bool)
        for lo, hi in intervals:
            select |= (time >= lo) & (time <= hi)
            decision |= (self.tick + 1 >= lo) & (self.tick + 1 <= hi)
        tick = time[select]
        current = self.word[tick]
        prior = self.word[tick - 1]
        pre = self.stock[tick - 1]
        decisions = np.flatnonzero(decision)
        stable = self.stock[self.tick[decisions]] > 0
        stocked = decisions[stable]
        key = (current & 2) != 0
        native_x_edge = key & ((prior & 2) == 0)
        move = self.action[stocked, 0]
        dirs = []
        for i, name in enumerate(DIRECTIONS):
            ids = stocked[move == i]
            dirs.append(dict(direction=name, stocked_decisions=len(ids), stocked_X_decisions=int(self.action[ids, 3].sum()),
                             expected_stocked_X_decisions=float(self.p_bomb[ids].sum()),
                             consumed_stocked_ticks=int(np.count_nonzero((pre > 0) & (direction(current) == i)))))
        change = np.r_[False, self.action[1:, 0] != self.action[:-1, 0]]
        return dict(native_ticks=len(tick), stocked_ticks=int(np.sum(pre > 0)), stockout_ticks=int(np.sum(pre == 0)),
                    unknown_stock_ticks=int(np.sum(pre < 0)), actual_Bomb_units=int(self.spends[tick].sum()),
                    units_from_exact_positive_stock=int(self.spends[tick[pre > 0]].sum()),
                    unknown_pre_stock_spend=int(self.spends[tick[pre < 0]].sum()), zero_pre_stock_spend=int(self.spends[tick[pre == 0]].sum()),
                    actual_deaths=int(self.deaths[tick].sum()), stocked_deaths=int(self.deaths[tick[pre > 0]].sum()),
                    known_stock_at_decision=int(np.sum(self.stock[self.tick[decisions]] >= 0)),
                    decisions=len(decisions), stocked_decisions=len(stocked),
                    sampled_X_decisions=int(self.action[decisions, 3].sum()), sampled_stocked_X_decisions=int(self.action[stocked, 3].sum()),
                    expected_stocked_X_decisions=float(self.p_bomb[stocked].sum()),
                    original_consumed_X_ticks=int(key.sum()), consumed_stocked_X_ticks=int(np.sum(key & (pre > 0))),
                    actual_X_edges=int(native_x_edge.sum()), stocked_X_edges=int(np.sum(native_x_edge & (pre > 0))),
                    stocked_direction_switches=int(change[stocked].sum()), directions=dirs)


def totals(credits):
    return {key: sum(c[key] for c in credits) for key in credits[0] if key != "directions"}


def decompose_stock(arms):
    p, q = arms
    times = [z["stocked_ticks"] for z in arms]
    rates = [z["units_from_exact_positive_stock"] / t if t else 0 for z, t in zip(arms, times)]
    return {"stocked_tick_exposure": (times[1] - times[0]) * sum(rates) / 2,
            "within_stocked_tick_rate": (rates[1] - rates[0]) * sum(times) / 2,
            "unknown_or_zero_pre_stock": (q["actual_Bomb_units"] - q["units_from_exact_positive_stock"])
                                        - (p["actual_Bomb_units"] - p["units_from_exact_positive_stock"])}


def estimates(pairs):
    out = {}
    sumwin = {}
    for win in WINDOWS:
        arm = [totals([p["windows"][win][name] for p in pairs]) for name in ARMS]
        sumwin[win] = arm
        p, q = arm
        out[win + "_spend_delta"] = q["actual_Bomb_units"] - p["actual_Bomb_units"]
        for name, num, den, scale in (("stocked_spend_per10k", "units_from_exact_positive_stock", "stocked_ticks", 10000),
                                       ("stocked_X_per100","sampled_stocked_X_decisions","stocked_decisions",100),
                                       ("stocked_pBomb_pct","expected_stocked_X_decisions","stocked_decisions",100)):
            # Some small pre-death resamples can have no remaining stock in one arm.
            out[win + "_" + name + "_delta"] = (scale * (q[num] / q[den] - p[num] / p[den])) if p[den] and q[den] else None
    out["spend_tail_delta"] = out["full_spend_delta"] - out["paired_common_spend_delta"]
    out["first_miss_native_tick_delta"] = float(np.mean([p["first_loss"]["ppo"]-p["first_loss"]["parent"] for p in pairs]))
    out["final_stage1_native_tick_delta"] = float(np.mean([p["last"]["ppo"]-p["last"]["parent"] for p in pairs]))
    for i in (1, 2):
        durations = [
            [p["all_native_miss_ticks"][arm][i] - p["all_native_miss_ticks"][arm][i - 1] for arm in ARMS]
            for p in pairs
        ]
        out[f"life_{i + 1}_native_duration_delta"] = float(np.mean([new - old for old, new in durations]))
    for what in ("full","paired_common"):
        parts=[decompose_stock([p["windows"][what][n] for n in ARMS]) for p in pairs]
        for key in parts[0]:
            out[what+"_Bomb_units_"+key]=sum(v[key] for v in parts)
    # Condition on sampled direction on common-clock stocked decisions. This is descriptive: pixels and actions co-vary.
    for kind, feature in (("expected","expected_stocked_X_decisions"),("observed","stocked_X_decisions")):
        twogroups=[]
        for arm in ARMS:
            neutral_rows=[p["windows"]["paired_common"][arm]["directions"][4] for p in pairs]
            allrows=[p["windows"]["paired_common"][arm] for p in pairs]
            totals_all=totals(allrows);den=totals_all["stocked_decisions"];neu=sum(z["stocked_decisions"] for z in neutral_rows)
            nsum=sum(z[feature] for z in neutral_rows)
            if neu==0 or neu==den:
                twogroups=[];break
            twogroups.append(((neu/den,1-neu/den), (nsum/neu,(totals_all['sampled_stocked_X_decisions' if kind=='observed' else feature]-nsum)/(den-neu))))
        pref="paired_common_direction_"+kind+"_"
        if len(twogroups)==2:
            (wp,rp),(wq,rq)=twogroups
            out[pref+"occupancy_pp"]=sum((wq[i]-wp[i])*(rq[i]+rp[i])*50 for i in range(2))
            out[pref+"within_group_pp"]=sum((rq[i]-rp[i])*(wq[i]+wp[i])*50 for i in range(2))
        else:out[pref+"occupancy_pp"]=out[pref+"within_group_pp"]=None
    return out


def plot_result(result, filename):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5), layout="constrained")
    colors = ("#265c84", "#ae5929")
    life = {arm: np.array([np.diff([4, *row["all_native_miss_ticks"][arm]]) for row in result["pairs"]])
            for arm in ARMS}
    for i, (arm, color) in enumerate(zip(ARMS, colors)):
        x = np.arange(3) + 0.16 * (2*i - 1)
        ax[0].bar(x, life[arm].mean(axis=0), width=.29, color=color, alpha=.55, label=("Parent","Movement PPO")[i])
        for j, values in enumerate(life[arm]):
            ax[0].scatter(x + (j - 1.5) * .036, values, color=color, s=16)
    ax[0].set(xticks=range(3), xticklabels=("First life","Second life","Last life"),
              ylabel="Original Stage 1 ticks", title="Time to the next native miss")
    ax[0].legend(frameon=False)
    for i, arm in enumerate(ARMS):
        common = result["windows"]["paired_common"][arm]["actual_Bomb_units"]
        tail = result["windows"]["full"][arm]["actual_Bomb_units"] - common
        ax[1].bar(i, common, width=.58, color="#547f78", label="Both policies still observed" if not i else None)
        ax[1].text(i, common / 2, str(common), ha="center", va="center", color="white")
        if tail:
            ax[1].bar(i, tail, bottom=common, width=.58, color="#c5ab70", label="Longer-lived tail")
            ax[1].text(i, common + tail / 2, str(tail), ha="center", va="center")
    ax[1].set(xticks=(0,1), xticklabels=("Parent","Movement PPO"), ylabel="Original Bomb units spent",
              ylim=(0,43), title="Bomb use across four paired seeds")
    ax[1].legend(frameon=False, fontsize=8, loc="upper right")
    for axis in ax:
        axis.spines[["top","right"]].set_visible(False)
    fig.savefig(filename, dpi=160)
    plt.close(fig)


def main(study, plan, output, figure):
    prior = load(plan)
    require(sha(study/"independent-results.json")==prior["original_results_sha256"]
            and sha(study/"protocol.json")==prior["original_protocol_sha256"],"Sealed study changed")
    verified=load(study/"independent-results.json")
    indexfile=study/"independent-intake/index.json"
    require(sha(indexfile)==verified["index_sha256"],"Independent case index changed")
    index={r["file"]:r["sha256"] for r in load(indexfile)["rows"]}
    pairs=[]
    for seed in SEEDS:
        data={a:Credit(study,seed,a,index) for a in ARMS}
        cend=min(c.end for c in data.values())
        first=min(c.loss_ticks[0] for c in data.values())
        pair=dict(seed=seed,first_loss={a:c.loss_ticks[0] for a,c in data.items()},last={a:c.end for a,c in data.items()},
                  all_native_miss_ticks={a:c.loss_ticks for a,c in data.items()},windows={})
        for label in WINDOWS:
            group={}
            for arm,c in data.items():
                intervals={"full":[(5,c.end)],"paired_common":[(5,cend)],"paired_first_life":[(5,first)],
                           "paired_pre_first_loss":[(max(5,first-239),first)],
                           "all_own_predeath":[(max(5,t-119),t) for t in c.loss_ticks],
                           "sensitivity_before_final_miss":[(5,c.loss_ticks[-1])],
                           "sensitivity_common_before_final_miss":[(5,min(x.loss_ticks[-1] for x in data.values()))]}[label]
                group[arm]=c.measure(intervals)
            pair["windows"][label]=group
        pairs.append(pair)
    est=estimates(pairs)
    boot=[estimates([pairs[i]for i in ids])for ids in itertools.product(range(4),repeat=4)]
    intervals={}
    for k in est:
        v=[v[k] for v in boot if v[k]is not None]
        intervals[k]=dict(point=est[k],ci95=np.quantile(v,[.025,.975]).tolist()if v else None,defined_resamples=len(v))
    summary={}
    for w in WINDOWS:
        summary[w]={}
        for arm in ARMS:
            data=[p["windows"][w][arm]for p in pairs]
            agg=totals(data)
            agg["directions"]=[{k:(name if k=="direction"else sum(d["directions"][i][k]for d in data))
                                for k in data[0]["directions"][i]}for i,name in enumerate(DIRECTIONS)]
            summary[w][arm]=agg
    result=dict(analysis_plan_sha256=sha(plan),original_study_sha256=sha(study/"independent-results.json"),
                fixed_pair_count=4,bootstrap_unit="Paired controller seed, complete enumeration 256 ordered resamples",
                windows=summary,paired_contrasts=intervals,pairs=pairs)
    output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")
    if figure:
        plot_result(result, figure)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("study","plan","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--figure", type=Path)
    args=parser.parse_args();main(args.study,args.plan,args.output,args.figure)
