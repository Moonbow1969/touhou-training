"""Test expert-position overlap against recorded TH07 route contact incidence."""

import argparse
from pathlib import Path

import numpy as np

from scripts.fit_th07_covariate_temporal_sft import HUMAN_REG, dump
from scripts.fit_th07_live_rgb_contact_risk import load_source
from scripts.fit_th07_visual_history_sft import load
from scripts.th07_retail_fragment_intake import require, sha


BIN_TICKS = 60
MIN_TICK, MAX_TICK = 32, 5799
BANDWIDTH_PX = 32
BOOTSTRAP_SEED = 21772120


def expert_positions(root, roster):
    sources = []
    for row in roster["rows"]:
        path = root / row["native_path"] / row["labels_file"]
        require(row["role"] == "train" and sha(path) == row["labels_sha256"], "Changed human position data")
        with np.load(path, allow_pickle=False) as actor:
            coords, tick = actor["xy_at_camera_native"], actor["native_tick"]
        require(coords.shape == (len(tick), 2) and np.isfinite(coords).all(), "Invalid native player coordinates")
        sources.append((tick // BIN_TICKS, coords))
    return sources


def timed_density(query, clock, sources):
    """Average source-normalized Gaussian densities at the same stage clocks."""
    values = np.full(len(clock), np.nan)
    for native_bin in np.unique(clock):
        select = clock == native_bin
        position = query[select]
        by_expert = [coords[expert_bin == native_bin] for expert_bin, coords in sources]
        kernels = []
        for expert in by_expert:
            if len(expert) == 0:
                continue
            square = np.square(position[:, None] - expert[None]).sum(-1)
            kernels.append(np.exp(-.5 * square / BANDWIDTH_PX**2).mean(1))
        if len(kernels) >= 4:
            values[select] = np.log(np.mean(kernels, axis=0)) - np.log(2 * np.pi * BANDWIDTH_PX**2)
    return values


def gate(rows, source_ids):
    # Every assigned query is [source, native tick, density, next unique contact],
    # with exactly matched low/high exposure within each 60-tick stage stratum.
    source, tick, density, event = rows.T
    which = np.full(len(rows), -1, dtype=np.int8)
    for cell in np.unique(tick // BIN_TICKS):
        ids = np.flatnonzero((tick // BIN_TICKS == cell) & np.isfinite(density))
        tercile = len(ids) // 3
        if tercile < 3:
            continue
        order = ids[np.argsort(density[ids], kind="stable")]
        which[order[:tercile]] = 0
        which[order[-tercile:]] = 1
    marks = (event > tick) & (event <= tick + 4)
    event_keys = rows[marks][:, (0, 3)]
    require(len(event_keys) == len(np.unique(event_keys, axis=0)), "A native contact was counted twice")
    counts = np.array([[[((source == seed) & (which == g)).sum(),
                         ((source == seed) & (which == g) & marks).sum()] for g in (0, 1)] for seed in source_ids])
    totals = counts.sum(axis=0)
    require(totals[0, 0] == totals[1, 0] and totals[0, 0] > 0, "Unequal exposure in clock-matched strata")
    # Apply a fixed Jeffreys-smoothed profile for finite few-event ratios.
    rates = (totals[:, 1] + .5) / (totals[:, 0] + 1)
    point = rates[0] / rates[1]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    selected = rng.integers(len(source_ids), size=(50_000, len(source_ids)))
    boot = counts[selected].sum(1)
    estimate = (boot[:, :, 1] + .5) / (boot[:, :, 0] + 1)
    ci = np.quantile(estimate[:, 0] / estimate[:, 1], [.05, .95])
    return dict(low_high_by_source=[dict(seed=int(seed), low_high=counts[i].tolist()) for i, seed in enumerate(source_ids)],
                low_high_counts_by_decision_then_contacts=totals.tolist(), all_route_direct_contacts=int(marks.sum()),
                observed_ratio=float(totals[0, 1] / totals[1, 1]) if totals[1, 1] else None,
                smoothed_ratio=float(point), source_cluster_90pct_interval=ci.tolist(),
                passes_training_gate=bool(point >= 2 and ci[0] > 1.3)), which


def run(data, output):
    human = data / "th07-dual-resolution-human-train"
    humans = load(human / "qualified-train.json")
    actor_protocol = data / "th07-live-rgb-risk-full-roster.json"
    actor = [entry for entry in load(actor_protocol)["cases"] if entry["risk_role"] == "train"]
    require(sha(human / "protocol.json") == humans["protocol_sha256"] == HUMAN_REG and len(humans["rows"]) == len(actor) == 8,
            "Fixed native TRAIN sources differed")
    output.mkdir(exist_ok=False)
    protocol = {"purpose": "Falsify the premise for a learned expert-waypoint policy on the ordinary TH07 route",
                "human_registry_sha256": sha(human / "qualified-train.json"), "actor_registry_sha256": sha(actor_protocol),
                "source_sha256": sha(Path(__file__)), "proved_actor_cases": [s["seed"] for s in actor],
                "stage_tick_window_inclusive": [MIN_TICK, MAX_TICK], "expert_time_bin_native_ticks": BIN_TICKS,
                "gaussian_isotropic_bandwidth_native_px": BANDWIDTH_PX, "directions": "Unchanged observed original actions",
                "expert_density": "Equal per-author weights within each clock stratum. Each actor coordinate is unseen by all eight expert authors. "
                                  "For calibration, score each human with the other seven authors.",
                "incidence": "Unique directly proven physical contact in next four native ticks. At-risk camera anchors are drawn from the "
                             "same state0, no current Bomb, fully observed native inputs previously used for H64. "
                             "Within each stage-clock coordinate, compare equally sized bottom and top native-position density thirds.",
                "threshold": "Jeffreys-smoothed exposure rate ratio >=2 and whole-credit bootstrap 90% lower endpoint >1.3. "
                             "The diagnostic is observational and source-restricted."}
    dump(output / "protocol.json", protocol)
    experts = expert_positions(human, humans)
    human_nll = []
    for i, (clock, xy) in enumerate(experts):
        use = (clock >= MIN_TICK // BIN_TICKS) & (clock <= MAX_TICK // BIN_TICKS)
        values = timed_density(xy[use], clock[use], experts[:i] + experts[i+1:])
        human_nll.append(dict(author=humans["rows"][i]["author"], exact_rows=int(np.isfinite(values).sum()),
                              mean_nll=float(-np.nanmean(values))))
    rows, native_proofs = [], []
    for item in actor:
        proof = load_source(data, item, with_images=False)
        use = (proof["tick"] >= MIN_TICK) & (proof["tick"] <= MAX_TICK)
        tick, xy, event = (proof[k][use] for k in ("tick", "xy", "event"))
        density = timed_density(xy, tick // BIN_TICKS, experts)
        rows.append(np.column_stack((np.full(len(tick), proof["seed"]), tick, density, event)))
        native_proofs.append(proof["audit"])
        print(proof["seed"], len(tick), len(set(event[(event>tick) & (event<=tick+4)])), flush=True)
    data_rows = np.concatenate(rows)
    design, tertile = gate(data_rows, [s["seed"] for s in actor])
    np.savez_compressed(output / "original-position-density-and-event.npz", rows=data_rows, extreme_tertile=tertile)
    report = dict(protocol_sha256=sha(output / "protocol.json"), original_route_decisions=len(data_rows),
                  human_leave_one_author_density=human_nll, native_audits=native_proofs, **design)
    dump(output / "report.json", report)
    print({k: design[k] for k in ("low_high_counts_by_decision_then_contacts", "smoothed_ratio", "source_cluster_90pct_interval",
                                  "passes_training_gate")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.data, args.output)
