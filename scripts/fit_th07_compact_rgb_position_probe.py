"""Compare compact RGB inputs on the exact signed native RGB location folds."""

import argparse
import hashlib
import json
from pathlib import Path
import time
import zlib

import numpy as np
import torch
from torch import nn

from scripts.fit_th07_contact_rgb_ladder import EXPECTED, archive_bytes, load
from scripts.fit_th07_focus_only import write
from scripts import fit_th07_rgb_position_probe as matched
from scripts.th07_retail_fragment_intake import require, sha


MODES = {"low_rgb": 4, "half_rgb": 2}
ORIGINAL_CODE = "5f2dc030cb73bb630d99e4bbc25ccabc98dc2d7eddfb52c5011883361ca4d351"


def reduce_rgb(image, factor):
    height, width = image.shape[:2]
    block_sum = image.reshape(height//factor, factor, width//factor, factor, 3).sum((1, 3), dtype=np.uint16)
    return ((block_sum + factor**2//2)//factor**2).astype(np.uint8).transpose(2, 0, 1)


def add_compact(rows, study):
    source = archive_bytes(study/"source.tar.gz", load(study/"source-custody.json")["members"])
    compressed = source["replay/rgb.z"]
    intervals = {r["tick"]: r for r in load(study/"frame-index.json") if r["valid"]}
    frames = {}
    for tick in sorted(set(rows["ticks"]) | set(rows["ticks"]-4)):
        row = intervals[tick]
        start, length = row["offset"], row["length"]
        rgb = zlib.decompress(compressed[start:start+length])
        require(hashlib.sha256(rgb).hexdigest() == row["sha256"], "Original individual RGB frame changed")
        frames[tick] = np.frombuffer(rgb, np.uint8).reshape(448, 384, 3)
    small = {mode: [] for mode in MODES}
    for index, tick in enumerate(rows["ticks"]):
        view, previous = frames[tick], frames[tick-4]
        old_view, old_difference = rows["modes"]["native_rgb"][index].numpy()
        require(np.array_equal(view.transpose(2, 0, 1), old_view)
                and np.array_equal(np.abs(view.astype(np.int16)-previous).transpose(2, 0, 1), old_difference),
                "Compact mode disagrees with the independently read native RGB time pair")
        for mode, factor in MODES.items():
            image = reduce_rgb(view, factor)
            earlier = reduce_rgb(previous, factor)
            diff = np.abs(image.astype(np.int16)-earlier).astype(np.uint8)
            small[mode].append(np.stack((image, diff)))
    rows["modes"].update({mode: torch.from_numpy(np.stack(values)) for mode, values in small.items()})


class PositionPixels(nn.Module):
    """Input [N,2,3,H,W] uint8; output [N,2] XY in original playfield pixels."""

    def __init__(self, model):
        super().__init__()
        self.core = model
        self.register_buffer("scale", torch.tensor(matched.ORIGINAL_WH, dtype=torch.float32))

    def forward(self, media):
        position, _ = self.core(media)
        return position * self.scale


def measure(wrapper, sample, device):
    wrapper = wrapper.to(device)
    sample = sample.to(device)
    samples = []
    with torch.inference_mode():
        for _ in range(24):
            wrapper(sample)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        for _ in range(150):
            start = time.perf_counter()
            wrapper(sample)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            samples.append((time.perf_counter()-start)*1000)
    return dict(ms_p50=float(np.median(samples)), ms_p95=float(np.quantile(samples, .95)), observations=len(samples))


def run(args):
    started = time.monotonic()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    base = load(args.base/"report.json")
    require(base["protocol"]["code_sha256"] == sha(Path(matched.__file__)) == ORIGINAL_CODE
            and base["checkpoint_sha256"] == sha(args.base/"position-probe.pt")
            and base["protocol"]["scope_rows"] == 521 and list(EXPECTED) == base["protocol"]["registered_independent_origins"],
            "Original matched localization protocol or weights changed")
    rgb = load(args.rgb/"report.json")
    require(sha(args.rgb/"report.json") == matched.RGB_REPORT
            and sha(args.rgb/"source-audit.json") == rgb["source_audit_sha256"], "Original RGB cohort changed")
    by_seed = {r["source_seed"]: r for r in load(args.rgb/"source-audit.json")["originals"]}
    sources = []
    for seed in EXPECTED:
        src = args.capture_root/f"th07-true-color-contact-replay-{seed}-qualified"
        row = matched.unpack(src, by_seed[seed], args.pilot if seed in (21770621, 21770622) else args.expansion)
        original = next(r for r in base["signed_source_audit"] if r["seed"] == seed)
        require(original == row["custody"], "A compact RGB fold changed the original target roster")
        add_compact(row, src)
        sources.append(row)
    args.output.mkdir()
    protocol = dict(role="original TRAIN-only matched color diagnostic", originals=list(EXPECTED),
                    input_rows=sum(len(r["ticks"]) for r in sources), code_sha256=sha(Path(__file__)),
                    original_probe_report_sha256=sha(args.base/"report.json"), original_probe_code_sha256=ORIGINAL_CODE,
                    common_models={"low_rgb":[112,96],"half_rgb":[224,192],"native_rgb":[448,384]},
                    resizing="Integer RGB area mean, half-up rounding, before computing absolute t minus t−4 difference.",
                    exact_same_source_positions_partition_optimizer=True, network_parameters=base["protocol"]["equal_parameters"],
                    updates=matched.UPDATES, device=str(device), model_only_latency=True, native_deployments=0)
    write(args.output/"protocol.json", protocol)
    print(json.dumps(dict(protocol=protocol)), flush=True)
    folds = []
    for hold in sources:
        train = [r for r in sources if r is not hold]
        base_fold = next(r for r in base["folds"] if r["held_seed"] == hold["seed"])
        result = dict(held_seed=hold["seed"], train_seeds=[r["seed"] for r in train], scope=base_fold["scope"], optimizer_history={})
        actual = hold["xy"].numpy()
        for mode in MODES:
            model, history = matched.fit(train,mode,device)
            position = matched.evaluate(model,hold,mode,device)
            for scope in result["scope"]:
                choose = np.ones(len(actual), dtype=bool) if scope == "all" else hold["ticks"]>=4000
                answer = result["scope"][scope]
                require(answer["rows"] == choose.sum(), "The compact scope differs from original fold")
                answer[mode] = matched.errors(position[choose],actual[choose])
            result["optimizer_history"][mode] = history
        print(json.dumps(result), flush=True)
        folds.append(result)
    artifacts = {}
    full_fit_history = {}
    original_weights = torch.load(args.base/"position-probe.pt", map_location="cpu", weights_only=True)
    for mode in (*MODES,"native_rgb"):
        if mode == "native_rgb":
            core = matched.CameraPosition()
            core.load_state_dict(original_weights[mode])
        else:
            core, full_fit_history[mode] = matched.fit(sources,mode,device)
        expected = PositionPixels(core.cpu().eval()).eval()
        sample = sources[0]["modes"][mode][:1].contiguous()
        export = args.output/f"{mode}-localizer.ts"
        torch.jit.script(expected).save(str(export))
        wrapper = torch.jit.load(str(export)).eval()
        with torch.inference_mode():
            torch.testing.assert_close(wrapper(sample),expected(sample),rtol=0,atol=1e-5)
        timing = {"cpu_2_thread": measure(wrapper,sample,torch.device("cpu"))}
        if device.type == "cuda":
            timing["cuda_synchronized"] = measure(wrapper,sample,device)
        height, width = sample.shape[-2:]
        artifacts[mode] = dict(file=export.name,sha256=sha(export),bytes=export.stat().st_size,
                               input="[N,2,3,H,W] uint8 RGB current frame and absolute t versus t−4 difference; no privileged fields",
                               output="[N,2] float32 x,y in original 384×448 playfield pixels",
                               bytes_per_current_frame=height*width*3, bytes_per_second_at_15_decisions=height*width*3*15,
                               measurement=timing)
    macro = {}
    for scope in ("all","late_4000"):
        sample = [r["scope"][scope] for r in folds if scope in r["scope"]]
        indices = np.random.default_rng(matched.SEED).integers(0,len(sample),size=(12000,len(sample)))
        values = {mode: np.asarray([r[mode]["radial_rmse"] for r in sample]) for mode in (*matched.MODES,*MODES)}
        comparisons = {}
        for mode, a in values.items():
            delta = a-values["native_rgb"]
            comparisons[mode] = dict(radial_rmse=float(a.mean()),mean_coordinate_mae=float(np.mean([r[mode]["mean_coordinate_mae"] for r in sample])),
                                     versus_native_rgb_rmse=float(delta.mean()), better_than_native_originals=int((delta<0).sum()),
                                     versus_native_rgb_paired_bootstrap_95=np.quantile(delta[indices].mean(1), [.025,.975]).tolist() if len(sample)>1 else None)
        macro[scope] = dict(originals=len(sample), rows=sum(r["rows"] for r in sample), contrasts=comparisons)
    report = dict(protocol=protocol, folds=folds, macro=macro, exports=artifacts, compact_full_fit_history=full_fit_history,
                  runtime_seconds=time.monotonic()-started, host_cuda=torch.cuda.get_device_name(device) if device.type=="cuda" else None)
    write(args.output/"report.json",report)
    print(json.dumps(dict(macro=macro,exports=artifacts,runtime_seconds=report["runtime_seconds"])), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("base","rgb","capture-root","pilot","expansion","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--device",default="cpu")
    run(cli.parse_args())
