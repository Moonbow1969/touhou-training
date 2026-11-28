"""Audit CRC-valid prefixes of technical failures from the fixed TH07 movement pilot."""

import argparse
import re
from pathlib import Path
import struct
import zlib

import numpy as np

from scripts.score_th07_held_practice import load, save
from scripts.score_th07_stage1_movement_native import PROTOCOL
from scripts.th07_retail_fragment_intake import require, sha, table


def partial_journal(folder):
    evidence = [(folder / name).read_bytes().splitlines(keepends=True)[1:] for name in ("native-input.csv", "applied.csv")]
    data = (folder / "events.bin").read_bytes()
    counts = [0, 0]
    index, position = 0, 0
    stop = None
    while position + 16 <= len(data):
        seq, lane, size = struct.unpack_from("<III", data, position)
        if seq != index or lane not in (0, 1) or not 0 < size < 256:
            stop = "invalid_next_record_header"
            break
        end = position + 12 + size
        if end + 4 > len(data):
            stop = "incomplete_next_record"
            break
        if zlib.crc32(data[position:end]) != struct.unpack_from("<I", data, end)[0]:
            stop = "next_crc_mismatch"
            break
        if counts[lane] >= len(evidence[lane]) or data[position+12:end] != evidence[lane][counts[lane]]:
            stop = "next_csv_bytes_do_not_match"
            break
        position = end + 4
        index += 1
        counts[lane] += 1
    return dict(complete_crc_records=index, dangling_journal_bytes=len(data) - position,
                crc_native_rows=counts[0], crc_applied_rows=counts[1], first_unverified_journal_reason=stop)


def audit(study, destination, *, persistence_protocol=None):
    protocol_sha256 = PROTOCOL if persistence_protocol is None else persistence_protocol
    budget_ms = 500 if persistence_protocol is None else 1500
    require(sha(study / "protocol.json") == protocol_sha256, "Wrong original movement study")
    final = load(study / "independent-results.json")
    require(final["protocol_sha256"] == protocol_sha256, "The scored study differs from the original enrollment")
    measured = []
    for case in final["unknown_originals"]:
        folder = study / "raw" / case
        transfer = load(folder / "source-transfer.json")
        record = dict(seed=transfer["seed"], arm=transfer["arm"], role="held",
                      source_transfer_sha256=sha(folder / "source-transfer.json"), original_terminal_status="unknown")
        names = ("native-input.csv", "controls.csv", "applied.csv", "events.bin", "execution.log")
        if not all(name in transfer["member_sha256"] for name in names):
            measured.append(record)
            continue
        require(all(sha(folder / name) == transfer["member_sha256"][name] for name in names), "Technical prefix source changed")
        log = (folder / "execution.log").read_text(encoding="utf-8", errors="replace")
        match = re.search(r"^RuntimeError: Native actor short read (\d+)/(\d+), return (\d+)$", log, re.MULTILINE)
        counts = partial_journal(folder)
        native, control, applied = (table(folder / name) for name in names[:3])
        live = native[:counts["crc_native_rows"]]
        live = live[(live["flags"] & 4) != 0]
        if len(live):
            last = live[-1]
            record["last_crc_observed_playable"] = dict(stage=int(last["stage"]), native_tick=int(last["tick"]),
                                                        retry=int(last["retry"]), spare_bombs=[int(last["lives"]), int(last["bombs"])],
                                                        misses=int(last["misses"]), bombs_used=int(last["bombs_used"]))
        record.update(counts, host_protocol_error=list(map(int, match.groups())) if match else None,
                      sampled_controls_rows=len(control), original_applied_rows=len(applied),
                      native_terminal_file_present=(folder / "finished-game.json").is_file())
        if len(native):
            record["last_raw_observer_tick"] = int(native[-1]["tick"])
        if len(control) >= 2:
            control_gap = float(np.diff(control["wall_s"][-2:])[0] * 1000)
            camera_gap = float(np.diff(control["camera_ns"][-2:])[0] / 1e6)
            record.update(last_sampled_tick=int(control[-1]["tick"]), last_inter_request_gap_ms=control_gap,
                          last_inter_camera_gap_ms=camera_gap, request_gap_minus_camera_gap_ms=control_gap - camera_gap)
        if len(applied):
            record["last_applied_tick"] = int(applied[-1]["applied_tick"])
        measured.append(record)
    save(destination, dict(role="held", protocol_sha256=protocol_sha256, assessments=measured,
                           scope=("CRC-valid original evidence before an unsealed technical exit. A sampled request without the "
                                  "corresponding original application does not establish consumption. Code 21 denotes failure to "
                                  f"receive a request during the original worker's {budget_ms} ms poll. The interval difference does not "
                                  "attribute delay to CPU inference or a particular transport layer.")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--persistence-protocol", "--locomotion-protocol", "--parent-locomotion-protocol", dest="persistence_protocol")
    audit(**vars(cli.parse_args()))
