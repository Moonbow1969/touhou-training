"""Compare actual TH07 branch outcomes, ignoring host/guest scheduling timestamps."""
import csv
import hashlib
import json
from pathlib import Path
import struct
import zlib

CAMERA_BYTES = 112 * 96 + 3 * 16 * 64
DECISION_FIELDS = ("kind","index","tick","word","spares","bombs","camera_sha256",
                   "requested","unmodified_sample")


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def first_difference(a, b, field):
    for i, (v, w) in enumerate(zip(a, b)):
        check(v == w, f"{field} differs at row {i}: {v!r} versus {w!r}")
    check(len(a) == len(b), f"{field} length differs: {len(a)} versus {len(b)}")


def camera_rows(folder):
    rows = [json.loads(line) for line in (folder/"decisions.ndjson").read_bytes().splitlines()]
    check(rows, "Empty decision trace")
    with (folder/"original-gray-hud.bin").open("rb") as f:
        for r in rows:
            if r["kind"] in (1,4):
                data = f.read(CAMERA_BYTES)
                check(len(data) == CAMERA_BYTES and digest(data) == r["camera_sha256"],"Camera digest differs")
        check(not f.read(1), "Unused camera bytes")
    return rows


def native(folder, tick):
    n = folder/"native"
    check((n/"worker-exit.txt").read_text().strip()=="0","Original worker did not complete")
    journal = (n/"events.bin").read_bytes()
    out = [bytearray(), bytearray()]
    pos = count = 0
    while pos < len(journal):
        seq, lane, size = struct.unpack_from("<III",journal,pos)
        check(seq == count and lane in (0,1) and 0 < size <= 256,"Invalid native journal")
        end = pos+12+size
        check(zlib.crc32(journal[pos:end]) == struct.unpack_from("<I",journal,end)[0],"Native CRC differs")
        out[lane].extend(journal[pos+12:end])
        pos, count = end+4, count+1
    check(int((n/"archive.sealed").read_text())==count,"Native journal unsealed")
    for buf, name in zip(out, ("native-input.csv","applied.csv")):
        full = (n/name).read_bytes()
        check(full.split(b"\n",1)[1] == buf,"CSV differs from journal " + name)
    records = list(csv.DictReader((n/"native-input.csv").read_text().splitlines()))
    applied = list(csv.DictReader((n/"applied.csv").read_text().splitlines()))
    words = (n/"record-stage1.bin").read_bytes()
    end = int(records[-1]["tick"])
    check(len(words) >= 44 + (end+1)*4, "Incomplete native word table")
    controls = [struct.unpack_from("<H",words,44+4*t)[0]&247 for t in range(end+1)]
    events=[]
    prev=None
    for r in records:
        t=int(r["tick"])
        if t < tick:
            continue
        check(int(r["stage"])==1 and int(r["stageclock"])==t and int(r["continues"])==0,"Original stage changed")
        check(controls[t] == (int(r["record_slot"])&247) and controls[t-1]==(int(r["previous_slot"])&247),
              "Native word and previous slot differ")
        state=tuple(int(r[k]) for k in ("stage","rank","shot","retry","continues","lives","bombs","misses","bombs_used"))
        if prev != state:
            events.append((t,state))
        prev=state
    applied = [tuple(int(r[k]) for k in ("sequence","camera_tick","applied_tick","requested_word","frozen_tick"))
               for r in applied if int(r["camera_tick"])>=tick]
    check(events and applied, "No physical pivot evidence")
    return controls[tick:end+1],events,applied


def compare(actual, expected, pivot):
    idx,tick=pivot["index"],pivot["tick"]
    def suffix(path):
        rows=[r for r in camera_rows(path) if r["index"]>=idx]
        check(rows[0]["tick"]==tick and rows[0]["camera_sha256"]==pivot["camera_sha256"],"Wrong intervention camera")
        check(rows[-1]["kind"] in (2,4), "Unknown original endpoint")
        check([r['index'] for r in rows]==list(range(idx,idx+len(rows))),"Noncontiguous original decisions")
        return [tuple(r.get(k) for k in DECISION_FIELDS) for r in rows]
    a,b=suffix(actual),suffix(expected)
    first_difference(a,b,"Camera, stock and sampled four-head command")
    left,right=native(actual,tick),native(expected,tick)
    for k,x,y in zip(("Original consumed masks","Native event counters","Original applied/frozen clock"),left,right):
        first_difference(x,y,k)
    return dict(verified=True,pivot_tick=tick,pivot_index=idx,terminal_packet=a[-1][0],last_tick=a[-1][2],
                suffix_decisions=len(a)-1,consumed_native_ticks=len(left[0])-1,
                native_events=left[1],native_event_journal_sha256=digest((actual/"native/events.bin").read_bytes()))
