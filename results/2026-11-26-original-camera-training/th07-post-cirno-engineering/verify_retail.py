"""Check the retail Stage 1 route and item counters without running the game."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct


def verified(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Unverified build: " + str(path))
    return data


def image_reader(pe):
    signature = struct.unpack_from("<I", pe, 0x3c)[0]
    if pe[signature:signature + 4] != b"PE\0\0":
        raise ValueError("Expected original PE32")
    count = struct.unpack_from("<H", pe, signature+6)[0]
    size = struct.unpack_from("<H", pe, signature+20)[0]
    image_base = struct.unpack_from("<I", pe, signature+24+28)[0]
    sections = []
    for i in range(count):
        header = signature + 24 + size + 40*i
        va, length, file_offset = struct.unpack_from("<III", pe, header+12)
        sections.append((image_base+va, length, file_offset))
    def at(va, n):
        for base, length, file_offset in sections:
            if base <= va and va+n <= base+length:
                start = file_offset + va-base
                return pe[start:start+n]
        raise ValueError(f"Address {va:#x} outside stored image")
    return at


def check(exe, script):
    pe = image_reader(verified(exe, "35467eaf8dc7fc85f024f16fb2037255f151cefda33cf4867bc9122aaa2e80ca"))
    ecl = verified(script, "c443e28b86cb20eeb7613d786c7ff667c2bd39726bf7ffbb38a3c0e354db1b40")
    marker = {0x433275: "894a24", 0x433289: "894a28", 0x433308: "895030",
              0x4333ca: "e86ba4ffff", 0x4333e0: "894a2c", 0x42d847: "d9405c",
              0x42d891: "d94068", 0x432702: "69c988020000", 0x432819: "88887c020000",
              0x4327d7: "054c020000"}
    for va, expected in marker.items():
        raw = bytes.fromhex(expected)
        if pe(va, len(raw)) != raw:
            raise ValueError(f"Retail instruction mismatch at {va:#x}")
    table = pe(0x49efa0, 32)
    offsets = struct.unpack_from("<III", ecl, 4)
    admitted = []
    anchors = []
    for index,(start,end) in enumerate(zip(offsets,offsets[1:])):
        offset=start
        while offset+8 <= end:
            tick, sub, opcode, size = struct.unpack_from("<hhHH", ecl, offset)
            if tick < 0:
                break
            if size < 8 or offset+size > end:
                raise ValueError("Invalid timeline instruction")
            if opcode in (0,2) and size == 32:
                xyz_life_drop_score = struct.unpack_from("<fffiii",ecl,offset+8)
                row = (index,tick,sub,xyz_life_drop_score[4])
                if 3107 <= tick < 5042:
                    admitted.append(row)
                if (tick,sub) in ((2667,20),(3167,19),(3531,4),(5043,31)):
                    anchors.append([*row,hex(offset)])
            offset+=size
    drops=Counter(row[-1] for row in admitted)
    assert drops == {-1:140,0:11}
    max_table_draws=(drops[-1]+2)//3
    max_blue = max(sum(table[(i+j)%32]==1 for j in range(max_table_draws)) for i in range(32))
    assert max_blue==22
    return dict(timeline_file_offsets=[hex(o) for o in offsets], anchors=anchors,
                enemy_spawns=len(admitted),drop_parameter_counts=dict(drops),blue_slots_in_table=table.count(1),
                maximum_base_table_draws=max_table_draws, maximum_base_blue_points=max_blue,
                verified_pe_instructions=len(marker))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("retail_exe",type=Path)
    cli.add_argument("ecldata1",type=Path)
    args=cli.parse_args()
    print(json.dumps(check(args.retail_exe,args.ecldata1),indent=2))
