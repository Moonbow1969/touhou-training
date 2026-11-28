"""Audit actual original key and first-contact tapes separately from passive location coverage."""
import argparse
import csv
import hashlib
import io
import json
import struct
import tarfile
import zlib
from pathlib import Path

import numpy as np

from verify_route import Source


def read_journal(get):
    raw = get('events.bin')
    start = 0
    lane_rows = [[], []]
    sequence = 0
    while start < len(raw):
        index, lane, length = struct.unpack_from('<III', raw, start)
        assert index == sequence and lane in (0, 1) and 0 < length < 256
        stop = start + 12 + length
        checksum, = struct.unpack_from('<I', raw, stop)
        assert zlib.crc32(raw[start:stop]) == checksum
        lane_rows[lane].append(raw[start+12:stop])
        sequence += 1
        start = stop + 4
    assert start == len(raw) and sequence == int(get('archive.sealed'))
    out = []
    for name, rows in zip(('native-input.csv', 'applied.csv'), lane_rows):
        header, body = get(name).split(b'\n', 1)
        assert body == b''.join(rows)
        out.append([{k: int(v) for k, v in row.items()}
                    for row in csv.DictReader((header+b'\n'+body).decode().splitlines())])
    return sequence, *out


def audit(path):
    with path.open('rb') as file:
        digest = hashlib.file_digest(file, 'sha256').hexdigest()
    assert digest == '7414ec6fe7616c785feafec79a7449412ee758ef3a520b3f5afc2842190a3b19'
    source = Source(path)
    anchor = source.json('pivot.json')['tick']
    branches = {}
    snapshots = {}
    for name in source.json('registration.json')['branch_order']:
        with tarfile.open(fileobj=io.BytesIO(source.read(name+'/raw.tgz'))) as archive:
            def get(entry):
                return archive.extractfile('./'+entry).read()
            count, live, acknowledgments = read_journal(get)
            original = np.frombuffer(get('practice-record-prefix.bin')[44:], '<u2').reshape(-1,2)
            native = np.frombuffer(get('phase-native.bin'), '<i4').reshape(-1,25)
        rows, cameras = source.camera(name)
        endpoint = rows[-1]['tick']
        decisions = rows[:-1]
        assert [r['tick'] for r in decisions] == list(range(anchor, endpoint, 4))
        assert len(original) == endpoint+1
        active = {r['camera_tick']: r for r in acknowledgments if anchor <= r['camera_tick'] < endpoint}
        assert len(active) == len(decisions)
        for sample in decisions:
            tick = sample['tick']
            req = sample['applied_mask']
            ack = active[tick]
            assert ack['camera_tick'] == ack['applied_tick'] == ack['frozen_tick']
            assert ack['requested_word'] == req
            assert np.all(original[tick+1:tick+5,0] == req)
        known = (native[anchor:endpoint+1,23] == 1) & (native[anchor:endpoint+1,24] == 0)
        missing = (np.flatnonzero(~known)+anchor).tolist()
        contacts = (np.flatnonzero(original[anchor+1:endpoint+1,1] & 2)+anchor+1).tolist()
        branches[name] = dict(journal_records_crc_verified=count, actions=len(decisions),
                              verified_consumed_slots=endpoint-anchor, first_tick=anchor,
                              endpoint_tick=endpoint, native_contact_bit_ticks=contacts,
                              missing_passive_ticks=missing, end_stock=[rows[-1]['spares'],rows[-1]['bombs']])
        if name in ('natural', 'fixed-natural-tape'):
            snapshots[name] = (native[anchor:endpoint+1].copy(),original[anchor:endpoint+1].copy(),cameras.copy())
        if name == 'move-up':
            assert missing == [2461] and contacts == [] and endpoint == anchor+160
            assert rows[-1]['endpoint'] == 'horizon' and rows[-1]['kind']==1
            assert all(native[t,9] == 0 and list(native[t,5:8]) == [1,2,1] for t in (2460,2462,2528))
            assert not any(r['tick']==2461 for r in live)
            assert any(r['tick']==2462 and r['previous_word']==r['previous_slot']==145 for r in live)
            assert list(map(int,original[2461]))==[145,0]
            branches[name].update(transition_ack=active[2460], live_after=[r for r in live if r['tick']==2462][:1],
                                  true_record_neighborhood=[{'tick':t,'input':int(original[t,0]),'events':int(original[t,1]),
                                  'passive_state':int(native[t,9]) if t!=2461 else None,
                                  'passive_xy_bits':native[t,21:23].tolist() if t!=2461 else None}
                                  for t in range(2458,2466)],
                                  missing_tick_pose_and_state=None, endpoint='right_censored_no_contact_H160')
    n,keys,pics=snapshots['natural']
    m,other,second=snapshots['fixed-natural-tape']
    assert np.array_equal(n,m) and np.array_equal(keys,other) and np.all(n[:,23]==1) and np.all(n[:,24]==0)
    duplicate=dict(native_state_and_key_event_rows=len(n),cameras=len(pics),
                   gray_identical=int(np.all(pics[:,:10752]==second[:,:10752],axis=1).sum()),
                   rgb_identical=int(np.all(pics[:,13824:46080]==second[:,13824:46080],axis=1).sum()))
    return dict(seed=21772154,source_sha256=digest,registered_strict_passes=4,physical_branches=branches,
                immutable_control_duplicate=duplicate,scientific_labels=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    print(json.dumps(audit(parser.parse_args().archive),indent=2))
