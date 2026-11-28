"""Attribute replay X input to the measured retail Bomb counter and on-screen inventory."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np

def read(p):
    return json.loads(p.read_bytes())

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def emit(p, x):
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    tmp.replace(p)

def verify(p, out, protocol, en):
    """Check immutable decoded keys, a same-tick native stock trace and causal camera rows."""
    if not __debug__:
        raise RuntimeError('Source verification requires ordinary Python with assertions enabled')
    a = read(en)['roles'][0]
    slot = a['id']
    receipt = read(p / 'source-audit.json')
    assert receipt['admitted'] and receipt['protocol_sha256'] == sha(en) and (receipt['role'] == 'train')
    if sha(p / 'positions.npz') != receipt['artifacts_sha256']['positions.npz']:
        raise ValueError('Decoded replay file differs from the sealed camera receipt')
    if a['original_sha256'] != receipt['original_replay_sha256']:
        raise ValueError('Per-player enrollment names a different source replay')
    with np.load(p / 'positions.npz', allow_pickle=False) as z:
        k = z['stage_replay_words'].astype(int)
        tt = z['native_tick']
        j = z['causal_pair_rows']
        lt = tt[j]
        actions = z['action_next_fourheads']
        ss = z['retail_stage_start_snapshot']
    on = np.flatnonzero(np.diff((k >> 1 & 1).astype('i4'), prepend=0) > 0)
    assert on.tolist() == a['x_rising_native_input_indices']
    raw = np.loadtxt(p / 'inventory-native.csv', delimiter=',', skiprows=1, dtype=np.int64)
    assert np.all(np.diff(raw[:, 0]) > 0)
    scope = raw[(raw[:, 0] >= 2) & (raw[:, 0] <= len(k)) & (raw[:, 7] == 1) & (raw[:, 8] == 0) & (raw[:, 9] == 0) & (raw[:, 10] > 0)]
    # On this retail viewer, a native tick t consumed replay word t-1.
    aligned = scope[(scope[:, 1] == k[scope[:, 0] - 1]) & (scope[:, 2] == k[scope[:, 0] - 2])]
    assert len(aligned) > 0.94 * len(scope)
    assert np.all((aligned[:, 3:5] >= 0) & (aligned[:, 3:5] <= 8)) and np.all(np.diff(aligned[:, 5:7], axis=0) >= 0)
    initial = aligned[0]
    last = aligned[-1]
    assert initial[0] <= 16 and last[0] >= receipt['native_tick_range'][1] - 16
    assert initial[3:5].tolist() == [int(ss[35]), int(ss[36])] and initial[5] == 0 and (initial[6] == 0)
    states = {int(row[0]): row for row in aligned}
    # Signed native addresses produce integer counters, stocks, and misses.
    changes = np.flatnonzero(np.diff(aligned[:, 5]) > 0) + 1
    cts = []
    for ix in changes:
        prev = aligned[ix - 1]
        after = aligned[ix]
        cts.append(dict(first_previous_tick=int(prev[0]), first_changed_tick=int(after[0]), spent_change=int(after[5] - prev[5]), before_bombs=int(prev[4]), after_bombs=int(after[4]), before_misses=int(prev[6]), after_misses=int(after[6])))
    events = []
    for kk, index in enumerate(on):
        event = int(index) + 1
        found = [c for c in cts if event - 1 <= c['first_changed_tick'] <= event + 7]
        pre = [states[x] for x in range(event - 4, event) if x in states]
        post = [states[x] for x in range(event + 4, event + 9) if x in states]
        continuous = all((t in states for t in range(event - 1, event + 7)))
        direct = event in states and states[event][1] & 2 and (not states[event][2] & 2)
        cls = 'unknown'
        if pre and post and bool(direct) and (len(found) == 1) and (found[0]['spent_change'] == 1) and (found[0]['before_bombs'] - found[0]['after_bombs'] == 1) and (found[0]['before_misses'] == found[0]['after_misses']) and (found[0]['first_changed_tick'] - found[0]['first_previous_tick'] <= 2):
            cls = 'verified_native_bomb_spend'
        elif pre and post and bool(direct) and continuous and (not found) and (pre[-1][5] == post[-1][5]):
            cls = 'verified_X_without_native_bomb_spend'
        rows = np.flatnonzero((lt <= index) & (lt + 3 >= index))
        assert all(actions[rows, 3] == 1) and len(rows) <= 1
        events.append(dict(source_input_index=int(index), native_first_consumed_tick=event, original_direct_current_previous_edge=bool(direct), activation_class=cls, continuous_native_neighborhood=continuous, spend_counter_transitions=found, bomb_stock_before=int(pre[-1][4]) if pre else None, bomb_stock_after=int(post[-1][4]) if post else None, fit_row=rows.tolist(), strict_pre_action_camera_tick=lt[rows].tolist()))
    # A missing timeline segment has an unknown physical label, even with known replay input.
    slot_map = np.full(len(lt), -1, dtype=np.int8)
    usable = np.zeros(len(lt), dtype=bool)
    for i, t in enumerate(lt.tolist()):
        if actions[i, 3] == 0:
            if all((q in states for q in range(t, t + 5))) and states[t][5] == states[t + 4][5]:
                slot_map[i] = 0
                usable[i] = True
    for e in events:
        if len(e['fit_row']) and e['activation_class'] != 'unknown':
            i = e['fit_row'][0]
            slot_map[i] = int(e['activation_class'] == 'verified_native_bomb_spend')
            usable[i] = True
    np.savez_compressed(out / 'native-bomb-labels.npz', aligned_camera_rows=j, pre_action_tick=lt, human_requested_X=actions[:, 3], actual_native_bomb_spend=slot_map, verified_actual_spend_label=usable)
    known_spend = [e for e in events if e['activation_class'] == 'verified_native_bomb_spend']
    lost = [e for e in known_spend if not e['fit_row']]
    report = dict(role='train', author=a['author'], native_name=a['native_name'], source_id=slot, source=a['source'], source_replay_sha256=a['original_sha256'], enrollment_sha256=sha(en), base_protocol_sha256=sha(protocol), camera_admission_sha256=sha(p / 'source-audit.json'), native_log_sha256=sha(p / 'inventory-native.csv'), labels_file_sha256=sha(out / 'native-bomb-labels.npz'), first_native_tick=int(initial[0]), last_native_tick=int(last[0]), initial_spares=int(initial[3]), initial_bombs=int(initial[4]), final_spares=int(last[3]), final_bombs=int(last[4]), total_native_misses=int(last[6]), total_native_bomb_spent=int(last[5]), source_X_onsets=len(on), native_key_aligned_samples=len(aligned), native_inventory_samples=len(scope), camera_rows=receipt['rows'], causal_training_windows=len(j), stock_confirmed_onsets=len(known_spend), known_X_non_spends=sum((e['activation_class'] == 'verified_X_without_native_bomb_spend' for e in events)), unverified_onsets=sum((e['activation_class'] == 'unknown' for e in events)), usable_requested_X_positive=int(actions[:, 3].sum()), usable_native_spend_positive=int(np.count_nonzero(slot_map == 1)), true_spends_without_exact_training_image=len(lost), usable_physical_training_rows=int(usable.sum()), raw_spend_events=cts, source_x_events=events, interpretation='Start resource option measured from original replay memory and validated against retail stage start snapshot. Some receipts have non-default initial spare lives. Only direct native pressed edge plus bounded stock/counter step and stable misses is accepted as an actual spend. Source X and physical spend are separate labels. Unknown physical labels are -1. Case ends at original Stage 2 transition after completing Stage 1; final resource here refers to last measured Stage 1 sample.')
    emit(out / 'resource-proof.json', report)
    print(a['author'], report['initial_spares'], report['initial_bombs'], len(on), len(known_spend), report['usable_native_spend_positive'], flush=True)
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=Path, required=True, help='Unpacked immutable source ZIP')
    parser.add_argument('--protocol', type=Path, required=True, help='Published project protocol.json')
    parser.add_argument('--output', type=Path, required=True, help='New output directory for the rerun')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    verify(args.case, args.output, args.protocol, args.case / 'per-source-registration.json')
