"""Summarize clock-bracketed RGB fidelity across independently verified original replays."""
import argparse
import hashlib
import json
from pathlib import Path

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def summarize(studies):
    rows=[]
    for study in studies:
        report=json.loads((study/'verified.json').read_bytes())
        audit=json.loads((study/'unfiltered-input-audit.json').read_bytes())
        release=json.loads((study/'release.json').read_bytes())
        assert report['source_archive_sha256']==audit['source_sha256']
        assert report['frame_index_sha256']==sha(study/'frame-index.json')
        contacts=[w for w in report['windows'] if w['kind']=='contact']
        controls=[w for w in report['windows'] if w['kind']=='control']
        rows.append(dict(seed=report['source_seed'],game_sha256=report['game_build_sha256'],replay_sha256=report['official_replay_sha256'],
                release=release,verification_sha256=sha(study/'verified.json'),gate_audit_sha256=sha(study/'unfiltered-input-audit.json'),
                collected=len(contacts),verified_contacts=sum(w['original_and_replay_center_verified'] for w in contacts),
                verified_controls=sum(w['original_and_replay_center_verified'] for w in controls),
                original_stock_onsets=[[w['at']['spares'],w['at']['bombs']] for w in contacts],
                accepted=report['eligible_inside_scientific_windows'],expected=report['total_expected_inside_scientific_windows'],
                accepted_with_guards=report['eligible_rgb_frames'],distinct_rgb=report['timing']['distinct_rgb_sha256'],
                adjacent_duplicates=report['timing']['identical_adjacent_rgb'],adjacent_pairs=report['timing']['adjacent_tick_pairs'],
                native_ticks_per_second=report['timing']['native_ticks_per_second'],native_wall_seconds=report['timing']['native_wall_seconds'],
                missing_ticks=[t for w in report['windows'] for t in w['missing_or_unqualified']],
                precontact_expected=24*len(contacts),precontact_accepted=sum(sum(t not in w['missing_or_unqualified'] for t in range(w['center']-24,w['center'])) for w in contacts),
                mismatched_camera_gate_words=audit['stable_saved_gate']['disagree'],all_seen_words=audit['all_replay_rows_against_record'],
                controls_invulnerable=sum(w['at']['state']==3 for w in controls)))
    assert len({r['seed'] for r in rows})==len({r['replay_sha256'] for r in rows})==len(rows)
    totals={k:sum(r[k] for r in rows) for k in ('collected','verified_contacts','verified_controls','accepted','expected','accepted_with_guards','adjacent_duplicates','adjacent_pairs','precontact_expected','precontact_accepted','controls_invulnerable','mismatched_camera_gate_words')}
    totals['distinct_rgb_across_all_cases']=len({f['sha256'] for s in studies for f in json.loads((s/'frame-index.json').read_bytes()) if f['valid']})
    return {'rows':rows,'total':totals}

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('destination',type=Path);ap.add_argument('studies',type=Path,nargs='+');a=ap.parse_args()
    result=summarize(a.studies)
    a.destination.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(json.dumps(result['total']))
