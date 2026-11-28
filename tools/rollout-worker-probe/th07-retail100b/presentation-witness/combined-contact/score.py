"""Validate the bytes actually read by the ordinary actor before original inference."""
import argparse,csv,io,json,tarfile,zlib
from collections import Counter
from pathlib import Path
import numpy as np
from verify_retry_source import REC,digest,load,nums,require,save,score as audit_wire

def percentiles(values):
    return np.round(np.quantile(values,[0,.5,.9,.99,1]),4).tolist() if values else []

def runtime(source):
    physical=load(source/'verified.json')
    ticks=nums((source/'native-input.csv').read_bytes())
    first,last=ticks[0],ticks[-1]
    return dict(total_actions=physical['actions'],terminal_tick=physical['terminal_observed_tick'],whole_wall_s=physical['wall_seconds'],native_ticks_per_s=(last['tick']-first['tick'])*1e9/(last['ns']-first['ns']),whole_ticks_per_s=last['tick']/physical['wall_seconds'],observer_p999_upper_ms=physical['observer_p999_upper_ms'])

def score(study,previous,seed):
    out=study/"scores"/str(seed);out.mkdir(parents=True,exist_ok=True)
    audit_wire(study,seed,out)
    plan=load(study/'protocol.json');cfg,=[r for r in plan['lanes'] if r['seed']==seed];p=study/'raw'/f"{cfg['seed']}-parent"
    primary=load(out/'continuous-result.json')
    member=load(p/'display-custody.json')['members']
    data={}
    with tarfile.open(p/'display-source.tar.gz','r|gz') as archive:
        for f in archive:
            n=f.name.removeprefix('./')
            if f.isfile() and n in ('display-receipts.bin','frames.z','ordinary-action-deadlines.json','traffic.csv','drawable-binding.csv'):
                data[n]=archive.extractfile(f).read();require(digest(data[n])==member[n],n)
    # Replay native/wire associations independent of the actor. A digest must match
    # the actual immutable receipt, complete gray/HUD and confirmed server read.
    bind,=nums(data['drawable-binding.csv']);wire={};j=-1
    for v in nums(data['traffic.csv']):
        if (v['kind'],v['window'],v['client'],v['source_segment_or_serial'])==(2,bind['child'],bind['client'],bind['segment']) and v['width']==640 and v['height'] in (480,512):
            if v['client_seq']==bind['first_request']:j=0
            elif j>=0:j+=1
            render=v['client_seq']
        if j>=0 and (v['kind'],v['window'],v['client'],v['width'],v['height'])==(1,bind['target'],bind['reader_client'],640,464):wire[(j,v['client_seq'])]=render
    native={}
    for row in nums((p/'native-input.csv').read_bytes()):
        if row['stage']==1 and not row['retry'] and row['stageclock']==row['tick'] and (row['word'],row['previous_word'])==(row['record_slot'],row['previous_slot']):
            native[row['tick']]=(row['word'],row['previous_word'])
    packets={};first={}
    for m in REC.iter_unpack(data['display-receipts.bin']):
        ordinal=m[0];t=m[4];retry,same,failed,size=m[19:23];offset=m[23]
        if failed or not size:continue
        require(wire[(ordinal,m[3])]==m[2],"uncertified write")
        raw=zlib.decompress(data['frames.z'][offset:offset+size]);require(len(raw)==13824,'gray+HUD')
        if not retry:first[ordinal]=raw
        if retry and (not same or first.get(ordinal)!=raw):continue
        if not (m[8]==m[13]==1 and t==m[9] and t%4==3 and m[5]==m[10]==1 and m[6:8]==m[11:13]==native.get(t)):continue
        packets[digest(REC.pack(*m)+raw)]=(m,digest(raw[:10752]))
    commands=json.loads(data['ordinary-action-deadlines.json'])['commands'];rows=[];hist=Counter();lat=[];lead=[];capture_age=[];read_before=[];mode=Counter()
    for c in commands:
        tick=c['native_tick'];r=c['external_ack'];status=r['status']
        require(r['slot']==((tick-1)//4)%4 and r['expected_read_tick']==tick-1 and r['start_ns']<=r['complete_ns']<=c['before_inference_ns']<=c['action_send_monotonic_ns'],"forward deadline")
        duration=(r['complete_ns']-r['start_ns'])/1e6;lat.append(duration);hist[status]+=1
        row=dict(tick=tick,status=status,consumer_ms=duration)
        if status=='observed':
            h=r['packet_sha256'];require(h in packets,'consumer packet failed independent source replay');m,g=packets[h]
            require((r['ordinal'],r['wire_read_sequence'],r['retry'],r['native_read_tick'])==(m[0],m[3],m[19],tick-1) and m[24]<=r['complete_ns'],'actual immutable packet')
            row.update(ordinal=m[0],retry=bool(m[19]),packet_sha256=h,gray_equal=g==c['old_gray_sha256'],physical_read_to_forward_ms=(c['before_inference_ns']-m[17])/1e6,ack_to_forward_ms=(c['before_inference_ns']-r['complete_ns'])/1e6,producer_to_forward_ms=(c['before_inference_ns']-m[24])/1e6)
            mode['reread' if m[19] else 'single_read']+=1
            hist['gray_different']+=not row['gray_equal'];lead.append(row['ack_to_forward_ms']);capture_age.append(row['physical_read_to_forward_ms']);read_before.append(row['producer_to_forward_ms'])
        else:
            require('packet_sha256' not in r,'unavailable used');row['found_native_tick']=r.get('native_read_tick')
        rows.append(row)
    ok={r['tick'] for r in rows if r['status']=='observed'}
    pure={r['tick'] for r in rows if r['status']=='observed' and not r['retry']}
    ractual=runtime(p);rbase=runtime(previous/'raw/21770613-parent')
    save(out/'actor-ack-windows.json',rows)
    save(out/'actor-ack-result.json',dict(seed=cfg['seed'],role=cfg['role'],action_input="Original parent used only legacy input. External packet observation was strictly passive.",
        all_registered_decisions=len(commands),independently_observed_by_actor=len(ok),availability=len(ok)/len(commands),paired_current_previous=len(ok & {k+4 for k in ok}),status=hist,received=mode,
        stable_rereads_seen_at_ticks=sorted(ok-pure),first_600_accepted=sum(r['tick']<=2528 and r['status']=='observed' for r in rows),first_600_eligible=sum(r['tick']<=2528 for r in rows),
        quantiles_order=['min','p50','p90','p99','max'],consumer_open_read_check_hash_ms=percentiles(lat),consumer_ack_to_actual_inference_ms=percentiles(lead),original_read_end_to_inference_ms=percentiles(capture_age),producer_pixel_flush_to_inference_ms=percentiles(read_before),
        actual_runtime=ractual,prior_independent_passive_original_runtime=rbase,stage2=primary['stage2'],initial_stock=[primary['first_native']['lives'],primary['first_native']['bombs']],final_stock=[primary['last_native']['lives'],primary['last_native']['bombs']],misses=primary['last_native']['misses'],bombs_spent=primary['last_native']['bombs_used'],continues=primary['continues'],outcome=primary['whole_credit']['outcome'],raw_bytes=primary['raw_bytes'],underlying_display_sha256=primary['package_sha256'],per_window_sha256=digest((out/'actor-ack-windows.json').read_bytes())))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('previous',type=Path);a=p.parse_args();score(a.study,a.previous)
