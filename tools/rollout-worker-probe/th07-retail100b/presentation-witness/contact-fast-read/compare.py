"""Report separately the two independent ordinary games on each fixed physical host."""
from pathlib import Path
import argparse,json
from verify_retry_source import load,save

def run(study):
    first=load(study.parent.joinpath('th07-ordinary-contact-ack-pilot','joint-summary.json'))['originals']
    second=load(study.joinpath('joint-summary.json'))['originals'];rows=[]
    for b in second:
        a,=[x for x in first if x['host']==b['host']]
        def slim(x):
            return dict(seed=x['seed'],received=x['ack'],requested=x['opportunities'],availability=x['ack_coverage'],losses=x['misses'],bombs_spent=x['bombs_spent'],final_stock=x['final_stock'],stage2=x['stage2'],real_active_ticks_per_s=x['actual']['native_ticks_per_s'],consumer_ack_ms_p50=x['ack_latency_ms'][1],consumer_ack_ms_p99=x['ack_latency_ms'][3],individual_precontact=x['precontact'],contacts=len(x['direct_contacts']))
        rows.append(dict(host=b['host'],prior=slim(a),new=slim(b),coverage_point_difference=b['ack_coverage']-a['ack_coverage'],native_speed_ratio=b['actual']['native_ticks_per_s']/a['actual']['native_ticks_per_s']))
    save(study/'independent-host-comparison.json',dict(design='Different fresh original per host, both driven by the same frozen parent. Uncontrolled starting RNG and exposure; changes describe measured dates, not a randomized estimate of correction.',originals=rows))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study',type=Path);run(p.parse_args().study)
