from pathlib import Path
import argparse,gzip,hashlib,json,struct
import numpy as np
from PIL import Image
args=argparse.ArgumentParser(description="Verify a signed short dual-resolution human replay engineering capture")
args.add_argument("--study",type=Path,required=True,help="root containing protocol.json")
args.add_argument("--source-case",type=Path,required=True,help="extracted original engineering case")
args.add_argument("--reference-case",type=Path,required=True,help="extracted signed 96x112 reference training archive")
opt=args.parse_args()
d=opt.study;a=opt.source_case;prior=opt.reference_case
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def img(p,h,w):return np.frombuffer(gzip.decompress(p.read_bytes()),np.uint8).reshape(-1,h,w)
def dist_ms(ns):
    qs=np.percentile(ns/1e6,[50,95,99,100])
    return {key:float(value)for key,value in zip(['p50_ms','p95_ms','p99_ms','max_ms'],qs)}
def main():
    proto=read(d/'protocol.json');cap=read(a/'capture.json');assert proto['role']=='engineering'and cap['sha256']==proto['roles'][0]['original_sha256']
    hashes={s.split()[1]:s.split()[0]for s in (a/'build.sha256').read_text().splitlines()};assert hashes['th07.exe']==proto['executable_sha256']and hashes['th07.dat']==proto['data_sha256']
    low=img(a/'gray.raw.gz',112,96); high=img(a/'gray-192.raw.gz',224,192)
    meta=np.loadtxt(a/'clock.csv',delimiter=',',dtype=np.int64);times=np.loadtxt(a/'timing.csv',delimiter=',',dtype=np.int64);t,word,prev,marked,stage,game_t,flags,cursor,stage_base,manager=meta.T
    assert len(t)==len(low)==len(high)==len(times)==256 and np.array_equal(t,times[:,0])
    assert t[0]<=12 and np.all((t%4)==0)and np.all(np.diff(t)>0)and np.all(stage==1)and np.all(flags==12)and np.all(cursor-stage_base==44+4*t)
    with np.load(prior/'positions.npz',allow_pickle=False)as z:
        words=z['stage_replay_words'];ot=z['native_tick']
    assert np.array_equal(word,words[t-1]) and np.array_equal(prev,words[t-2]) and np.all(t==game_t)
    audit=[];refs=[]
    with gzip.open(a/'crop-witness.bgra.gz','rb')as f:
        while b:=f.read(4):
            clock=struct.unpack('<I',b)[0];i=int(np.flatnonzero(t==clock)[0]);raw=f.read(384*448*4)
            full=Image.frombytes('RGB',(384,448),raw,'raw','BGRX')
            for frame,geom in [(low[i],(96,112)),(high[i],(192,224))]:
                expected=np.asarray(full.convert('L').resize(geom,Image.Resampling.BOX))
                assert np.array_equal(frame,expected),(clock,geom,np.max(np.abs(expected.astype(int)-frame)))
            audit.append(dict(row=i,tick=clock,source_crop_sha256=hashlib.sha256(raw).hexdigest(),both_exact=True));refs.append(full)
    assert [x['row']for x in audit]==proto['registered_rgb_crops']
    matched,ii,jj=np.intersect1d(t,ot,return_indices=True); oldlo=img(prior/'gray.raw.gz',112,96)[jj]
    dif=np.abs(oldlo.astype(np.int16)-low[ii].astype(np.int16)); per_frame=np.max(dif,axis=(1,2))
    hr2lr=np.array([np.asarray(Image.fromarray(im).resize((96,112),Image.Resampling.BOX))for im in high])
    rebox=np.abs(hr2lr.astype(np.int16)-low.astype(np.int16));sct,a0,b0,c0,convert,witness,write=times.T
    by={}
    for name,elapsed in [('x11_image',b0-a0),('native_bracket',c0-b0),('both_resolutions',convert-c0),('compression_and_record_io',write-witness),('end_to_end_including_witness',write-a0)]:
        by[name]=dist_ms(elapsed)
    m=marked==0;by['normal_row_end_to_end']=dist_ms((write-a0)[m]);by['five_cropped_witness_times']=dist_ms((witness-convert)[~m])
    rate=(len(t)-1)/((a0[-1]-a0[0])/1e9);loby=(a/'gray.raw.gz').stat().st_size;hiby=(a/'gray-192.raw.gz').stat().st_size
    costs=[dict(frames=f,projected_low_mb=loby/256*f/1e6,projected_high_increment_mb=hiby/256*f/1e6,projected_pair_mb=(loby+hiby)/256*f/1e6)for f in [24667,50000,100000]]
    stride=np.diff(t);coverage=(t[-1]-t[0])//4+1
    consecutive4=np.convolve((np.diff(t)==4).astype(int),np.ones(3,dtype=int),'valid')==3
    stats=dict(role='engineering',author=proto['roles'][0]['author'],rank='Normal',shot='Reimu A',patch='1.00b',native_stage=1,source_sha256=cap['sha256'],protocol_sha256=sha(d/'protocol.json'),observer_sha256=proto['observer_sha256'],native_tick_extent=[int(t[0]),int(t[-1])],sampled_rows=len(t),available_native_four_tick_slots=int(coverage),sampled_slots_fraction=len(t)/coverage,consecutive_four_tick_intervals=int(np.count_nonzero(stride==4)),max_update_interval_ticks=int(stride.max()),four_consecutive_gray_rows=int(np.count_nonzero(consecutive4)),four_gray_and_four_difference_histories_without_gaps=int(np.count_nonzero(np.convolve((np.diff(t)==4).astype(int),np.ones(4,dtype=int),'valid')==4)),all_current_words_match=int(np.sum(word==words[t-1])),all_previous_words_match=int(np.sum(prev==words[t-2])),all_cursors_match=int(np.sum(cursor-stage_base==44+4*t)),same_ximage_per_retained_frame=True,extra_x11_reads_for_second_resolution=0,original_crop_xyxy=proto['source_coordinates'],independent_pillow_witness=audit,same_tick_prior_playback=dict(common_original_ticks=len(ii),exact_frames=int(np.count_nonzero(per_frame==0)),exact_pixels_fraction=float(np.mean(dif==0)),mean_absolute_error=float(np.mean(dif)),max_absolute_error=int(dif.max()),prior_sha256=sha(prior/'gray.raw.gz'),prior_receipt_sha256=sha(prior/'source-audit.json')),high_box_to_low_quantization=dict(exact_fraction=float(np.mean(rebox==0)),mean_abs=float(np.mean(rebox)),max_abs=int(rebox.max())),observed_original_ticks_per_second=float((t[-1]-t[0])/((a0[-1]-a0[0])/1e9)),samples_per_second=float(rate),clock='monotonic',timing=by,low_compressed_bytes=loby,high_compressed_bytes=hiby,raw_dual_bytes=len(t)*(112*96+224*192),cost_projections=costs,cost_scope='Byte projections extrapolate only first 256 original Stage 1 observations. Genuine X server and original pixels. Includes two gzip streams. Store each frame once; difference channels and K4 history can be indexed at fitting time. Later stages and scenes may change compression ratios.',observed_evidence_crosschecks={name:sha(a/name)for name in ['timing.csv','clock.csv','gray.raw.gz','gray-192.raw.gz','crop-witness.bgra.gz','capture.json','build.sha256']})
    (d/'engineering-proof.json').write_text(json.dumps(stats,indent=2)+'\n')
    # Original image witnesses shown at matched integer scales; no generated pixels.
    sheet=Image.new('RGB',(384+192+192,224));source=refs[-1].resize((192,224),Image.Resampling.BOX)
    sheet.paste(source,(0,0));sheet.paste(Image.fromarray(low[-1]).resize((192,224),Image.Resampling.NEAREST),(192,0));sheet.paste(Image.fromarray(high[-1]),(384,0))
    sheet.crop((0,0,576,224)).save(d/'last-registered-resolutions.png')
    print(json.dumps({k:stats[k]for k in ['native_tick_extent','sampled_slots_fraction','same_tick_prior_playback','high_box_to_low_quantization','samples_per_second','low_compressed_bytes','high_compressed_bytes','cost_projections','timing']}))
if __name__=='__main__':main()
