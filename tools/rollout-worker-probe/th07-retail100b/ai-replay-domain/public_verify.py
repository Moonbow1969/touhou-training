"""Validate the public archives without a game installation or private replay files."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import struct
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify(archive, source, published):
    with archive.open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest()==published['sha256']
    assert archive.stat().st_size==published['bytes']
    with zipfile.ZipFile(archive) as z:
        assert sorted(z.namelist())==sorted(published['members'])
        for name, sha in published['members'].items():
            with z.open(name) as f:
                assert hashlib.file_digest(f,'sha256').hexdigest()==sha, name
        path=source['native_path']+'/'
        origin=str(source['source_id'])+'/original/'
        label=z.read(path+source['labels_file'])
        assert digest(label)==source['labels_sha256']
        with np.load(io.BytesIO(label),allow_pickle=False) as lab:
            tick=lab['all_camera_native_ticks']; rows=lab['decision_row']; selected=lab['native_tick']; words=lab['stage_replay_words']
            assert np.array_equal(tick[rows],selected)
            clock=np.loadtxt(z.open(path+'clock.csv'),delimiter=',',dtype=np.int64)
            assert np.array_equal(clock[:,0],tick) and np.array_equal(clock[:,1],words[tick-1]) and np.array_equal(clock[:,2],words[tick-2])
            assert np.all(clock[:,4]==1) and np.array_equal(clock[:,5],tick) and np.all(clock[:,6]==12) and np.all(clock[:,7]-clock[:,8]==44+4*tick)
            assert np.array_equal(tick[lab['five_native_frame_rows']],selected[:,None]+np.arange(-16,1,4))
            assert np.array_equal(tick[lab['predecessor_row']],selected-4)
            original_words=np.frombuffer(z.read(origin+'record-stage1.bin')[44:],'<u2').reshape(-1,2)[:,0]
            assert np.array_equal(original_words,words[:len(original_words)])
            targets=selected[:,None]+np.arange(4)
            assert np.array_equal(lab['original_future_words'],original_words[targets])
            active=np.zeros(len(original_words),bool)
            native_state={}
            for r in csv.DictReader(io.TextIOWrapper(z.open(origin+'native-input.csv'))):
                t=int(r['tick'])
                if int(r['stage'])!=1 or int(r['rank'])!=1 or int(r['shot']) or int(r['continues']):continue
                if 0<t<len(original_words):
                    assert int(r['word'])==int(r['record_slot'])==original_words[t]
                    assert int(r['previous_word'])==int(r['previous_slot'])==original_words[t-1]
                    active[t]=not int(r['retry'])
                native_state.setdefault(t,set()).add(tuple(float(r[k]) for k in ('score','lives','bombs','misses','bombs_used')))
            assert active[targets].all()
            stock=list(csv.DictReader(io.TextIOWrapper(z.open(path+'stock.csv'))))
            for i in np.unique(lab['five_native_frame_rows']):
                r=stock[i];assert int(r['stable']) and int(r['rank'])==1 and int(r['shot'])==0 and int(r['continues'])==0
                assert int(r['tick'])==tick[i] and int(r['record'])==clock[i,1] and int(r['previous_record'])==clock[i,2]
                assert native_state[int(tick[i])]=={tuple(float(r[k]) for k in ('score','lives','bombs','misses','spent'))}
            w=words[selected].astype(np.int32); edge=np.diff(((words>>1)&1).astype(np.int32),prepend=0)>0
            expected=np.stack((4+((w>>7)&1)-((w>>6)&1)+3*(((w>>5)&1)-((w>>4)&1)),(w>>2)&1,w&1,edge[targets].any(1)),axis=1)
            assert np.array_equal(expected,lab['action'])
        raw=z.read(path+source['low_file']); assert digest(raw)==source['low_sha256']
        frames=np.frombuffer(gzip.decompress(raw),'u1').reshape(len(tick),112,96)
        with gzip.GzipFile(fileobj=z.open(path+'crop-witness.bgra.gz')) as f:
            observed=[]
            while prefix:=f.read(4):
                native=struct.unpack('<I',prefix)[0]; idx=np.searchsorted(tick,native)
                assert tick[idx]==native
                bgra=f.read(384*448*4); image=Image.frombytes('RGB',(384,448),bgra,'raw','BGRX').convert('L').resize((96,112),Image.Resampling.BOX)
                assert np.array_equal(frames[idx],np.asarray(image));observed.append(idx)
            assert np.array_equal(observed,np.flatnonzero(clock[:,3]))
        with np.load(io.BytesIO(z.read(origin+'policy-trace.npz')),allow_pickle=False) as orig:
            ot=orig['native_tick'];i=np.searchsorted(ot,selected);valid=i<len(ot);valid[valid]=ot[i[valid]]==selected[valid]
            err=np.abs(orig['frames'][i[valid]].astype('i2')-frames[rows[valid]].astype('i2'))
        assert digest(z.read(path+'source-audit.json'))==source['source_audit_sha256']
    return dict(seed=source['source_id'],cameras=len(tick),windows=len(rows),reference_crops=len(observed),domain_pairs=len(err),domain_identical=int((err==0).all((1,2)).sum()),domain_error_sum=int(err.sum()))

def main():
    p=argparse.ArgumentParser();p.add_argument('metadata',type=Path);p.add_argument('archives',type=Path);a=p.parse_args()
    m=json.loads((a.metadata/'qualified-train.json').read_bytes());index=json.loads((a.metadata/'public-archive-index.json').read_bytes())
    assert digest((a.metadata/'qualified-train.json').read_bytes())==index['manifest_sha256']
    results=[verify(a.archives/item['archive'],row,item) for row,item in zip(m['rows'],index['rows'],strict=True)]
    print(json.dumps(results,indent=2))
if __name__=='__main__':main()
