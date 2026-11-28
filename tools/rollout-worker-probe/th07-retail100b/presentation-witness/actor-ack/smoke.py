"""Use one already verified real resampled TH07 packet, and reject malformed or missing packets."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib,json,struct,subprocess,sys,tarfile,zlib
from ordinary_shadow_observations import OrdinaryShadow

def h(x):return hashlib.sha256(x).hexdigest()

def main(path):
    data={}
    with tarfile.open(path,'r|gz') as stream:
        for m in stream:
            if m.isfile() and m.name.removeprefix("./") in {"display-receipts.bin","frames.z"}:
                data[m.name.removeprefix("./")]=stream.extractfile(m).read()
    rec=struct.Struct("<16I3Q4I2Q")
    m=next(x for x in rec.iter_unpack(data["display-receipts.bin"]) if x[19]==x[20]==x[8]==x[13]==1 and x[4]==x[9] and x[4]%4==3 and not x[21] and x[22]>0)
    packet=rec.pack(*m)+zlib.decompress(data['frames.z'][m[23]:m[23]+m[22]])
    t=m[4]+1;p=Path(__file__).resolve().parent
    with TemporaryDirectory() as temp:
        root=Path(temp)
        obs=OrdinaryShadow(root,"offline",128);obs.handshake_sent=True
        folder=obs.folder;fixture=folder/'existing-signed-packet';fixture.write_bytes(packet)
        states=[]
        def read(tick):
            r=obs.observe_selected(tick);states.append(r['status']);return r
        assert read(t)['status']=='no_published_slot'
        subprocess.run([p/'smoke-ring',fixture],cwd=folder,check=True)
        ok=read(t)
        assert ok['status']=='observed' and ok['packet_sha256']==h(packet)
        assert read(t+16)['status']=='requested_native_tick_unavailable'
        slot=folder/f'causal-slot-{(m[4]//4)%4}.bin'
        slot.write_bytes(packet[:110])
        assert read(t)['status']=='incomplete_packet'
        bad=bytearray(packet);struct.pack_into('<I',bad,8*4,0);slot.write_bytes(bad)
        assert read(t)['status']=='invalid_native_or_wire_certificate'
    (p/'smoke-result.json').write_text(json.dumps(dict(passed=True,source_archive_sha256=h(path.read_bytes()),source_native_tick=m[4],decision_tick=t,ordinal=m[0],source_retry=m[19],original_packet_sha256=h(packet),packet_bytes=len(packet),frozen_ring_source_sha256=h((p/'ring.h').read_bytes()),frozen_observer_sha256=h((p/'render_fence').read_bytes()),frozen_external_consumer_sha256=h((p/'ordinary_shadow_observations.py').read_bytes()),states=states),indent=2,sort_keys=True)+"\n")

if __name__=='__main__':main(Path(sys.argv[1]))
