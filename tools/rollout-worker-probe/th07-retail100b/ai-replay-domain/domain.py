"""Compare frames from the same original tick on the signed live and re-render passes."""
import gzip
import numpy as np
from verify import S,OLD,read,sha,save

def main():
    m=read(S/'qualified-train.json')
    rows=[]
    total_error=pixels=identical=0
    for row in m['rows']:
        p=S/row['native_path']; seed=row['source_id']; orig=OLD/'raw'/f'{seed}-parent'
        assert sha(p/'source-audit.json')==row['source_audit_sha256']
        assert sha(p/row['labels_file'])==row['labels_sha256'] and sha(p/row['low_file'])==row['low_sha256']
        with np.load(p/row['labels_file']) as z:t=z['native_tick']; selected=z['decision_row']
        with np.load(orig/'policy-trace.npz') as z:
            all_t=z['native_tick']; idx=np.searchsorted(all_t,t)
            exists=idx<len(all_t);exists[exists]=all_t[idx[exists]]==t[exists]
            live=z['frames'][idx[exists]]
        rerender=np.frombuffer(gzip.decompress((p/row['low_file']).read_bytes()),'u1').reshape(-1,112,96)[selected[exists]]
        diff=np.abs(live.astype('i2')-rerender.astype('i2'));equivalent=(diff==0).all(axis=(1,2))
        rows.append(dict(seed=seed,same_tick_cameras=len(diff),identical=int(equivalent.sum()),mean_absolute_gray=float(diff.mean()),
            median_per_image_absolute_gray=float(np.median(diff.mean(axis=(1,2)))),native_path=row['native_path'],source_audit_sha256=row['source_audit_sha256']))
        total_error+=int(diff.sum());pixels+=diff.size;identical+=int(equivalent.sum())
    save(S/'domain-measurement.json',dict(role='train',manifest_sha256=sha(S/'qualified-train.json'),rows=rows,
        paired_original_cameras=sum(r['same_tick_cameras'] for r in rows),identical=identical,mean_absolute_gray=total_error/pixels,
        interpretation='Both recordings observe their respective original play or official replay at the same native clock. Differences include rendering and observer/presentation timing. This does not identify which mechanism caused a difference.'))
if __name__=='__main__':main()
