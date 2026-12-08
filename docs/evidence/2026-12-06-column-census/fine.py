import sys, numpy as np
from pathlib import Path
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT))
import pipeline.align_ocr as A
from utils.collections import eval_collections
from utils.column_utils import column_breaks
def f(sj):
    try:
        pb,lines,_=A.parse_surya(Path(sj)); lines=A._expand_multiline_surya_lines(lines)
        W=pb[2]-pb[0]; lines=A.filter_short_lines(lines); lines=A.filter_margin_lines(lines,pb[2])
        if len(lines)<25 or column_breaks(lines,W): return None
        # exclude lines wider than 40% (headers), pixel profile at 2px
        prof=np.zeros(W//2+2)
        for l in lines:
            if (l["bbox"][2]-l["bbox"][0])<0.4*W: prof[l["bbox"][0]//2:l["bbox"][2]//2+1]+=1
        pk=prof.max()
        if pk<4: return None
        mid=prof[int(len(prof)*.2):int(len(prof)*.8)]
        # gap: run of bins with cov<=0.1*peak of at least 8px(4 bins)
        run=best=0
        for v in mid:
            run=run+1 if v<=0.1*pk else 0; best=max(best,run)
        o=A._legacy_reading_order(lines,W)
        return (sj.split('/output/')[1].split('/')[0], best*2, best*2/W)
    except Exception: return None
if __name__=="__main__":
    fs=[str(x) for c in eval_collections(ROOT/"output")[0] for x in Path(c).rglob("*_surya.json")]
    with ProcessPoolExecutor(8) as ex: r=[x for x in ex.map(f,fs,chunksize=20) if x]
    print(len(r),"no-break pages w/ >=25 lines")
    print("with a clear (<=10% peak, >=8px) gap in the central 60%:",sum(x[1]>=8 for x in r))
    print(" gap widths as frac of page: <1.5%:",sum(8<=x[1] and x[2]<.015 for x in r)," 1.5-3%:",sum(.015<=x[2]<.03 for x in r)," >=3%:",sum(x[2]>=.03 for x in r))
    by=defaultdict(Counter)
    for x in r: by[x[0]]["n"]+=1; by[x[0]]["gap>=8px"]+=x[1]>=8
    for k,v in sorted(by.items(),key=lambda kv:-kv[1]["n"])[:6]: print(k[:40],dict(v))
