import sys, numpy as np
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT))
import pipeline.align_ocr as A
from utils.collections import eval_collections
from utils.column_utils import column_breaks
def f(sj):
    try:
        pb,lines,_=A.parse_surya(Path(sj)); lines=A._expand_multiline_surya_lines(lines)
        W=pb[2]-pb[0]; lines=A.filter_short_lines(lines); lines=A.filter_margin_lines(lines,pb[2])
        if len(lines)<25: return None
        br=column_breaks(lines,W)
        if not br: return None
        body=[l for l in lines if (l["bbox"][2]-l["bbox"][0])<0.30*W]
        out=[]
        for b in br:
            span=sum(1 for l in body if l["bbox"][0]<b<l["bbox"][2])
            # best break = center of widest zero-ish gap in body lines within +-10% W of b
            prof=np.zeros(W+2)
            for l in body: prof[l["bbox"][0]:l["bbox"][2]+1]+=1
            lo,hi=int(max(0,b-.10*W)),int(min(W,b+.10*W)); seg=prof[lo:hi]
            run=0;best=(0,0)
            for i,v in enumerate(seg):
                run=run+1 if v==0 else 0
                if run>best[0]: best=(run,i)
            g=(lo+best[1]-best[0]/2) if best[0]>=6 else None
            span_g=sum(1 for l in body if g is not None and l["bbox"][0]<g<l["bbox"][2]) if g else None
            out.append((span,span_g,len(body),abs(g-b)/W if g else None))
        return (sj.split('/output/')[1].split('/')[0],out)
    except Exception: return None
if __name__=="__main__":
    fs=[str(x) for c in eval_collections(ROOT/"output")[0] for x in Path(c).rglob("*_surya.json")]
    with ProcessPoolExecutor(8) as ex: r=[x for x in ex.map(f,fs,chunksize=20) if x]
    gut=[(n,)+o for n,os in r for o in os]
    print(len(r),"pages with breaks;",len(gut),"gutters")
    print("gutters crossed by >=1 narrow(<30%W) body line at the valley midpoint:",sum(g[1]>0 for g in gut))
    wg=[g for g in gut if g[2] is not None]
    print("gutters where a zero-coverage gap (>=6px) exists within +-10%W:",len(wg))
    print("  of those, midpoint crossed by narrow lines:",sum(g[1]>0 for g in wg)," gap-centre crossed:",sum(g[2]>0 for g in wg))
    print("  total narrow lines crossing midpoint:",sum(g[1] for g in wg)," crossing gap-centre:",sum(g[2] for g in wg))
    print("  median |midpoint - gap centre| / W:",np.median([g[4] for g in wg]))
