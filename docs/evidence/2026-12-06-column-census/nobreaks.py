import sys
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT))
import pipeline.align_ocr as A
from utils.collections import eval_collections
from utils.column_utils import *
def f(sj):
    try:
        pb,lines,_=A.parse_surya(Path(sj)); lines=A._expand_multiline_surya_lines(lines)
        W=pb[2]-pb[0]; lines=A.filter_short_lines(lines); lines=A.filter_margin_lines(lines,pb[2])
        if len(lines)<25 or column_breaks(lines,W): return None
        # legacy col-major?
        o=A._legacy_reading_order(lines,W)
        bandsorted=sorted(lines,key=lambda l:(l["bbox"][1]//A._READING_ORDER_BAND, 0, l["bbox"][1]))
        legacy_cm = [id(x) for x in o]!=[id(x) for x in bandsorted]
        # valley depth: min interior coverage / peak
        bin_w=max(W//32,16); n=W//bin_w+1; p=[0]*n
        for l in lines:
            for b in range(max(0,l["bbox"][0]//bin_w),min(n-1,l["bbox"][2]//bin_w)+1): p[b]+=1
        peak=max(p); inner=p[2:-2] if n>5 else p
        ratio=min(inner)/peak if peak else 1
        # median line width as fraction
        mw=sorted(l["bbox"][2]-l["bbox"][0] for l in lines)[len(lines)//2]/W
        return (Path(sj).parts[-2] if False else sj.split('/output/')[1].split('/')[0], legacy_cm, round(ratio,2), round(mw,2), len(lines))
    except Exception: return None
if __name__=="__main__":
    fs=[str(x) for c in eval_collections(ROOT/"output")[0] for x in Path(c).rglob("*_surya.json")]
    with ProcessPoolExecutor(8) as ex: r=[x for x in ex.map(f,fs,chunksize=20) if x]
    print(len(r),"nobreak pages with >=25 lines; legacy col-major:",sum(x[1] for x in r))
    import statistics
    for lo,hi in [(0,.55),(.55,.7),(.7,.85),(.85,1.01)]:
        print("min-inner-coverage/peak in",lo,hi,sum(lo<=x[2]<hi for x in r))
    print("narrow-line pages (median width<0.30 of page):",sum(x[3]<0.30 for x in r), " of which ratio in .55-.85:",sum(x[3]<0.30 and .55<=x[2]<.85 for x in r))
    by=defaultdict(Counter)
    for x in r: by[x[0]]["n"]+=1; by[x[0]]["narrow"]+= x[3]<0.30; by[x[0]]["legacyCM"]+=x[1]
    for k,v in sorted(by.items(),key=lambda kv:-kv[1]["n"])[:8]: print(k[:40],dict(v))
