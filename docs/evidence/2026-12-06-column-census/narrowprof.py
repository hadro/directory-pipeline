import sys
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
        if len(lines)<25: return None
        base=column_breaks(lines,W)
        narrow=[l for l in lines if (l["bbox"][2]-l["bbox"][0])<0.35*W]
        nb=column_breaks(narrow,W) if len(narrow)>=10 else []
        # median body width fraction
        return (sj.split('/output/')[1].split('/')[0], bool(base), bool(nb), len(base), len(nb))
    except Exception: return None
if __name__=="__main__":
    fs=[str(x) for c in eval_collections(ROOT/"output")[0] for x in Path(c).rglob("*_surya.json")]
    with ProcessPoolExecutor(8) as ex: r=[x for x in ex.map(f,fs,chunksize=20) if x]
    print(len(r),"pages>=25 lines")
    c=Counter((x[1],x[2]) for x in r); print("(base has breaks, narrow-only profile has breaks):",dict(c))
    d=Counter((x[3],x[4]) for x in r if x[1] or x[2]); print("n gutters base vs narrow:",d.most_common(8))
    by=defaultdict(Counter)
    for x in r:
        if not x[1] and x[2]: by[x[0]]["gained"]+=1
        if x[1] and not x[2]: by[x[0]]["lost"]+=1
        by[x[0]]["n"]+=1
    for k,v in sorted(by.items(),key=lambda kv:-kv[1]["gained"])[:8]: print(k[:40],dict(v))
