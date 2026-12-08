import re, sys, json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT))
import pipeline.align_ocr as A
from utils.collections import eval_collections
from utils.column_utils import column_breaks

def gem_lines(p):
    out=[]; 
    for raw in p.read_text(encoding="utf-8").splitlines():
        ln=raw.strip()
        if not ln or re.match(r"^=== .+ ===$", ln): continue
        out.append(ln)
    return out

def classify(sj):
    sj=Path(sj)
    stem=sj.name[:-len("_surya.json")]
    cands=sorted(c for c in sj.parent.glob(f"{stem}_*.txt") if not c.name.endswith("_surya.txt"))
    if not cands: return None
    try:
        pb,lines,_=A.parse_surya(sj)
        lines=A._expand_multiline_surya_lines(lines)
        W=pb[2]-pb[0]
        lines=A.filter_short_lines(lines); lines=A.filter_margin_lines(lines,pb[2])
        if not lines: return ("empty",{})
        gl=gem_lines(cands[0])
        if not gl: return ("nogem",{})
        info={}
        br=column_breaks(lines,W)
        if not br: return ("single_nobreaks",{})
        plan=A.plan_columns(lines,W)
        if plan is None: return ("single_notsubstantial",{})
        header,cols=plan
        n=sum(len(c) for c in [header]+cols)
        info["ncols"]=len(cols)
        hf=len(header)/n
        # mid-page hoist count
        info["hf"]=hf
        if hf>A._PARTITION_MAX_HEADER_FRAC: return ("guard1",info)
        if n/len(gl)>=A._PARTITION_MAX_MERGE_RATIO: return ("guard2",info)
        gn=[A._normalize(g) for g in gl]; prev=0; cuts=[]
        for j,c in enumerate(cols):
            cut=A._locate_column_start(c,gn,0 if j==0 else prev+1,len(gl)) if (j>0 or header) else 0
            if j==0 and not header: cut=0
            if cut is None or cut<prev: return ("locate_fail",info)
            cuts.append(cut); prev=cut
        bounds=[0]+cuts+[len(gl)]; spans=list(zip(bounds,bounds[1:]))
        for g,(a,b) in zip(cols,spans[1:]):
            if g and (b-a==0 or not (A._PARTITION_SPAN_LO<=(b-a)/len(g)<=A._PARTITION_SPAN_HI)): return ("span_fail",info)
        return ("column_ran",info)
    except Exception as e:
        return ("error",{})

if __name__=="__main__":
    keep=eval_collections(ROOT/"output")[0]
    files=[]
    for c in keep:
        p=Path(c) if not isinstance(c,Path) else c
        fs=sorted(p.rglob("*_surya.json"))
        files+= [(p.name,str(f)) for f in fs]
    print(len(files),"surya files",file=sys.stderr)
    with ProcessPoolExecutor(8) as ex:
        res=list(ex.map(classify,[f for _,f in files],chunksize=20))
    by=defaultdict(Counter); tot=Counter(); nc=defaultdict(Counter)
    for (name,_),r in zip(files,res):
        if r is None: continue
        by[name][r[0]]+=1; tot[r[0]]+=1
        if "ncols" in r[1]: nc[r[0]][r[1]["ncols"]]+=1
    print(dict(tot)); print({k:dict(v) for k,v in nc.items()})
    rows=sorted(by.items(),key=lambda kv:-sum(kv[1].values()))
    for n,c in rows[:40]:
        print(f"{n[:45]:45} {sum(c.values()):5} "+" ".join(f"{k}={v}" for k,v in sorted(c.items())))
