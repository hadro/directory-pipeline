import sys, json, glob, random, collections
ROOT=__import__('pathlib').Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT))
import numpy as np
import pipeline.align_ocr as A
import utils.column_utils as C
orig=C.column_breaks
def alt(lines,W):
    br=orig(lines,W)
    if not br: return br
    out=[]
    for i,b in enumerate(br):
        lo=br[i-1] if i else -1
        hi=br[i+1] if i+1<len(br) else 10**9
        Lg=[l for l in lines if lo<=l['bbox'][0]<b]
        Rg=[l for l in lines if b<=l['bbox'][0]<hi]
        if len(Lg)<4 or len(Rg)<4: out.append(b);continue
        L=np.percentile([l['bbox'][2] for l in Lg],95)
        R=np.percentile([l['bbox'][0] for l in Rg],5)
        out.append((L+R)/2 if L<R else b)
    return out
O=str(ROOT/'output')+'/'
random.seed(0)
res=collections.defaultdict(lambda: collections.Counter())
for coll,pat in [('tulsa_1921','tulsa_1921/*_surya.json'),('tulsa_1922','tulsa_1922/*_surya.json'),('green_book','green_books_and_related/the_green_book_9ea5d5b0/*/*_surya.json'),('go_guide','green_books_and_related/go_guide*/*/*_surya.json'),('lain_street','lain_s_brooklyn_street*/*/*_surya.json'),('morticians','the_national_directory_of_morticians_nationaldirectornati/*/*_surya.json'),('lain1897','lain_healy*/1897BPL/*_surya.json'),('woods','woods_directory_73644404/*/*_surya.json'),('hearnes','hearnes_brooklyn*/*/*_surya.json')]:
    fs=glob.glob(O+pat); random.shuffle(fs); fs=fs[:150]
    for f in fs:
        d=json.load(open(f)); W=d['image_width']
        lines=[{'bbox':[int(v) for v in l['bbox']]} for l in d['lines'] if l.get('bbox') and l.get('confidence',1)>=0.35]
        if len(lines)<10: continue
        for name,fn in (('cur',orig),('alt',alt)):
            A.column_breaks=fn
            p=A.plan_columns(lines,W)
            c=res[coll]
            if name=='cur': c['pages']+=1
            if p is None: c[name+'_none']+=1; continue
            h,cols=p
            c[name+'_plan']+=1
            c[name+'_hoist']+=len(h)
            if len(h)/len(lines)>0.10: c[name+'_guard1']+=1
for k,c in res.items(): print(k,dict(c))
