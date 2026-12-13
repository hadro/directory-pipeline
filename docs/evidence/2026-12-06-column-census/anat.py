import sys, json, glob, os
ROOT=__import__('pathlib').Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT))
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from utils.column_utils import column_breaks
from pipeline.align_ocr import plan_columns
O=str(ROOT/'output')+'/'
PAGES={
 'gb0022':'green_books_and_related/the_green_book_9ea5d5b0/7d566930-1a76-0132-4e16-58d385a7bbd0/0022_5214009',
 'gb0063':'green_books_and_related/the_green_book_9ea5d5b0/092a3710-1a73-0132-fdcf-58d385a7bbd0/0063_5210168',
 'go0021':'green_books_and_related/go_guide_to_pleasant_motoring_e6743f00/c73ba670-be84-0136-3e6a-1de06228ccb7/0021_58020249',
 'tulsa0305L':'tulsa_1921/0305_p15020coll12:2743_left',
 'tulsa0100L':'tulsa_1921/0100_p15020coll12:2538_left',
 'tulsa0325L':'tulsa_1921/0325_p15020coll12:2763_left',
 'tovey0030':'tovey_s_official_brewers_and_maltsters_d_08b2ae90/08b2ae90-d7bd-0131-7a45-58d385a7b928/0030_5131303',
 'polk1917':'nypl_polk_1917_4c08ab00/0021_56855258',
 'polk1925':'nypl_polk_1925_bf529e00/0021_58115032',
 'polk1933':'nypl_polk_1933_34_f60eb200/0008_58081972',
 'lain1897':'lain_healy_s_brooklyn_directory_for_the_1897BPL/1897BPL/0032_1897BPL%2F1897BPL_jp2.zip%2F1897BPL_jp2%2F1897BPL_0031.jp2',
 'trow1907':'ia_trow_1907_trowsgen/0021_trowsgeneraldir1907p2trow%2Ftrowsgeneraldir1907p2trow_jp2.zip%2Ftrowsgeneraldir1907p2trow_jp2%2Ftrowsgeneraldir1907p2trow_0403.jp2',
 'hearnes1852':'hearnes_brooklyn_city_directory_for_hearnesbrooklync1852/hearnesbrooklync1852unse/0100_hearnesbrooklync1852unse%2Fhearnesbrooklync1852unse_jp2.zip%2Fhearnesbrooklync1852unse_jp2%2Fhearnesbrooklync1852unse_0100.jp2',
 'lainst0272':'lain_s_brooklyn_street_directory_and_buy_ldpd_11290437_000/ldpd_11290437_000/0272_ldpd_11290437_000%2Fldpd_11290437_000_jp2.zip%2Fldpd_11290437_000_jp2%2Fldpd_11290437_000_0271.jp2',
 'woods0100':'woods_directory_73644404/73644404/0100_service:rbc:lcrbmrp:t8074:031',
 'morticians0112':'the_national_directory_of_morticians_nationaldirectornati/nationaldirectornati/0112_nationaldirectornati%2Fnationaldirectornati_jp2.zip%2Fnationaldirectornati_jp2%2Fnationaldirectornati_0112.jp2',
}
OUT='anatomy/'
def ink_profile(img):
    g=np.asarray(img.convert('L'),dtype=np.float32)
    bg=np.percentile(g,90); ink=(g<bg*0.6)
    return ink
def runs(mask):
    r=[];s=None
    for i,v in enumerate(mask):
        if v and s is None:s=i
        if not v and s is not None:r.append((s,i-1));s=None
    if s is not None:r.append((s,len(mask)-1))
    return r
for k,stem in PAGES.items():
    sj=O+stem+'_surya.json'
    if not os.path.exists(sj): print(k,'MISSING');continue
    d=json.load(open(sj)); W,H=d['image_width'],d['image_height']
    lines=[l for l in d['lines'] if l.get('bbox')]
    lines=[{'bbox':[int(v) for v in l['bbox']],'text':l.get('text','')} for l in lines]
    imgp=None
    for c in (O+stem+'.jpg',O+stem+'.jpeg'):
        if os.path.exists(c): imgp=c
    if not imgp: print(k,'noimg');continue
    img=Image.open(imgp).convert('RGB'); iw,ih=img.size
    sx=iw/W
    br=column_breaks(lines,W)
    plan=plan_columns(lines,W)
    hdr=[] ;ncols=None
    if plan: hdr,cols=plan; ncols=len(cols)
    hid={id(l) for l in hdr}
    # ink gutters: restrict to middle 80% vertical; column of ink fraction
    ink=ink_profile(img)
    body=ink[int(ih*.1):int(ih*.95)]
    prof=body.mean(axis=0)
    # smooth
    sm=np.convolve(prof,np.ones(5)/5,'same')
    thr=max(sm.max()*0.04,0.003)
    wsruns=[(a,b) for a,b in runs(sm<thr) if b-a>=0.012*iw and a>0.04*iw and b<0.96*iw]
    # tall rules: columns where ink fraction long vertical run
    rule=[]
    for x in range(0,iw):
        col=ink[:,x]
        # longest vertical run
        best=0;cur=0
        for v in col[::4]:
            cur=cur+1 if v else 0; best=max(best,cur)
        if best*4>0.5*ih: rule.append(x)
    rr=[(a,b) for a,b in runs(np.isin(np.arange(iw),rule))]
    # box height stats
    hs=np.array([l['bbox'][3]-l['bbox'][1] for l in lines]); ws=np.array([l['bbox'][2]-l['bbox'][0] for l in lines])
    # aligned
    al=None
    for g in glob.glob(glob.escape(O+stem)+'_*_aligned.json'): al=g;break
    lab=[]
    if al:
        try:
            ad=json.load(open(al)); L=ad['lines'] if isinstance(ad,dict) else ad
            lab=[(l['bbox'],l.get('gemini_text','')) for l in L if l.get('bbox') and l.get('gemini_text')]
        except Exception as e: print('al err',e)
    sc=1400/iw if iw>1400 else 1.0
    im=img.resize((int(iw*sc),int(ih*sc)))
    dr=ImageDraw.Draw(im)
    for l in lines:
        b=[v*sx*sc for v in l['bbox']]
        dr.rectangle(b,outline=(255,0,0) if id(l) in hid else (0,120,255),width=2 if id(l) in hid else 1)
    for x in br: dr.line([x*sx*sc,0,x*sx*sc,ih*sc],fill=(0,200,0),width=3)
    for a,b in wsruns: dr.rectangle([a*sc,0,b*sc,12],fill=(255,0,255))
    for a,b in rr: dr.rectangle([a*sc,ih*sc-12,b*sc+1,ih*sc],fill=(255,160,0))
    import random;random.seed(1)
    for b,t in random.sample(lab,min(6,len(lab))):
        dr.text((b[0]*sx*sc,b[1]*sx*sc-9),t[:40],fill=(160,0,160))
    im.save(f'{OUT}{k}.png')
    nh=len(hdr)
    print(f"{k}: img{iw}x{ih} lines={len(lines)} medH={np.median(hs):.0f} medW={np.median(ws)/W:.2f}pgw gutters_px={[round(b*sx) for b in br]} plan={'None' if not plan else f'{ncols}cols'} hoisted={nh} ({nh/len(lines):.0%}) inkWS={[(a,b) for a,b in wsruns]} rules={rr[:6]} aligned={bool(al)}")
