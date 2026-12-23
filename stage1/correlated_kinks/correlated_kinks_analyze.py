import json, numpy as np
r={}
for l in open('correlated_kinks_run.jsonl'):
    d=json.loads(l); r.setdefault((d['L'],d['model']),{})[d['k']]=d['h']
rng=np.random.default_rng(1); out=[]
for L in (128,256,512):
    b={}
    for m in ('indep','alt','stack4','stack4alt'):
        v=np.array(list(r[L,m].values())); s=np.median(v[rng.integers(len(v),size=(2000,len(v)))],axis=1)
        b[m]=(np.median(v),s,len(v),float((v>=2).mean()))
    for m,(h,s,n,f) in b.items():
        h0,s0=b['indep'][:2]; e=0 if m=='indep' else (s/s0).std()
        out.append(dict(L=L,model=m,n=n,hb=float(h),err=float(s.std()),deff=float(h*np.sqrt(2)),ratio=float(h/h0),ratio_err=float(e),frac_ge2J=f))
        print(L,m,n,f'h_b {h:.3f}+-{s.std():.3f} ratio {h/h0:.3f}+-{e:.3f} frac>=2J {f:.2f}')
json.dump(out,open('correlated_kinks_run_summary.json','w'),indent=1)
