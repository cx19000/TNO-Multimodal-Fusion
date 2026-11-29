"""CPU reproducible TNO fusion experiment. No training, no detection labels."""
from pathlib import Path
import argparse, json, csv, time, hashlib, platform
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, sobel, laplace
from skimage.metrics import structural_similarity, peak_signal_noise_ratio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parent
PAIRS=[('jeep_in_smoke','VIS_R.bmp','LWIR_B.bmp'),('barbed_wire_1','R_Vis.tif','B_LWIR.tif'),('barbed_wire_2','a_VIS-MarnehNew_24RGB_1110.tif','c_LWIR-MarnehNew_24RGB_1110.tif')]
METHODS=['VIS','IR','Mean','Pyramid','Proposed','NoReliability','SingleScale']
SCENARIOS=['clean','noise05','noise10','shift4','shift8','occlusion','missing_vis','missing_ir']

def read(p):
    a=np.asarray(Image.open(p))
    if a.ndim==3:
        assert np.array_equal(a[...,0],a[...,1]) and np.array_equal(a[...,0],a[...,2])
        a=a[...,0]
    return a.astype(np.float64)/255

def gradient(x): return np.hypot(sobel(x,axis=0)/8,sobel(x,axis=1)/8)
def noise(x):return np.median(np.abs(laplace(x)))/(.6745*np.sqrt(20))+1e-6
def fuse(v,i,method):
    # Availability is common preprocessing for every fusion baseline.
    if method=='VIS': return np.zeros_like(i) if v is None else v.copy()
    if method=='IR': return np.zeros_like(v) if i is None else i.copy()
    if v is None:return i.copy()
    if i is None:return v.copy()
    if method=='Mean':return (v+i)/2
    if method=='Pyramid':
        bv,bi=gaussian_filter(v,2),gaussian_filter(i,2)
        dv,di=v-bv,i-bi
        return np.clip((bv+bi)/2+np.where(np.abs(dv)>=np.abs(di),dv,di),0,1)
    nv,ni=noise(v),noise(i)
    # Reduce impulse-like/high-frequency noise before energy estimation.
    vv=gaussian_filter(v,.65);ii=gaussian_filter(i,.65)
    scales=[2.] if method=='SingleScale' else [1.,2.,4.]
    out=np.zeros_like(v)
    for s in scales:
        bv,bi=gaussian_filter(vv,s),gaussian_filter(ii,s)
        dv,di=vv-bv,ii-bi
        ev=gaussian_filter(dv*dv,1);ei=gaussian_filter(di*di,1)
        if method!='NoReliability':
            ev=ev/(nv*nv+1e-4);ei=ei/(ni*ni+1e-4)
        w=ev/(ev+ei+1e-8)
        out+=(bv+bi)/2+w*dv+(1-w)*di
    return np.clip(out/len(scales),0,1)

def degrade(v,i,scenario,seed):
    rng=np.random.default_rng(seed)
    v,i=v.copy(),i.copy()
    if scenario.startswith('noise'):
        s=.05 if scenario=='noise05' else .1
        i=np.clip(i+rng.normal(0,s,i.shape),0,1)
    if scenario.startswith('shift'):
        k=int(scenario[5:]);i=np.pad(i,((0,0),(k,0)),mode='edge')[:,:-k]
    if scenario=='occlusion':
        h,w=i.shape;hh,ww=int(h*np.sqrt(.2)),int(w*np.sqrt(.2));y,x=(h-hh)//2,(w-ww)//2
        i[y:y+hh,x:x+ww]=0
    if scenario=='missing_vis':v=None
    if scenario=='missing_ir':i=None
    return v,i

def entropy(x):
    p=np.bincount(np.rint(x*255).astype(np.uint8).ravel(),minlength=256)/x.size;p=p[p>0]
    return float(-(p*np.log2(p)).sum())
def metrics(f,v,i,reference):
    edge=np.maximum(gradient(v),gradient(i))
    # All proxies use pristine sources; not a fusion ground truth.
    return {'source_ssim':float((structural_similarity(f,v,data_range=1)+structural_similarity(f,i,data_range=1))/2),
      'edge_mae':float(np.mean(np.abs(gradient(f)-edge))), 'entropy':entropy(f),
      'stability_ssim':float(structural_similarity(f,reference,data_range=1))}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,default=BASE/'data');ap.add_argument('--out',type=Path,default=BASE/'results');args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True);rows=[];hashes=[]
    for scene,vname,iname in PAIRS:
        v,i=read(args.data/scene/vname),read(args.data/scene/iname)
        assert v.shape==i.shape
        for name in [vname,iname]:
            p=args.data/scene/name;hashes.append({'file':f'{scene}/{name}','sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
        clean={m:fuse(v,i,m) for m in METHODS}
        for scenario in SCENARIOS:
            seeds=[0,1,2] if scenario.startswith('noise') else [0]
            for seed in seeds:
                vv,ii=degrade(v,i,scenario,seed)
                for method in METHODS:
                    start=time.perf_counter();f=fuse(vv,ii,method);elapsed=time.perf_counter()-start
                    rows.append(dict(scene=scene,scenario=scenario,seed=seed,method=method,seconds=elapsed,**metrics(f,v,i,clean[method])))
                    if seed==0 and scenario in ['clean','noise10','occlusion']:
                        Image.fromarray(np.rint(f*255).astype(np.uint8)).save(args.out/f'{scene}_{scenario}_{method}.png')
        fig,axes=plt.subplots(1,5,figsize=(16,3.2))
        for ax,m in zip(axes,METHODS[:5]):ax.imshow(clean[m],cmap='gray',vmin=0,vmax=1);ax.set_title(m);ax.axis('off')
        fig.tight_layout();fig.savefig(args.out/f'{scene}_comparison.png',dpi=150);plt.close(fig)
    with (args.out/'metrics.csv').open('w',newline='',encoding='utf-8') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)
    summary=[]
    # Equal scene weight; noise repetitions averaged within each scene first.
    for scenario in SCENARIOS:
        for method in METHODS:
            per_scene=[]
            for scene,_,_ in PAIRS:
                selected=[r for r in rows if r['scenario']==scenario and r['method']==method and r['scene']==scene]
                per_scene.append({k:float(np.mean([r[k] for r in selected])) for k in ['source_ssim','edge_mae','entropy','stability_ssim','seconds']})
            summary.append(dict(scenario=scenario,method=method,**{k:float(np.mean([r[k] for r in per_scene])) for k in per_scene[0]}))
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (args.out/'run.json').write_text(json.dumps({'python':platform.python_version(),'numpy':np.__version__,'platform':platform.platform(),'rows':len(rows),'scenes':3,'methods':METHODS,'scenarios':SCENARIOS,'hashes':hashes},indent=2),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(8,4))
    for m in METHODS[:5]:
        vals=[next(r['source_ssim'] for r in summary if r['scenario']==s and r['method']==m) for s in SCENARIOS]
        ax.plot(range(8),vals,'o-',label=m)
    ax.set_xticks(range(8),SCENARIOS,rotation=28,ha='right');ax.set_ylabel('Mean source SSIM (proxy)');ax.legend(ncol=3);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(args.out/'robustness.png',dpi=170);plt.close(fig)
    print(json.dumps([r for r in summary if r['scenario'] in ['clean','noise10']],indent=2))
if __name__=='__main__':main()
