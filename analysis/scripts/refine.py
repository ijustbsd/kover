"""Second-pass registration using dense RGB and gradient templates in a local search.
All template pixels come from inside the real, fitted cut. Box regions are targets only.
"""
from solve import *
import cv2 as cv
from scipy.ndimage import gaussian_filter
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat

def supported_grid(e):
    votes=np.load(I/'cluster_votes.npy')
    g=e['grid']
    d,k=cKDTree(g).query(votes[:,2:4])
    err=votes[:,2:4]-g[k]
    keep=(d<28)&((np.rint(votes[:,1]).astype(int)+k%X+k//X+int(e['phase']))%2==0)
    # A smoothed local displacement accounts for variation in row and column widths.
    w=np.exp(-.5*cdist(g/[165,165],g[k[keep]]/[165,165])**2)
    delta=w@err[keep]/(1.+w.sum(1,keepdims=True))
    return g+delta

def descriptor(a):
    # Local gradients preserve the shape of a flower even if the exposure shifts.
    gray=cv.cvtColor(a,cv.COLOR_BGR2GRAY).astype('f')/255
    gray=cv.GaussianBlur(gray,(5,5),1.25)
    v=colors(a)
    grad=np.stack([cv.Sobel(gray,cv.CV_32F,1,0),cv.Sobel(gray,cv.CV_32F,0,1)],axis=-1)
    return np.ascontiguousarray(np.dstack((cv.GaussianBlur(v,(7,7),1.45),grad*.38)))

def rematch(e):
    cv.setNumThreads(1)
    grid=supported_grid(e)
    imgs=pieces()
    refs,visible=covers(grid)
    # Keep useful image content right up to the edges and omit all four sockets.
    z=np.arange(-22,22)
    u,v=np.meshgrid(z,z)
    m=(np.maximum(abs(u),abs(v))<20)&~((np.maximum(abs(u),abs(v))>=10)&(np.minimum(abs(u),abs(v))<9))
    weight=cv.GaussianBlur(m.astype('f'),(5,5),.85)
    cover=np.stack([descriptor(im) for im in refs])
    cost=e['cost']*.45+e['coarse']*.55-.42*e['bonus']
    mask=np.zeros_like(cost,bool)
    mask[np.argpartition(cost,55,axis=0)[:55],np.arange(N)]=True
    mask[np.arange(4*N)[:,None],np.argpartition(cost,18,axis=1)[:,:18]]=True
    mask|=(e['bonus']>.12)&(e['coarse']<2)
    offset=np.zeros((4*N,N,2),'int8')
    detail=np.ones((4*N,N),'f')
    z=np.mgrid[-14:15,-14:15]
    penalty=np.sum(z**2,axis=0)*.00033
    def measure(i):
        base=descriptor(imgs[i])
        for k in range(4):
            ti=4*i+k
            model=np.rot90(base,k).copy()
            if k:
                a=k*np.pi/2;c,s=np.cos(a),np.sin(a)
                model[:,:,4:]=model[:,:,4:]@np.array([[c,-s],[s,c]])
            target=model*weight[:,:,None]
            norm=np.sum(model*target)
            for j in np.flatnonzero(mask[ti]):
                im=cover[j]
                # TM_CCORR accepts multichannel float input. Split for builds with
                # a four-channel limit.
                val=0
                for lo,hi in [(0,4),(4,6)]:
                    block=im[:,:,lo:hi]
                    val+=cv.matchTemplate(np.sum(block**2,axis=2),weight,cv.TM_CCORR)-2*cv.matchTemplate(block,target[:,:,lo:hi],cv.TM_CCORR)
                error=(val+norm)/weight.sum()+penalty
                y,x=np.unravel_index(np.argmin(error),error.shape)
                detail[ti,j]=error[y,x]
                offset[ti,j]=[x-14,y-14]
    with ThreadPoolExecutor(max_workers=5) as pool:
        for j,_ in enumerate(pool.map(measure,range(N))):
            if j%200==199:print('template',j+1,flush=True)
    cv.setNumThreads(4)
    np.savez(I/'detail_cost.npz',detail=detail,offset=offset,grid=grid)

def final():
    e=dict(np.load(I/'evidence.npz'))
    e['coarse']=np.load(I/'box_coarse.npz')['cost']
    if not (I/'detail_cost.npz').exists() or 'rerun' in sys.argv:rematch(e)
    extra=np.load(I/'detail_cost.npz')
    detail=extra['detail']
    print('template match',np.percentile(detail.min(0),[5,20,50,80,95]))
    original=e['cost']
    e['cost']=.32*original+.68*detail
    score,sides=generate(e)
    ids=np.arange(N)
    inner=~sides.any(1)
    # Prefer complementary cuts whose measured long axis agrees with the mesh.
    a=np.load(I/'profiles.npy')
    spans=a[:,:,0]
    aspect=(spans-np.roll(spans,1,axis=1)).ravel()
    score+=np.clip(aspect[:,None]/22,-1,1)*.027
    score[:,inner]+=.19*(detail[:,inner]-.5)
    score[:,inner]-=.12*e['bonus'][:,inner]
    # Coherence between placements of repeated border motifs. Keep the original
    # boundary distances finite even if a blind flat prediction was wrong.
    dist=np.load(I/'distances.npy')
    dist[dist>10]=1.69
    dist=np.clip(dist,.53,2.4)
    trials=[]
    for k in range(6):
        noise=np.random.default_rng(870+k).normal(0,.007,score.shape).astype('f')
        initial=assign(score+noise)
        b=optimise(score+noise,dist,initial,seed=k+123,loops=9)
        print('pass',k,'energy',energy(b,score,dist),flush=True)
        trials.append(b)
    best=min(trials,key=lambda b:energy(b,score,dist))
    flat=boundary(best,sides)
    quality=confidence(best,score,dist,e,trials)
    np.savez(R/'refined.npz',board=best,flags=flat,quality=quality,trials=trials)
    overview(best,'refined.jpg')
    export(best,flat,quality,'guided')
if __name__=='__main__':final()
