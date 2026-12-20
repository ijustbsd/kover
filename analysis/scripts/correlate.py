"""Independent full-image normalized correlation. The reference locates the real crops only."""
from symmetry import *
from scipy.ndimage import maximum_filter
from scipy.interpolate import RectBivariateSpline
from concurrent.futures import ThreadPoolExecutor

def channels(im):
    v=im.astype(np.float32)/255
    b,g,r=cv.split(v)
    gry=.30*r+.51*g+.19*b
    rg=r-g
    return cv.merge((gry,rg*.76))

def fit_all(alternate=False):
    cv.setNumThreads(1)
    e=dict(np.load(I/'evidence.npz'))
    grid=supported_grid(e).reshape(Y,X,2)
    original=cv.imread(str(I/'complete_reference.jpg'))
    if alternate:
        others=np.load(I/'alternate.npz')
        photos=others['images']
        prior=np.load(R/'consensus.npz')
        old=np.load(I/'ncc.npz')
        b=prior['board'].ravel()
        offsets=old['delta'][b,np.arange(N)].astype('f').reshape(Y,X,2)
        good=prior['correlation'].reshape(Y,X)>.60
        for axis in [0,1]:
            d=offsets[:,:,axis]
            trend=np.nanmedian(np.where(good,d,np.nan),axis=axis,keepdims=True)
            trend=np.nan_to_num(trend)
            residual=gaussian_filter(good*(d-trend),1.3)/(gaussian_filter(good.astype(float),1.3)+.18)
            grid[:,:,axis]+=np.clip(trend+residual,-2.5,2.5)*5.
        np.save(I/'corrected_grid.npy',grid)
    K=20 if alternate else 16
    # Approximate rectification in lattice units. For the outer strip the
    # cover cannot supply any evidence, so suppress out-of-bounds peaks.
    def coords(q):
        z=RectBivariateSpline(np.arange(Y),np.arange(X),grid[:,:,q])
        return z((np.arange(Y*K)+.5)/K-.5,(np.arange(X*K)+.5)/K-.5)
    x,y=coords(0),coords(1)
    inside=(x>0)&(y>0)&(x<U-1)&(y<V-1)
    orig=cv.GaussianBlur(original,(11,11),2.25)
    ref=cv.remap(orig,x.astype('f'),y.astype('f'),cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    save(I/('ncc_grid_alt.jpg' if alternate else 'ncc_grid.jpg'),ref)
    ref=channels(ref)
    score=np.zeros((N*4,N),'f')
    delta=np.zeros((N*4,N,2),np.int8)
    step=np.arange(-K//2,K//2)
    xx,yy=np.meshgrid(step,step)
    profile=np.load(I/'profiles.npy')
    match_mask=np.ones((K,K),'f')
    match_mask[(np.abs(xx+.5)<3)&(np.abs(yy+.5)>4)]=0
    match_mask[(np.abs(yy+.5)<3)&(np.abs(xx+.5)>4)]=0
    match_mask[[0,-1],:]=0
    match_mask[:,[0,-1]]=0
    mask=cv.GaussianBlur(match_mask,(3,3),.6)
    valid=cv.blur(inside.astype('f'),(K,K))
    phase=(np.arange(N)%X+np.arange(N)//X+int(e['phase']))%2
    penalty=(xx**2+yy**2)*(.002 if alternate else .003)
    norm=cv.matchTemplate(np.sum(ref**2,axis=2),mask,cv.TM_CCORR)
    for k in range(2):
        norm-=cv.matchTemplate(ref[:,:,k],mask,cv.TM_CCORR)**2/mask.sum()
    denom=np.sqrt(np.maximum(norm,.20))
    def work(i):
        img=normalized(read(i),profile[i])[30:110,30:110]
        if alternate and others['strength'][i]>.27:
            view=cv.copyMakeBorder(cv.resize(photos[i],(180,180)),38,38,38,38,cv.BORDER_REPLICATE)
            img=normalized(view,profile[i])[30:110,30:110]
        a=channels(cv.resize(img,(K,K),interpolation=cv.INTER_AREA))
        a-=np.sum(a*mask[:,:,None],axis=(0,1))/mask.sum()
        a*=mask[:,:,None]
        a/=np.sqrt(np.sum(a*a)+.0001)
        for rot in range(4):
            t=i*4+rot
            v=cv.matchTemplate(ref,np.ascontiguousarray(np.rot90(a,rot)),cv.TM_CCORR)/denom
            z=np.zeros((Y*K,X*K),'f')
            z[K//2:Y*K-K//2+1,K//2:X*K-K//2+1]=v
            z[valid<.49]=0
            m=z.reshape(Y,K,X,K).transpose(0,2,1,3).reshape(N,K,K)-penalty
            best=m.reshape(N,-1).argmax(1)
            quality=m.reshape(N,-1)[np.arange(N),best]
            quality[phase!=rot%2]=0
            score[t]=quality
            delta[t,:,0]=best%K-K//2
            delta[t,:,1]=best//K-K//2
    with ThreadPoolExecutor(max_workers=5) as ex:
        for n,_ in enumerate(ex.map(work,range(N))):
            if n%250==249:print('global',n+1,flush=True)
    np.savez(I/('ncc_alt.npz' if alternate else 'ncc.npz'),ncc=score,delta=delta)
    b=np.load(R/'refined.npz')['board'].ravel()
    ix=np.arange(N)
    print('old ncc',np.round(np.percentile(score[b,ix],[10,25,50,75,90]),3))
    print('best ncc',np.round(np.percentile(score.max(0),[10,25,50,75,90]),3))

if __name__=='__main__':fit_all('alternate' in sys.argv)
