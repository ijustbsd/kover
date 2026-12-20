"""Re-evaluate the right-hand motifs without imposing the left-hand die orientation."""
from common import I, R, WEB, P, cv, np, save, dump, project
from rim import read, normalized

from scipy.interpolate import RectBivariateSpline
from concurrent.futures import ThreadPoolExecutor
import shutil
import sys

X,Y=40,25
N=X*Y
SIDE=X//2
CELL=np.arange(N)
COL,ROW=CELL%X,CELL//X
PHASE=(COL+ROW+1)%2
INNER=(ROW>=1)&(ROW<Y-1)&(COL>=SIDE)&(COL<X-1)
CENTRE=(ROW>=5)&(ROW<=19)&(COL>=SIDE)&(COL<=34)
RUN=I/'right'
RUN.mkdir(exist_ok=True)
# Keep the original on-disk result for comparison. A full rerun may produce
# different piece ids, so it takes its own baseline after the original solver.
REBUILD=RUN/'baseline'
BASE=REBUILD if REBUILD.exists() or 'refresh' in sys.argv else R/'previous'

def snapshot():
    BASE.mkdir(exist_ok=True)
    for path in [R/'final.npz',R/'checks.npz',R/'assembly.jpg',R/'assembly.json',R/'verified.json',
                 R/'steps.csv',R/'alternatives.json',R/'kover-pages.zip',I/'combined_cost.npy']:
        saved=BASE/path.name
        if 'refresh' in sys.argv or not saved.exists():shutil.copyfile(path,saved)
    if 'refresh' in sys.argv or not (BASE/'grid.npy').exists():
        shutil.copyfile(I/'corrected_grid.npy',BASE/'grid.npy')

def grid_image(grid,ref,scale):
    yy=(np.arange(Y*scale)+.5)/scale-.5
    xx=(np.arange(X*scale)+.5)/scale-.5
    uv=np.stack([RectBivariateSpline(np.arange(Y),np.arange(X),grid[:,:,k])(yy,xx)
                 for k in [0,1]],axis=-1).astype('f')
    img=cv.GaussianBlur(ref,(0,0),max(.5,41/scale))
    return cv.remap(img,uv,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)

def projected(view):
    ref=cv.imread(str(I/'complete_reference.jpg'))
    if view=='mirror':
        h,w=ref.shape[:2]
        # H maps the flipped photograph back into the cover's coordinate system.
        ref=cv.warpPerspective(cv.flip(ref,1),np.load(I/'sym_1.npy'),(w,h),borderMode=cv.BORDER_REPLICATE)
    return ref

def samples(adjust=False):
    p=np.load(I/'profiles.npy')
    photos={}
    turns={}
    if adjust:
        data=np.load(RUN/'realigned.npz')
        p[data['ids']]=data['profiles']
        photos=dict(zip(data['ids'],data['images']))
        turns=dict(zip(data['ids'],data['transform']))
    return p,photos,turns

def crop(i,view,profiles,other,photos,turns):
    im=photos[i] if i in photos else read(i)
    if view=='mirror' and other['strength'][i]>.28:
        v=cv.resize(other['images'][i],(180,180))
        im=cv.copyMakeBorder(v,38,38,38,38,cv.BORDER_REPLICATE)
        if i in turns:
            from pose_check import warp
            im=warp(im,turns[i])
    return normalized(im,profiles[i])[30:110,30:110]

def signal(im):
    b,g,r=cv.split(im.astype('f')/255)
    lum=.25*r+.62*g+.13*b
    return cv.merge([lum,.90*(r-g),.56*(g-b)])

def correlate(view='direct',refit=False,adjust=False):
    cv.setNumThreads(1)
    grid=np.load(RUN/'lattice.npy' if refit else BASE/'grid.npy')
    K=22
    axis=np.arange(-K//2,K//2)
    yy,xx=np.meshgrid(axis+.5,axis+.5,indexing='ij')
    # Interior cross sections stop before the opposing sockets.
    mask=((np.maximum(abs(xx),abs(yy))<10)&
          ~((np.minimum(abs(xx),abs(yy))<4)&(np.maximum(abs(xx),abs(yy))>5))).astype('f')
    mask=cv.GaussianBlur(mask,(3,3),.65)
    ref_image=grid_image(grid,projected(view),K)
    label=('refit_' if refit else '')+view
    save(RUN/(label+'.jpg'),ref_image)
    ref=signal(ref_image)
    raw=cv.matchTemplate(np.sum(ref**2,axis=2),mask,cv.TM_CCORR)
    for layer in cv.split(ref):
        raw-=cv.matchTemplate(layer,mask,cv.TM_CCORR)**2/mask.sum()
    norm=np.sqrt(np.maximum(raw,.18))
    weight=np.float32(.00125 if refit else .00055)
    penalty=weight*((xx-.5)**2+(yy-.5)**2).astype('f')
    alt=dict(np.load(I/'alternate.npz')) if view=='mirror' else None
    profiles,photos,turns=samples(adjust)
    if adjust:
        previous=np.load(RUN/(label+'.npz'))
        corr,xy=previous['score'],previous['delta']
        label='adjusted_'+view
    else:
        corr=np.zeros((4*N,N),'f')
        xy=np.zeros((4*N,N,2),'int8')
    def process(i):
        src=crop(i,view,profiles,alt,photos,turns)
        piece=signal(cv.resize(src,(K,K),interpolation=cv.INTER_AREA))
        piece-=np.sum(piece*mask[:,:,None],axis=(0,1))/mask.sum()
        piece*=mask[:,:,None]
        piece/=np.sqrt(np.sum(piece*piece)+1.e-4)
        for rot in range(4):
            token=4*i+rot
            sims=cv.matchTemplate(ref,np.ascontiguousarray(np.rot90(piece,rot)),cv.TM_CCORR)/norm
            padded=np.full((Y*K,X*K),-1,'f')
            padded[K//2:Y*K-K//2+1,K//2:X*K-K//2+1]=sims
            data=(padded.reshape(Y,K,X,K).transpose(0,2,1,3).reshape(N,K,K)-penalty).reshape(N,-1)
            arg=data.argmax(1)
            corr[token]=data[CELL,arg]
            xy[token,:,0]=arg%K-K//2
            xy[token,:,1]=arg//K-K//2
    with ThreadPoolExecutor(max_workers=5) as ex:
        for i,_ in enumerate(ex.map(process,photos if adjust else range(N))):
            if (i+1)%250==0: print(label,i+1,flush=True)
    np.savez(RUN/(label+'.npz'),score=corr,delta=xy)
    return corr

def diagnostic(score):
    # Test the two tab orientations using only print evidence.
    peak=np.stack([score[parity::2].max(axis=0) for parity in [0,1]])
    gap=peak[PHASE,CELL]-peak[1-PHASE,CELL]
    old=np.load(BASE/'final.npz')['board'].ravel()
    free=np.nonzero(INNER)[0]
    allowed=old[free]//4
    def show(z):
        print('full cols',np.round(z.reshape(Y,X)[4:-4].mean(0),3))
    show(gap)
    print('left, right preferred orientation',[(int(np.sum(gap[q]>.035)),int(np.sum(gap[q]<-.035))) for q in [np.flip(CENTRE.reshape(Y,X),1).ravel(),CENTRE]])
    print('centre current, max at original parity, max at flipped parity',np.round(
            [a[CENTRE].mean() for a in [score[old,CELL],peak[PHASE,CELL],peak[1-PHASE,CELL]]],3))
    print('available pieces',len(allowed))

if __name__=='__main__':
    snapshot()
    for view in ('direct','mirror'):
        scores=correlate(view,'refit' in sys.argv or 'adjust' in sys.argv,'adjust' in sys.argv)
        diagnostic(scores)
