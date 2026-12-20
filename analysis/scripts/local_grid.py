"""Estimate the lattice displacement using high-confidence matches in two views."""
from realign import *
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from edges import fit

def fields(i):
    # Refit both protruding and recessed profiles. The first pass assumed
    # opposite tabs on every single interior piece, which cannot hold at a phase break.
    a=read(i)
    blue,green,red=cv.split(cv.GaussianBlur(a,(5,5),1))
    m=((green<154)|(cv.subtract(red,blue)>21)|(cv.subtract(green,blue)>17)).astype('uint8')*255
    for method,size in [(cv.MORPH_CLOSE,9),(cv.MORPH_OPEN,5)]:
        m=cv.morphologyEx(m,method,cv.getStructuringElement(cv.MORPH_ELLIPSE,(size,size)))
    d=cv.distanceTransform(m,cv.DIST_L2,5)-cv.distanceTransform(255-m,cv.DIST_L2,5)
    return [np.rot90(d,k)[:155] for k in range(4)]

def opposite():
    poses=np.load(I/'poses.npz')['poses']
    parts=[]
    for start in range(0,N,100):
        idx=np.arange(start,start+100)
        f=np.array([v for i in idx for v in fields(i)])
        span=np.tile(poses[idx,3:5],(1,2)).ravel()*1.5
        ext=span.reshape(-1,2)[:,::-1].ravel()*.5
        z=np.zeros_like(span)
        p=np.stack([span,ext,z,z,z+19,np.tile([34,-34],len(z)//2),z],axis=1).astype('f')
        shape,loss=fit(f,p,False)
        parts.append(np.column_stack((shape,loss)))
    opp=np.vstack(parts).reshape(N,4,8)
    np.save(RUN/'opposite.npy',opp)
    return opp

def match(score,b,free,phase):
    ids=b[free]//4
    candidates=4*ids[:,None]+(PHASE[free]+phase)%2
    x,y=linear_sum_assignment(-np.maximum(score[candidates,free],score[candidates+2,free]))
    ids=candidates[x,y]
    cell=free[y]
    ids+=2*(score[ids+2,cell]>score[ids,cell])
    updated=b.copy()
    updated[cell]=ids
    return updated

def prepare():
    previous=np.load(BASE/'final.npz')['board'].ravel()
    direct=np.load(RUN/'direct.npz')
    mirror=np.load(RUN/'mirror.npz')
    a=direct['score']; b=mirror['score']
    score=.54*a+.46*b-.10*abs(a-b)
    proposals=[match(score,previous,CELL[INNER],p) for p in [0,1]]
    report={}
    for name,t in zip(('original','uniform','split'),[previous,*proposals]):
        report[name]=dict(centre=float(score[t[CENTRE],CELL[CENTRE]].mean()),inner=float(score[t[INNER],CELL[INNER]].mean()))
    # Estimate the change point from independent per-cell maxima in each view.
    for label,s in [('direct',a),('mirror',b)]:
        peaks=np.stack([s[k::2].max(0) for k in [0,1]])
        diff=(peaks[PHASE,CELL]-peaks[1-PHASE,CELL]).reshape(Y,X)[4:-4]
        report[label]=dict(change=int(np.argmax(diff.mean(0).cumsum())+1),
            favoursOriginal=int((diff[:,20:35]>.035).sum()),favoursOpposite=int((diff[:,20:35]<-.035).sum()))
    print('orientation evidence',report,flush=True)
    dump(RUN/'orientation.json',report)
    t=proposals[1]
    grid=np.load(BASE/'grid.npy').reshape(-1,2)
    xy=(direct['delta'][t,CELL]*.54+mirror['delta'][t,CELL]*.46)*np.array([96,100])/22.
    disp=np.linalg.norm(direct['delta'][t,CELL]-mirror['delta'][t,CELL],axis=1)
    reliable=INNER&(score[t,CELL]>.66)&(disp<3.6)
    ref=np.stack([COL,ROW],axis=1)
    kernel=np.exp(-.5*cdist(ref/[1.55,3.6],ref[reliable]/[1.55,3.6])**2)
    for k in range(2):
        # Smooth residual fit. Preserve the left-hand registration exactly.
        vals=xy[reliable,k]
        weights=kernel.copy()
        for it in range(4):
            pred=(weights@vals)/(.25+weights.sum(1))
            weights=kernel/np.sqrt(1+((vals-pred[reliable])/7.5)**2)
        grid[COL>=SIDE,k]+=np.clip(pred[COL>=SIDE],-25,25)
    np.save(RUN/'lattice.npy',grid.reshape(Y,X,2))
    np.save(RUN/'proposal.npy',t)
    opp=opposite()
    loss=np.load(I/'profiles.npy')[:,:,14]
    main=np.maximum(0,loss-opp[:,:,7])
    print('best gain by edge',np.percentile(main,[50,80,90,95,99,100]))
    for x,j in [(19,1),(20,3),(21,3)]:
        v=t[COL==x]
        gain=main[v//4,(v+j)%4]
        print('centre edges',x,np.round(gain,2))
if __name__=='__main__':prepare()
