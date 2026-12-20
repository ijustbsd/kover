"""Match photographed colours and edges, including tabs outside the rectangular core."""
from realign import *
from reference import sift_bonus, colors
from itertools import product

RIGHT=COL>=SIDE
PRE=np.load(BASE/'final.npz')['board'].ravel()
POOL=PRE[RIGHT]//4
PARITY=np.where(RIGHT,1-PHASE,PHASE)
RIM=(ROW==0)|(COL==0)|(COL==X-1)|(ROW==Y-1)
SIDES=np.column_stack((ROW==0,COL==X-1,ROW==Y-1,COL==0))

def grid_views():
    g=np.load(RUN/'lattice.npy').reshape(N,2)
    cam=cv.imread(str(I/'box_mask.png'),0)
    oy,ox=np.mgrid[-36:36,-36:36].astype('f')+.5
    uv=np.stack((ox*96/32,oy*100/32),axis=2)
    target=projected('direct')
    sharp=cv.GaussianBlur(target,(5,5),1.)
    vis=[]; refs=[]
    for xy in g:
        pos=(uv+xy).astype('f')
        refs.append(cv.remap(sharp,pos,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE))
        mask=cv.remap(cam,pos,None,cv.INTER_NEAREST)
        vis.append(mask[20:-20,20:-20].mean()/255)
    return refs,np.array(vis),sift_bonus(g)

def features(im):
    f=colors(im)
    return cv.GaussianBlur(f,(5,5),.9)

def stamp():
    # Mask the protrusions and shoulders in the local coordinates of the die.
    # The stamp is eroded to avoid sampling the white table or a touching piece.
    y,x=np.abs(np.mgrid[-24:24,-24:24].astype('f')+.5)
    solid=(x<14.85)&(y<14.85)&~((x<5.9)&(y>7.6))
    tips=(((x-18.3)/3.6)**2+(y/3.9)**2<1)|((x<18.4)&(y<2.8))
    return cv.GaussianBlur(solid.astype('f')+.8*tips.astype('f'),(5,5),.83)

def match_print(adjust=False):
    cv.setNumThreads(1)
    raw,photos,turns=samples(adjust)
    ref,vis,bonus=grid_views()
    for i,data in turns.items():
        if abs(data[2])>.10 or np.linalg.norm(data[:2])>12:bonus[4*i:4*i+4]=0
    prefix='adjusted_' if adjust else 'refit_'
    d=np.load(RUN/(prefix+'direct.npz'))['score']
    m=np.load(RUN/(prefix+'mirror.npz'))['score']
    score=.54*d+.46*m-.16*abs(d-m)
    weight=stamp()
    refs=np.stack([features(q) for q in ref])
    cost=np.full_like(score,.98)
    coarse=np.full_like(score,.98)
    delta=np.zeros((4*N,N,2),'int8')
    # Compare low frequency colour layout before the fine translation search.
    def small(q):
        return cv.resize(q,(8,8),interpolation=cv.INTER_AREA)
    pictures={i:features(cv.resize(normalized(photos[i] if i in photos else read(i),raw[i])[10:130,10:130],(48,48),interpolation=cv.INTER_AREA)) for i in POOL}
    selected=np.zeros_like(score,bool)
    for p in [0,1]:
        loc=CELL[INNER&(PARITY==p)]
        tokens=np.concatenate([4*POOL+p,4*POOL+p+2])
        w=np.sqrt(small(np.rot90(weight,p))[:,:,None])
        v=np.stack([(small(np.rot90(pictures[t//4],t%4))*w).ravel() for t in tokens])
        best=np.full((len(tokens),len(loc)),3,'f')
        norm=np.sum(v*v,1)[:,None]
        for dx,dy in product((-5,0,5),repeat=2):
            rows=refs[loc,12+dy:60+dy,12+dx:60+dx]
            u=np.stack([(small(q)*w).ravel() for q in rows])
            err=(norm+np.sum(u*u,1)-2*(v@u.T))/np.sum(w*w)
            best=np.minimum(best,err+.00075*(dx**2+dy**2))
        idx=np.ix_(tokens,loc)
        coarse[idx]=best
        proposal=best-.65*score[idx]-.16*bonus[idx]
        use=proposal<=np.partition(proposal,42,axis=0)[42]
        use|=proposal<=np.partition(proposal,8,axis=1)[:,8:9]
        use|=score[idx]>=np.partition(score[idx],-17,axis=0)[-17]
        use|=bonus[idx]>.09
        selected[idx]=use
    print('fine candidates',int(selected.sum()),flush=True)
    yy,xx=np.mgrid[-12:13,-12:13]
    penalty=.00055*(xx**2+yy**2)
    norms=np.stack([np.stack([cv.matchTemplate((r*r).sum(-1),np.rot90(weight,p).copy(),cv.TM_CCORR) for r in refs]) for p in [0,1]])
    def process(i):
        for k in range(4):
            t=4*i+k
            v=np.rot90(pictures[i],k).copy()
            weighted=v*np.rot90(weight,k)[:,:,None]
            base=np.sum(v*weighted)
            for c in CELL[selected[t]]:
                cc=cv.matchTemplate(refs[c],weighted,cv.TM_CCORR)
                diff=(base+norms[k%2,c]-2*cc)/weight.sum()+penalty
                y,x=np.unravel_index(np.argmin(diff),diff.shape)
                cost[t,c]=diff[y,x]
                delta[t,c]=[x-12,y-12]
    with ThreadPoolExecutor(max_workers=5) as ex:
        for n,_ in enumerate(ex.map(process,POOL)):
            if n%100==99:print('dense',n+1,flush=True)
    print('median minima',np.median(cost[:,INNER].min(0)),np.median(coarse[:,INNER].min(0)))
    np.savez(RUN/('adjusted_print.npz' if adjust else 'print.npz'),photo=cost,coarse=coarse,delta=delta,visible=vis,sift=bonus)
if __name__=='__main__':match_print('adjust' in sys.argv)
