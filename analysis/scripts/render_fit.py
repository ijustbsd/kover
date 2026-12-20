"""Check full coloured silhouettes in the first corrected atlas before final placement."""
from print_fit import *
from publish import T,CW,CH

def residual():
    k=24
    target=grid_image(np.load(RUN/'lattice.npy'),projected('direct'),k)
    target=cv.copyMakeBorder(target,k//2,k//2,k//2,k//2,cv.BORDER_REPLICATE)
    # Compare the six ink/brightness channels at two scales on the printed area
    # that is actually visible when assembled. A covered rim gives no evidence.
    atlas=cv.imread(str(WEB/'pieces.webp'),cv.IMREAD_UNCHANGED)
    token=np.load(R/'final.npz')['board'].ravel()
    assert np.array_equal(token,np.load(RUN/'adjusted_candidate.npz')['board'].ravel())
    flat=np.load(R/'final.npz')['flags'].any(1)
    # Use the alpha as a continuous coverage weight when resampling.
    def signal_image(bgr):
        z=signal(bgr)
        return np.concatenate([z,cv.GaussianBlur(z,(11,11),2.5)*1.4],axis=2)
    ref=signal_image(target)
    cells=CELL[INNER]
    ref=np.stack([cv.resize(ref[y*k:y*k+2*k,x*k:x*k+2*k],(16,16),interpolation=cv.INTER_LINEAR)
                  for y,x in zip(ROW[cells],COL[cells])])
    r=ref.reshape(len(cells),-1)
    weight=[];pattern=[];labels=[]
    v,u=(np.mgrid[:48,:48].astype('f')+.5)/k-1.
    for c in CELL[RIGHT]:
        y,x=divmod(int(c),X)
        t=token[c]
        if flat[t//4]:continue
        piece=atlas[y*T:(y+1)*T,x*T:(x+1)*T].astype('f')
        for k0 in range(2):
            image=np.rot90(piece,k0).copy()
            alpha=image[:,:,3:4]/255
            rgba=np.dstack((image[:,:,:3]*alpha,alpha))
            pic=cv.remap(rgba,u*(CH if k0 else CW)+T/2-.5,v*(CW if k0 else CH)+T/2-.5,cv.INTER_LINEAR)
            pic=cv.GaussianBlur(pic,(5,5),.91)
            base=signal(pic[:,:,:3]/np.maximum(pic[:,:,3:4],.001))
            soft=cv.GaussianBlur(np.dstack((base*pic[:,:,3:4],pic[:,:,3])),(11,11),2.5)
            z=np.concatenate([base,soft[:,:,:3]/np.maximum(soft[:,:,3:4],.001)*1.4],axis=2)
            for turn in [0,2]:
                w=cv.resize(np.rot90(pic[:,:,3],turn),(16,16),interpolation=cv.INTER_AREA)
                q=cv.resize(np.rot90(z,turn),(16,16),interpolation=cv.INTER_LINEAR)
                weight.append(w/w.sum())
                pattern.append(q)
                labels.append(4*(t//4)+(t+k0+turn)%4)
    w=np.repeat(np.stack(weight)[:,:,:,None],6,axis=3).reshape(len(weight),-1)
    p=np.stack(pattern).reshape(len(weight),-1)
    error=(((p*p)*w).sum(1)[:,None]+w@(r*r).T-2*(w*p)@r.T).clip(.001)
    delta=np.zeros((4*N,N),'f')
    delta[np.ix_(labels,cells)]=np.sqrt(error)
    # Stable, distinctive positions should not move to explain blurred detail.
    scale=(.23+.77*CENTRE)
    cost=(delta-.39)*scale*INNER
    cost[np.repeat(flat,4)]=0
    print('full cut',np.round(np.percentile(delta[token,CELL][CENTRE],[5,25,50,75,95]),4),flush=True)
    np.save(RUN/'render_cost.npy',cost.astype('f'))
if __name__=='__main__':residual()
