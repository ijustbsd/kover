"""Measure each full printed cut against the rectified ornament in both halves."""
from ornament import *
from publish import make_sprite
from compare import sample,root_mean_diff
from scipy.ndimage import gaussian_filter1d
from reference import sift_bonus

SLOTS=CELL[VISIT]
IDS=START[VISIT]//4
Z=32
W=2*Z

def cuts():
    f=dict(np.load(WORK/'cuts.npz'))
    imgs=dict(zip(f['ids'],f['images']))
    return f,imgs

def canonical(i,raw,photos):
    # A local copy of the crop, with measured tabs, including their visible
    # colour. Never texture a piece with anything from the reference.
    p=raw[i,:,:7]
    seams=[]
    for s in range(4):
        length,depth=(CW,CH) if s%2==0 else (CH,CW)
        _,_,_,dx,w,h,lean=p[s]
        seams.append([length,depth/2,0,np.clip(dx/3,-7,7),np.clip((w+19)/3,10,15),
                      np.clip((h+np.sign(h)*34)/3,-26,26),np.clip(lean/3,-3,3)])
    tile=make_sprite(i,0,p,[False]*4,np.array(seams,'f'),photos.get(i),True)
    y,x=(np.mgrid[:W,:W].astype('f')+.5)/Z-1.
    rgba=tile.astype('f')
    rgba[:,:,3]/=255
    rgba[:,:,:3]*=rgba[:,:,3:]
    return cv.remap(rgba,x*CW+(T-1)*.5,y*CH+(T-1)*.5,cv.INTER_LINEAR)

def inks(img):
    # Opponent channels distinguish a red flower from the equally dark black field.
    b,g,r=cv.split(img.astype('f')/255)
    return np.stack([.26*r+.60*g+.14*b,.85*(r-g),.63*(g-b)],axis=2)

def patches(IDS=IDS, folder=WORK):
    f,imgs=cuts()
    raw=f['profiles'].copy()
    # Only confident measurements may override the usual silhouette on the
    # comparison pass. Export uses a separate joint compatibility check.
    change=f['swapped']&(raw[:,:,14]-f['opp'][:,:,7]>.31)
    raw[change,:7]=f['opp'][change,:7]
    with ThreadPoolExecutor(max_workers=4) as ex:
        data=np.stack(list(ex.map(lambda i:canonical(i,raw,imgs),IDS)))
    np.save(folder/'tiles.npy',data)
    return data

def refs():
    # The box has no evidence for the outer fraction of the second row.
    # Suppress any samples that would clamp to the image boundary.
    g=np.load(RUN/'lattice.npy')
    target=grid_image(g,projected('direct'),Z)
    m=cv.imread(str(I/'box_mask.png'),0)
    visible=np.ones_like(m)*255
    visible[:8]=visible[-8:]=0
    visible[:,:8]=visible[:,-8:]=0
    m[visible==0]=0
    vis=grid_image(g,visible,Z).astype('f')/255
    mask=grid_image(g,m,Z).astype('f')/255
    valid=cv.erode(vis,np.ones((5,5),'uint8'))
    visibility=mask.reshape(Y,Z,X,Z).mean((1,3)).ravel()
    return inks(target),valid,visibility

def layout(tiles, IDS=IDS, SLOTS=SLOTS, folder=WORK):
    ref,valid,vis=refs()
    # Weighted least squares with two independent masks. Incomplete rows are
    # divided by their true visible area, not the nominal area of a cell.
    partial=np.zeros((4*N,N),'f')
    fine=partial.copy()
    soft=partial.copy()
    ink_error=partial.copy()
    for size,sigma,total in [(16,1.25,fine),(10,3.3,soft),(7,5.6,ink_error)]:
        def small(q):
            return cv.resize(q,(size,size),interpolation=cv.INTER_AREA)
        def blur(a):
            return cv.GaussianBlur(a,(0,0),sigma)
        field=blur(ref*valid[:,:,None])/np.maximum(.002,blur(valid))[:,:,None]
        target=np.stack([small(field[y*Z-Z//2:y*Z+3*Z//2,x*Z-Z//2:x*Z+3*Z//2]) for y,x in zip(ROW[SLOTS],COL[SLOTS])])
        coverage=np.stack([small(valid[y*Z-Z//2:y*Z+3*Z//2,x*Z-Z//2:x*Z+3*Z//2]) for y,x in zip(ROW[SLOTS],COL[SLOTS])])
        v=coverage.reshape(len(SLOTS),-1)
        r2=((target**2).sum(3)*coverage).reshape(len(SLOTS),-1)
        rv=(target*coverage[:,:,:,None]).reshape(len(SLOTS),-1)
        pic=[]
        weights=[]
        for tile in tiles:
            b=blur(tile)
            colour=inks(b[:,:,:3]/np.maximum(b[:,:,3:],.001))
            pic.append(small(colour))
            weights.append(small(tile[:,:,3]))
        pic=np.stack(pic);weights=np.stack(weights)
        for k in range(4):
            w=np.rot90(weights,k,axes=(1,2))
            p=np.rot90(pic,k,axes=(1,2))
            w1=w.reshape(len(IDS),-1)
            p1=(p*w[:,:,:,None]).reshape(len(IDS),-1)
            p2=((p*p).sum(3)*w).reshape(len(IDS),-1)
            count=w1@v.T
            error=(p2@v.T+w1@r2.T-2*p1@rv.T)/np.maximum(count,.01)
            ix=np.ix_(4*IDS+k,SLOTS)
            total[ix]=np.sqrt(np.maximum(error,.0001))
            partial[ix]=count/w1.sum(1,keepdims=True)
        print('scale',size,np.round(np.percentile(total[START[SLOTS],SLOTS],[10,50,90]),3),flush=True)
    np.savez(folder/'colour.npz',fine=fine,soft=soft,ink=ink_error,coverage=partial,visible=vis)

def match_core():
    f,imgs=cuts()
    raw=f['profiles']
    other=dict(np.load(I/'alternate.npz'))
    turns=dict(zip(f['ids'],f['transform']))
    grid=np.load(RUN/'lattice.npy')
    feature=sift_bonus(grid.reshape(-1,2))
    for i,v in turns.items():
        if abs(v[2])>.10 or np.linalg.norm(v[:2])>12:feature[4*i:4*i+4]=0.
    # Reuse the previous measurements when the source pose is unchanged.
    for view in ['direct','mirror']:
        a=np.load(RUN/('adjusted_'+view+'.npz'))
        score,delta=a['score'],a['delta']
        K=22
        axis=np.arange(-K//2,K//2)
        y,x=np.meshgrid(axis+.5,axis+.5,indexing='ij')
        mask=((np.maximum(abs(x),abs(y))<10)&~((np.minimum(abs(x),abs(y))<4)&(np.maximum(abs(x),abs(y))>5))).astype('f')
        mask=cv.GaussianBlur(mask,(3,3),.65)
        ref=signal(grid_image(grid,projected(view),K))
        energy=cv.matchTemplate((ref**2).sum(2),mask,cv.TM_CCORR)
        for layer in cv.split(ref):
            energy-=cv.matchTemplate(layer,mask,cv.TM_CCORR)**2/mask.sum()
        norm=np.sqrt(np.maximum(energy,.18))
        penalty=.00125*((x-.5)**2+(y-.5)**2).astype('f')
        for i in f['fresh']:
            pic=crop(i,view,raw,other,imgs,turns)
            q=signal(cv.resize(pic,(K,K),interpolation=cv.INTER_AREA))
            q-=(q*mask[:,:,None]).sum((0,1))/mask.sum()
            q*=mask[:,:,None]
            q/=np.sqrt((q*q).sum()+1.e-4)
            for k in range(4):
                idx=4*i+k
                field=cv.matchTemplate(ref,np.rot90(q,k).copy(),cv.TM_CCORR)/norm
                pad=np.full((Y*K,X*K),-1,'f')
                pad[K//2:Y*K-K//2+1,K//2:X*K-K//2+1]=field
                costs=(pad.reshape(Y,K,X,K).transpose(0,2,1,3).reshape(N,K,K)-penalty).reshape(N,-1)
                best=costs.argmax(1)
                score[idx]=costs[CELL,best]
                delta[idx]=np.column_stack((best%K-K//2,best//K-K//2))
        np.savez(WORK/(view+'.npz'),score=score,delta=delta)
    np.save(WORK/'sift.npy',feature)

def trace():
    f,imgs=cuts()
    a=f['profiles']
    current=LAST['flags']
    p=np.where(current[:,:,None],a[:,:,7:14],a[:,:,:7])
    lines=[]
    for i in CELL:
        im=imgs[i] if i in imgs else read(i)
        lines.extend(sample(i,im,p))
    rgb=np.stack(lines)
    # Three strips inwards from the bevel, on each side of the cut.
    palette=np.float32([[23,18,21],[39,36,133],[92,146,185],[175,195,211]])
    delta=np.sum((rgb[:,:,:,None].astype('f')-palette)**2,axis=-1)
    prob=np.exp(-(delta-delta.min(-1,keepdims=True))/3500)
    prob/=prob.sum(-1,keepdims=True)
    line=gaussian_filter1d(prob[:,:4].mean(1),1.2,axis=1)
    np.save(WORK/'trace.npy',line)
    # Use the full seam only for complementary cuts. At the die joint use
    # the two straight shoulders, with the sides read in opposite directions.
    dist=np.load(I/'distances.npy')
    dist[dist>10]=1.65
    active=np.flatnonzero(~current.ravel())
    for offset in [0,1]:
        t=active[active%2==offset]
        for same in [False,True]:
            if not same and offset==1:continue
            u=t if same else active[active%2!=offset]
            pick=np.r_[3:15:2,38:50:2] if same else np.r_[3:50:2]
            v=np.full((len(t),len(u)),np.inf,'f')
            for shift in [-2,0,2]:
                e=root_mean_diff(line[t][:,pick],line[u][:,::-1][:,pick+shift])
                v=np.minimum(v,e+.007*abs(shift))
            norm=np.sqrt(np.partition(v,7,axis=0)[7].clip(.13,.32)*np.partition(v,7,axis=1)[:,7:8].clip(.13,.32))
            cost=v/norm
            if same:
                cost=(cost+cost.T)*.5
            else:
                cost=.34*dist[np.ix_(t,u)]+.66*cost
            dist[np.ix_(t,u)]=cost
            dist[np.ix_(u,t)]=cost.T
    np.save(WORK/'edges.npy',dist.clip(.55,2.45))
if __name__=='__main__':
    cv.setNumThreads(1)
    layout(patches())
    match_core()
    trace()
