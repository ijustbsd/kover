"""Fit a lattice to the votes, then compare the actual pieces with the cover print.
Measurements are made on the photographs. No pixels from the box are used in the sprites.
"""
from grid import *
from itertools import product
from arrange import X,Y,scores,overview,DIRECTIONS
from scipy.ndimage import distance_transform_edt
N=X*Y

def lattice():
    a=np.load(I/'cluster_votes.npy')
    pos=a[:,2:4]
    yy,xx=np.mgrid[:Y,:X]
    z=np.stack((xx,yy),axis=-1).reshape(-1,2)
    # Determine dominant lattice pitch and phase separately for both axes.
    origin=[]
    step=[]
    for i,n in enumerate([X,Y]):
        freq=np.arange(82,111,.05)
        strength=np.mean(np.exp(2j*np.pi*pos[:,i,None]/freq),axis=0)
        k=np.argmax(abs(strength))
        h=freq[k]
        offset=np.angle(strength[k])*h/(2*np.pi)
        centre=np.array([U,V])[i]/2-(n-1)*h/2
        origin.append(offset+h*round((centre-offset)/h))
        step.append(h)
    loc=np.rint((pos-origin)/step).astype(int)
    phase=np.bincount((np.sum(loc,1)+np.rint(a[:,1]).astype(int))%2).argmax()
    grid=z*step+origin
    for t in range(4):
        d,k=cKDTree(grid).query(pos)
        good=(d<32)&((z[k].sum(1)+np.rint(a[:,1]).astype(int))%2==phase)
        # A low order correction accounts for lens distortion in the reference frame.
        u,v=((z-[X/2,Y/2])/[X/2,Y/2]).T
        design=np.column_stack([np.ones(N),u,v,u*v,u*u,v*v])
        base=grid.copy()
        for j in range(2):
            w=least_squares(lambda w:np.r_[design[k[good]]@w+base[k[good],j]-pos[good,j],2*w],np.zeros(6),loss='soft_l1',f_scale=6.).x
            grid[:,j]=base[:,j]+design@w
    print('phase',phase,'grid',np.round(grid[[0,X-1,N-X,-1]],1),'median inlier distance',np.median(d[good]))
    return grid,phase

def colors(a):
    # Four ink families, with modest exposure normalization.
    p=np.float32([[20,16,23],[42,37,145],[100,149,192],[190,205,223]])
    b=a.astype('f')
    b=np.minimum(b,245)
    dist=np.stack([np.sum((b-c)**2,axis=-1) for c in p],axis=-1)
    q=np.exp(-(dist-dist.min(-1,keepdims=True))/2300)
    return q/q.sum(-1,keepdims=True)

def covers(grid):
    img=cv.imread(str(I/'box_rect.jpg'))
    mask=cv.imread(str(I/'box_mask.png'),0)
    # The carpet has approximate central symmetry. For the occluded part only, use
    # a rotated copy to estimate the print. Such positions are flagged separately.
    covered=mask==0
    img[covered]=img[::-1,::-1][covered]
    ext=np.mgrid[-36:36,-36:36][::-1].transpose(1,2,0).astype('f')
    views=[]; masks=[]
    for x,y in grid:
        uv=ext*[96.2/44,100.4/44]+[x,y]
        views.append(cv.remap(img,uv.astype('f'),None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE))
        masks.append(cv.remap(mask,uv.astype('f'),None,cv.INTER_NEAREST)[14:58,14:58].mean()/255)
    return np.stack(views),np.array(masks)

def pieces():
    a=np.load(I/'profiles.npy')
    return np.stack([cv.resize(normalized(read(i),a[i])[30:110,30:110],(44,44),interpolation=cv.INTER_AREA) for i in range(N)])

def small(a):
    return np.array([cv.resize(v,(9,9),interpolation=cv.INTER_AREA) for v in a]).reshape(len(a),-1)

def coarse(pics,refs,parity):
    a=np.arange(N)
    cost=np.full((4*N,N),5,'f')
    for h in [0,1]:
        slots=np.where((a//X+a%X+parity)%2==h)[0]
        image=np.vstack([np.rot90(pics,h,axes=(1,2)),np.rot90(pics,h+2,axes=(1,2))])
        f=small(image[:,6:-6,6:-6])
        best=np.full((2*N,len(slots)),np.inf,'f')
        for dy,dx in product((-7,0,7),repeat=2):
            v=small(refs[slots,20+dy:52+dy,20+dx:52+dx])
            distance=(np.sum(f*f,1)[:,None]+np.sum(v*v,1)-2*f@v.T)/81
            best=np.minimum(best,distance+.00028*(dy**2+dx**2))
        cost[h::4,slots]=best[:N]
        cost[h+2::4,slots]=best[N:]
    return cost

def sift_bonus(grid):
    a=np.load(I/'box_sift.npy')
    a=a[(a[:,4]>.50)&(a[:,4]<.92)]
    dist,k=cKDTree(grid).query(a[:,2:4])
    bonus=np.zeros((4*N,N),'f')
    strength=np.maximum(.87-a[:,5],0)*np.exp(-.5*(dist/21)**2)*np.exp(-.5*(a[:,6]/.074)**2)
    np.add.at(bonus,(4*a[:,0].astype(int)+a[:,1].astype(int),k),strength)
    return 1-np.exp(-bonus*2.5)

def refined(cost,pics,refs,bonus,phase):
    # Search translations in the best candidates with a masked comparison.
    candidates=cost-.37*bonus
    want=np.zeros_like(candidates,bool)
    want[np.argpartition(candidates,25,axis=0)[:25],np.arange(N)]=True
    want[np.arange(4*N)[:,None],np.argpartition(candidates,10,axis=1)[:,:10]]=True
    out=cost+.105
    for idx in range(4*N):
        cells=np.flatnonzero(want[idx])
        q=np.ascontiguousarray(np.rot90(pics[idx//4],idx%4)[5:-5,5:-5])
        penalty=.00039*np.sum(np.mgrid[-14:15,-14:15]**2,axis=0)
        for k in cells:
            match=cv.matchTemplate(refs[k,5:-5,5:-5],q,cv.TM_SQDIFF)
            out[idx,k]=(match/(34*34)+penalty).min()
    return out

def main():
    grid,phase=lattice()
    views,vis=covers(grid)
    photos=pieces()
    save(I/'lattice.jpg',sheet(views[:,14:58,14:58],X),.67)
    bonus=sift_bonus(grid)
    pix=colors(photos)
    ref=colors(views)
    coarse_score=coarse(pix,ref,phase)
    print('coarse',np.round(np.percentile(coarse_score.min(0),[5,25,50,75,95]),3),'visibility',sum(vis>.8),flush=True)
    np.savez(I/'box_coarse.npz',grid=grid,phase=phase,vis=vis,cost=coarse_score,bonus=bonus)
    detail=refined(coarse_score,pix,ref,bonus,phase)
    np.savez(I/'evidence.npz',grid=grid,phase=phase,vis=vis,cost=detail,bonus=bonus)
    print('refined',np.percentile(detail.min(0),[5,25,50,75,95]))
if __name__=='__main__':
    main()
