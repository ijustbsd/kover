"""Select non-overlapping detections, recover the photographs and locate them on the table."""
from inventory import *
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix, vstack
import sys

COUNT=1000
def select():
    raw=np.load(I/'all_fits.npy')
    m=cv.imread(str(I/'raw_mask.png'),0)
    c=unique(raw,36)
    # Model the foreground as a union of silhouettes. Candidate centres can conflict
    # even if both explain the pixels under their respective centres.
    def solve(c):
        N=len(c)
        pair=cKDTree(c[:,:2]).query_pairs(94,output_type='ndarray')
        d=np.linalg.norm(c[pair[:,0],:2]-c[pair[:,1],:2],axis=1)
        near=pair[d<72]
        # Sparse maximum coverage on an 8 pixel grid. Sample at actual image coordinates.
        y,x=np.where(m[::8,::8]>0)
        pts=np.column_stack((x,y))*8
        row,col=cKDTree(pts).sparse_distance_matrix(cKDTree(c[:,:2]),75,output_type='coo_matrix').nonzero()
        delta=pts[row]-c[col,:2]
        th=c[col,2]
        u,v=np.abs(delta[:,0]*np.cos(th)+delta[:,1]*np.sin(th)),np.abs(delta[:,1]*np.cos(th)-delta[:,0]*np.sin(th))
        hit=((u<=c[col,3]*.51)&(v<=c[col,4]*.51)) | ((v<13)&(u<c[col,3]/2+20))
        row,col=row[hit],col[hit]
        valid=np.flatnonzero(np.bincount(row)>0)
        touches=np.bincount(row)[valid]
        base=c[:,6]*4+np.bincount(col[np.isin(row,valid[touches==1])],minlength=N)*.13
        shared=np.flatnonzero(np.bincount(row)>1)
        ids=np.isin(row,shared)
        rows=np.searchsorted(shared,row[ids])
        K=len(shared)
        mat=coo_matrix((np.r_[-np.ones(len(rows)),np.ones(K)],(np.r_[rows,np.arange(K)],np.r_[col[ids],N+np.arange(K)])),shape=(K,N+K))
        conflict=coo_matrix((np.ones(near.size),(np.arange(near.size)//2,near.ravel())),shape=(len(near),N+K))
        constraints=vstack([np.r_[np.ones(N),np.zeros(K)][None],conflict,mat]).tocsc()
        hi=np.r_[COUNT,np.ones(len(near)),np.zeros(K)]
        lo=np.r_[COUNT,np.full(len(near)+K,-np.inf)]
        res=milp(-np.r_[base,np.full(K,.13)],integrality=np.r_[np.ones(N),np.zeros(K)],bounds=Bounds(0,1),constraints=LinearConstraint(constraints,lo,hi),options=dict(time_limit=45))
        if res.x is None:return None
        return c[res.x[:N]>.5]
    cand=solve(c) if len(c)>=COUNT else None
    if cand is None:
        raise RuntimeError('Need more pose proposals before selecting an inventory')
    stats(cand)
    print('candidate pool',len(c),'changed',sum(cKDTree(np.load(I/'inventory.npy')[:,:2]).query(cand[:,:2])[0]>20))
    return cand

def crop_source(poses,alternate=False):
    base=np.zeros((COUNT,256,256),np.uint8)
    # Compare sharpness in the interiors and prefer close shots. Check registration
    # against the reference before accepting a different view.
    u,v=np.meshgrid(np.arange(-128,128,dtype='f'),np.arange(-128,128,dtype='f'))
    side=256
    axis=np.float32([[0,0],[1,0],[0,1]])
    angle=poses[:,2]
    rot=np.stack([np.cos(angle),-np.sin(angle),np.sin(angle),np.cos(angle)],axis=1).reshape(-1,2,2)
    local=poses[:,None,:2]/2+axis@rot.transpose(0,2,1)/3
    grid=project(local,B)
    refxy=grid.reshape(-1,3,2)[:,0]
    assert len(poses)==COUNT
    best=np.zeros(COUNT)
    alt=np.zeros((COUNT,120,120,3),np.uint8)
    second=np.zeros(COUNT)
    source=np.zeros(COUNT,int)
    imgs=np.zeros((COUNT,side,side,3),np.uint8)
    for n in [4701,4710,4713,4717,4746,4748,4751,4754,4756,4800,4728,4732,4734,4736,4739,4741]:
        zoom=4 if n<=4717 else 1
        if n==4701:
            xy=grid.copy()
        else:
            a=np.load(I/f'map{n}.npz')
            # Piece-wise translations. Do not differentiate a nearest-neighbour field.
            orig=project(grid,np.linalg.inv(a['H'])).reshape(-1,3,2)
            offset=local_field(n,refxy)-orig[:,0]
            xy=(orig+offset[:,None]).reshape(-1,2)
        xy=(zoom*xy.reshape(-1,3,2)+(zoom-1)*.5).astype('f')
        img=photo(n)
        for i,(o,p,q) in enumerate(xy):
            if n!=4701 and min(*o,*(img.shape[1::-1]-o))<160:continue
            mx,my=o[:,None,None]+(p-o)[:,None,None]*u+(q-o)[:,None,None]*v
            piece=cv.remap(img,mx,my,cv.INTER_LINEAR)
            gray=cv.cvtColor(piece,cv.COLOR_BGR2GRAY)
            if n!=4701:
                templ=base[i,78:178,78:178]
                _,cor,_,loc=cv.minMaxLoc(cv.matchTemplate(gray[62:194,62:194],templ,cv.TM_CCOEFF_NORMED))
                if cor<.73: continue
                off=np.float32(loc)-16
                piece=cv.warpAffine(piece,np.float32([[1,0,-off[0]],[0,1,-off[1]]]),(side,side))
            else:
                base[i]=gray
                cor=1
            sharp=cv.Laplacian(cv.GaussianBlur(gray[88:168,88:168],(5,5),1.1),cv.CV_32F).std()
            value=cor**2*(sharp+.5)*(1 if n==4701 else 1.2)
            if alternate and value>second[i]:
                old=imgs[i] if value>best[i] else piece
                alt[i]=cv.resize(old[38:218,38:218],(120,120),interpolation=cv.INTER_AREA)
                second[i]=min(value,best[i])
            if value>best[i]:
                best[i]=value
                source[i]=n
                imgs[i]=piece
        del img
    print('chosen views',np.unique(source,return_counts=True))
    assert source.min()>0
    if alternate:
        print('second views',int((second>0).sum()))
        np.savez(I/'alternate.npz',images=alt,strength=second/best)
        return
    np.savez(I/'poses.npz',poses=poses,ref=refxy,source=source,xy=(refxy-[0,870])/[4080,2160])
    for i,piece in enumerate(imgs): save(P/f'{i:04d}.jpg',piece,1,96)
    save(I/'detail.jpg',sheet(imgs[::25],8),.58)

if __name__=='__main__':
    if 'alternate' in sys.argv:
        crop_source(np.load(I/'poses.npz')['poses'],True)
    else:
        poses=select()
        np.save(I/'chosen.npy',poses)
        crop_source(poses)
