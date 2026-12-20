"""Direct matching against the frozen photograph for weak spots. Penalise
replacements where the unshifted print would lose a distinctive mark."""
from corner_match import *
from alignment_mesh import field

def run():
    q=np.load(HERE/'photographs.npy')[IDS]
    src=FROZEN['ref']
    valid=FROZEN['valid']
    m=np.pad(cv.resize(valid.astype('f'),(X*Z,Y*Z)),Z)
    # Evaluate smoothed brightness across the photographed part of each cell.
    ref=cv.resize(src,(X*Z,Y*Z),interpolation=cv.INTER_AREA)
    a=cv.GaussianBlur(signal(ref),(0,0),Z*.12)
    target=np.pad((a-np.float32([.036,.007,.003])),[(Z,Z),(Z,Z),(0,0)],mode='edge')
    def views(a):
        return np.stack([a[(y*Z+16):(y*Z+80),(x*Z+16):(x*Z+80)] for y,x in zip(ROW[SLOTS],COL[SLOTS])])
    def small(a):
        return np.stack([cv.resize(v,(17,17),interpolation=cv.INTER_AREA) for v in a])
    def vec(a):return a.reshape(len(a),-1)
    ref=small(views(target))*np.float32([1,.55,.34])
    weights=small(views(m))
    k=vec(weights*(ref**2).sum(3))
    w=vec(weights)
    d=vec(weights[:,:,:,None]*ref)
    loss=np.zeros((N*4,N),'f')
    samples=small([cv.GaussianBlur(p,(0,0),Z*.105) for p in q])
    for r in range(4):
        im=np.rot90(samples,r,axes=(1,2))
        mask=im[:,:,:,3]
        z=im[:,:,:,:3]/np.maximum(.001,mask[:,:,:,None])*np.float32([1,.55,.34])
        err=vec((z**2).sum(3)*mask)@w.T+vec(mask)@k.T-2*vec(z*mask[:,:,:,None])@d.T
        normal=np.maximum(vec(mask)@w.T,12)
        loss[np.ix_(IDS*4+r,SLOTS)]=np.maximum(.0001,err/normal)
    effective=loss-np.minimum(loss[B0,CELL],.027)
    # Emphasise the circular flowers interrupted by erroneous pieces.
    scale=np.where(TR,19.,9.)
    scale[TR&EDGE]=9
    np.save(HERE/'residual.npy',effective*scale)
if __name__=='__main__':run()
