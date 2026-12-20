"""Compare complete printed pieces across the old left/right and border partitions."""
from alignment_base import *
from ornament_score import patches, layout, refs, Z
from print_fit import PARITY
from concurrent.futures import ThreadPoolExecutor

# Respect the measured die direction at every position. Retain the known
# irregular joint and the edge of the puzzle for which the lid has no print.
SPECIAL=(INITIAL%2!=PARITY)|(abs(COL-19.5)<1)
MOBILE=~(RIM|SPECIAL)
LOC=CELL[MOBILE]
PART=INITIAL[LOC]//4

def dense():
    # Search a small translation on each shortlisted pair, not an arbitrary
    # deformation of the image. The reference is held fixed throughout.
    z=np.load(OUT/'colour.npz')
    s=np.load(WORK/'direct.npz')['score']
    alt=np.load(WORK/'mirror.npz')['score']
    coarse=.46*z['fine']+.34*z['soft']+.2*z['ink']
    score=coarse-.10*(.55*s+.45*alt)+.022*abs(s-alt)
    valid=np.isin(CELL,PART).repeat(4)[:,None]&MOBILE
    valid&=(np.arange(4*N)[:,None]%2==INITIAL%2)
    score[~valid]=5
    selected=(score<=np.partition(score,24,axis=0)[24])|(score<=np.partition(score,6,axis=1)[:,6:7])
    selected[INITIAL,CELL]=True
    selected&=valid
    ref,valid_area,_=refs()
    def layers(im):
        mid=cv.GaussianBlur(im,(7,7),1.15)
        low=cv.GaussianBlur(im,(13,13),2.35)
        return np.dstack([low,(mid[:,:,0]-low[:,:,0])*1.45]).astype('f')
    field=layers(ref)
    # Offset correction is common to all pieces, estimated from the whole
    # photographed rug. These normalized values are for measurement only.
    field[:,:,:3]-=np.float32([.039,.022,.002])
    dist=coarse.copy()+.045
    deltas=np.zeros((4*N,N,2),np.int8)
    tiles=np.load(OUT/'tiles.npy')
    radius=4
    h=Z*3//4
    y,x=np.mgrid[-radius:radius+1,-radius:radius+1]
    prior=.00031*(x*x+y*y)
    def measure(j):
        i=PART[j]
        tile=tiles[j]
        q=cv.GaussianBlur(tile,(5,5),.9)
        b,g,r=cv.split(q[:,:,:3]/np.maximum(q[:,:,3:],.002)/255)
        image=np.stack([.25*r+.62*g+.13*b,.9*(r-g),.56*(g-b)],axis=-1)
        feature=layers(image)[Z-h:Z+h,Z-h:Z+h]
        mask=cv.erode(tile[:,:,3],np.ones((5,5),'uint8'))[Z-h:Z+h,Z-h:Z+h]
        for k in range(4):
            t=i*4+k
            p=np.rot90(feature,k).copy()
            w=np.rot90(mask,k).copy()
            norm=(p*p*w[:,:,None]).sum()
            for c in CELL[selected[t]]:
                cy=(ROW[c]*Z+Z//2);cx=(COL[c]*Z+Z//2)
                region=field[cy-h-radius:cy+h+radius,cx-h-radius:cx+h+radius]
                if min(ROW[c],COL[c],X-1-COL[c],Y-1-ROW[c])==1:
                    # Do not use the repeated pixel extension at a cropped edge.
                    use=valid_area[cy-h:cy+h,cx-h:cx+h]
                    v=(w*cv.erode(use,np.ones((7,7),'uint8'))).astype('f')
                    n=(p*p*v[:,:,None]).sum()
                else:v=w;n=norm
                error=cv.matchTemplate((region**2).sum(2),v,cv.TM_CCORR)
                error+=n-2*cv.matchTemplate(region,p*v[:,:,None],cv.TM_CCORR)
                value=error/max(1.,v.sum())+prior
                idx=int(value.argmin())
                dist[t,c]=np.sqrt(max(.0001,value.ravel()[idx]))
                deltas[t,c]=[idx%len(x)-radius,idx//len(x)-radius]
    with ThreadPoolExecutor(max_workers=5) as pool:
        for j,_ in enumerate(pool.map(measure,range(len(PART)))):
            if j%200==199:print('dense matches',j+1,flush=True)
    print('selected',selected.sum(),'error',np.round(np.percentile(dist[INITIAL, CELL][MOBILE],[5,25,50,75,95]),3))
    np.savez(OUT/'dense.npz',fit=dist,delta=deltas)

if __name__=='__main__':

    cv.setNumThreads(1)
    if 'reuse' not in sys.argv:layout(patches(PART,OUT),PART,LOC,OUT)
    dense()
