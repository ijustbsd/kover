"""Compare the full print, including the strip of the second row outside the lid."""
from corner_data import *
from scipy.spatial.distance import cdist
from scipy.ndimage import distance_transform_edt
from concurrent.futures import ThreadPoolExecutor

Z=32
TR=(COL>=23)&(ROW<7)
EDGE=(ROW==1)|(ROW==23)|(COL==1)|(COL==38)
RANGE=(TR|BAND|(Q0==0))&~RIM
RANGE&=(Q0<2)|TR
RANGE[POS[ADD]]=True
SLOTS=CELL[RANGE]
IDS=np.r_[B0[RANGE]//4,REMOVE]
IDS=IDS[~np.isin(IDS,ADD)]
assert len(IDS)==len(SLOTS)

def sources():
    raw=np.load(HERE/'profiles.npy')
    p=np.where(FL[:,:,None],raw[:,:,7:14],raw[:,:,:7])
    f,images=cuts()
    return p,images

def signal(im):
    b,g,r=cv.split(im.astype('f')/255.)
    return np.dstack([.24*r+.63*g+.13*b,1.1*(r-g),.93*(g-b)])

def reference():
    # Keep the image at the outer zigzag separate from the unsupported far edge.
    ref=FROZEN['ref']
    direct=cv.imread(str(I/'box_rect.jpg'))
    allmask=np.ones(direct.shape[:2],'uint8')*255
    allmask[[0,-1]]=0
    allmask[:,[0,-1]]=0
    supported=grid_image(GRID,allmask,K)>220
    valid=FROZEN['valid']
    y,x=np.mgrid[:Y*K,:X*K]/K
    depth=np.minimum.reduce([x,y,X-x,Y-y])
    covered=supported&(depth>1.12)
    valid=valid|covered
    # Outside the print we can only constrain the ink family of the border.
    t=ref.copy()
    t[~valid]=[36,34,137]
    weights=np.where(valid,1.,np.where(depth<1.155,.17,.06)).astype('f')
    target=cv.resize(t,(X*Z,Y*Z),interpolation=cv.INTER_AREA)
    valid=cv.resize(weights,(X*Z,Y*Z),interpolation=cv.INTER_AREA)
    field=signal(target)
    field-=np.float32([.040,.009,-.003])
    return field,valid

def photo(i,p,images):
    im=images[i] if i in images else read(i)
    solid=np.zeros((256,256),'uint8')
    poly=np.vstack([contour(p[i,k],FL[i,k],k) for k in range(4)])
    cv.fillPoly(solid,[np.rint(poly+128).astype('i')],255)
    solid=cv.erode(solid,np.ones((11,11),'uint8'))
    b,g,r=cv.split(im)
    solid[(g>110)&(cv.subtract(r,b)<18)&(cv.subtract(g,b)<11)]=0
    x0,y0=p[i,3,1],p[i,0,1]
    y,x=(np.mgrid[-Z:Z,-Z:Z].astype('f')+.5)/Z+.5
    mx=128-x0+(x0+p[i,1,1])*x
    my=128-y0+(y0+p[i,2,1])*y
    w=solid.astype('f')/255.
    pic=np.dstack([signal(im)*w[:,:,None],w])
    return cv.remap(cv.GaussianBlur(pic,(7,7),1.7),mx,my,cv.INTER_LINEAR)

def prepare():
    p,images=sources()
    def one(i):return photo(i,p,images)
    with ThreadPoolExecutor(max_workers=4) as ex:
        tiles=np.stack(list(ex.map(one,CELL)))
    np.save(HERE/'photographs.npy',tiles)
    # Oriented traces are used for neighbour comparisons on the real bevel.
    traces=[]
    for i in CELL:traces.extend(sample(i,images[i] if i in images else read(i),p))
    traces=np.array(traces)
    tr=signal(traces.reshape(-1,53,3)).reshape(4*N,5,53,3)
    tr=gaussian_filter1d(tr[:,:4].mean(1),1.25,axis=1)
    np.save(HERE/'traces.npy',tr)
    return tiles

def layers(field,valid,sigma):
    def blur(a):return cv.GaussianBlur(a,(0,0),sigma)
    count=blur(valid)
    return blur(field*valid[:,:,None])/np.maximum(count[:,:,None],.0001)

def rank(tiles):
    ref,weight=reference()
    ref=np.pad(ref,[(Z,Z),(Z,Z),(0,0)],mode='edge')
    weight=np.pad(weight,Z,mode='edge')
    def windows(array):
        return np.stack([array[Z*y+Z//2:Z*y+5*Z//2,Z*x+Z//2:Z*x+5*Z//2]
                         for y,x in zip(ROW[SLOTS],COL[SLOTS])])
    cost=np.zeros((4*N,N),'f')
    for sigma,level in [(1.85,1.3),(4.,1.6)]:
        dst=windows(layers(ref,weight,sigma))
        v=windows(weight)
        def small(a):
            return np.stack([cv.resize(z,(16,16),interpolation=cv.INTER_AREA) for z in a])
        tgt=small(dst);w=small(v)
        zz=small([cv.GaussianBlur(z,(0,0),sigma) for z in tiles[IDS]])
        photo=zz[:,:,:,:3]/np.maximum(.0001,zz[:,:,:,3:])
        cover=zz[:,:,:,3]
        def vec(a):return a.reshape(len(a),-1)
        wr,wr2=vec(w[:,:,:,None]*tgt),vec(w*(tgt*tgt).sum(3))
        den=vec(w)
        for k in range(4):
            norm=np.rot90(cover,k,axes=(1,2))
            c=np.rot90(photo,k,axes=(1,2))
            delta=vec(norm)@wr2.T+vec((c*c).sum(3)*norm)@den.T-2*vec(c*norm[:,:,:,None])@wr.T
            cost[np.ix_(4*IDS+k,SLOTS)]+=level*np.sqrt(np.maximum(.0001,delta/(vec(norm)@den.T+.01)))
    print('ranked',len(SLOTS),flush=True)
    np.save(HERE/'coarse.npy',cost)

def fine(tiles):
    ref,w=reference()
    ref=layers(ref,w,1.8)
    h=23
    r=5
    yy,xx=np.mgrid[-r:r+1,-r:r+1]
    penalty=.00032*(xx*xx+yy*yy)
    cost=np.load(HERE/'coarse.npy')
    pos=ortho(4*IDS[:,None],B0[SLOTS]%2)
    s=np.minimum(cost[pos,SLOTS],cost[pos+2,SLOTS])
    near=(s<=np.partition(s,26,axis=0)[26])|(s<=np.partition(s,7,axis=1)[:,7:8])
    near|=(IDS[:,None]==B0[SLOTS]//4)
    exact=np.zeros((4*N,N),'f')+.40
    def one(j):
        i=IDS[j]
        img=cv.GaussianBlur(tiles[i],(11,11),1.8)
        for k in range(4):
            ok=near[j]&((B0[SLOTS]%2)==(k%2))
            p=np.rot90(img,k)[Z-h:Z+h,Z-h:Z+h].copy()
            pic=p[:,:,:3]/np.maximum(p[:,:,3:],.0001)
            v=p[:,:,3]
            for c in SLOTS[ok]:
                x,y=COL[c]*Z+Z//2,ROW[c]*Z+Z//2
                sub=ref[y-h-r:y+h+r,x-h-r:x+h+r]
                mask=v*w[y-h:y+h,x-h:x+h] if EDGE[c] else v
                d=cv.matchTemplate((sub*sub).sum(2),mask,cv.TM_CCORR)
                d+=((pic*pic).sum(2)*mask).sum()-2*cv.matchTemplate(sub,pic*mask[:,:,None],cv.TM_CCORR)
                err=d/max(mask.sum(),1)+penalty
                exact[i*4+k,c]=np.sqrt(max(.0001,err.min()))
    with ThreadPoolExecutor(max_workers=5) as ex:
        list(ex.map(one,range(len(IDS))))
    np.save(HERE/'fine.npy',exact)

if __name__=='__main__':
    cv.setNumThreads(1)
    a=prepare()
    rank(a)
    fine(a)
