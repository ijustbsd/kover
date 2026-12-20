"""Use the stripe and rounded corners to correct side classifications.
Codes are the quarter-turns which bring the straight side to the top on
these photos, determined on the contact sheets before the layout search.
"""
from corner_rim import *
from solve import boundary
from publish import make_sprite, shared, contour
from scipy.ndimage import gaussian_filter1d
from compare import sample
from ornament_export import joint

POS=np.argsort(B0//4)
RING=np.r_[B0[RIM]//4,ADD]
RING=RING[~np.isin(RING,REMOVE)]
assert len(set(RING))==126
FLAT=np.load(HERE/'rank.npy').argmin(1)
for i,k in {897:3,649:1,874:3,966:1,798:2}.items():FLAT[i]=k
# The fourth side of the braid is noticeably thinner on the box-right
# pieces than on the other three. Preserve the actual rounded edges.
END={0:(880,3),39:(464,0),999:(681,2),960:(881,0)}
FL=np.zeros((N,4),bool)
FL[RING,FLAT[RING]]=True
for c,(i,k) in END.items():FL[i]=np.roll(SIDES[c],k)
RUNS=np.hstack([v[0,1:-1] for v in SIDELIST])
DIR=np.hstack([np.full_like(v[0,1:-1],k) for k,v in enumerate(SIDELIST)])
EDGES=RING[~np.isin(RING,CORNERS)]
# Keep an unresolved piece at the old central join, away from the corner.
ANCHOR=980
def profiles():
    raw,images,_,_,_=joint(B0,PRE['flags'],HERE)
    ids=np.r_[RING,REMOVE]
    ims=[images[i] if i in images else read(i) for i in ids]
    dims=np.load(WORK/'registered.npz')['poses'][ids,3:5]
    a=measure(ims,dims)
    alt=measure(ims,dims,True)
    raw[ids]=a
    for j,i in enumerate(ids):
        use=(a[j,:,14]-alt[j,:,14]>.12)&~FL[i]
        raw[i,use,:7]=alt[j,use,:7]
    # A neighbour touching a cut can look like an outward tab. Resolve
    # these particular silhouettes by viewing both the overview and crops.
    overrides={547:'--++',756:'++--',904:'+-++',672:'--+-',897:'++--',
               880:'++--',881:'-+--',464:'---+',681:'-++-',874:'+---',
               518:'---+',702:'---+',820:'-++-',364:'+--+',867:'++--',
               385:'-++-',432:'+--+',818:'-++-',751:'+--+',811:'++--',
               860:'--++',739:'+--+',649:'+--+',311:'-++-',583:'-++-'}
    for i,signs in overrides.items():
        j=np.where(ids==i)[0][0]
        for k,s in enumerate(signs):
            if FL[i,k]:continue
            raw[i,k,:7]=(a if (s=='+')==(k%2==1) else alt)[j,k,:7]
    return raw,images

def data():
    raw,images=profiles()
    np.save(HERE/'profiles.npy',raw)
    p=np.where(FL[:,:,None],raw[:,:,7:14],raw[:,:,:7])
    # Sort by width of the gold border in the photographic crops. Its position
    # relative to the straight cut tells us which side of the rug a piece fits.
    braid=np.zeros((N,4))
    for i in RING:
        for k in np.flatnonzero(FL[i]):
            im=np.rot90(images[i] if i in images else read(i),k)
            b,g,r=cv.split(im.astype('f'))
            gold=np.clip((g-b-10)/23,0,1)*np.clip((g-60)/88,0,1)
            r0=int(128-p[i,k,1])
            line=gaussian_filter1d(gold[:,78:178].mean(1),2)
            # Cross the red field on each side of the braid.
            y=np.arange(r0+13,r0+82)
            delta=line[y]-.5*line[y-11]-.5*line[y+11]
            idx=y[np.argmax(delta)]
            braid[i,k]=(idx-r0)/(p[i,k,1]+p[i,(k+2)%4,1])
    np.save(HERE/'braid.npy',braid)
    order=EDGES[np.argsort(braid[EDGES,FLAT[EDGES]])]
    labels=[]
    for i in order:
        k=FLAT[i]
        v=np.roll(p[i],-k,axis=0)
        labels.append(f'{i} {round(braid[i,k]*100)} '+''.join('+' if h>0 else '-' for h in v[1:,5]))
    save(HERE/'sorted.jpg',mosaic(order*4+FLAT[order],images,labels,12,.515))
    print('corner',np.round(braid[CORNERS],2))
    for j,v in enumerate([order[:23],order[23:46],order[46:]]):
        print(j,np.bincount(FLAT[v]%2),np.sum(p[v,(FLAT[v]+2)%4,5]<0))
    print('add',POS[ADD])
if __name__=='__main__':data()
