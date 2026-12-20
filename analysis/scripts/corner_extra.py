from corner_rim import *
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree

def find():
    # Search the full table regardless of the centre estimates. Probe both
    # scales of the yellow braid, at all orientations, with a red surround.
    im=cv.imread(str(I/'raw_table.jpg'))
    b,g,r=cv.split(im.astype('f'))
    chroma=np.clip(((r-g)*.6 + (r-b)*.4-20)/42,0,1)
    gold=np.clip((g-b-9)/20,0,1)*np.clip((g-56)/64,0,1)
    chip=cv.GaussianBlur(gold,(5,5),1.2)
    red=cv.GaussianBlur(chroma,(5,5),1.3)
    # Map the braid on the side of the red field with reversed polarity as well.
    yy,xx=np.where((chip[::3,::3]>.42)&(red[::3,::3]>.36))
    x,y=xx*3,yy*3
    print(len(x))
    best=np.zeros(len(x));turns=best.copy()
    for angle in np.linspace(0,2*np.pi,84,endpoint=False):
        c,s=np.cos(angle),np.sin(angle)
        def lines(u,v,field):
            a=np.zeros(len(x))
            for q in u:
                dx,dy=round(c*q-s*v),round(s*q+c*v)
                a+=field[(y+dy)%len(red),(x+dx)%red.shape[1]]
            return a/len(u)
        run=np.arange(-33,34,5)
        val=.65*lines(run,0,chip)+.70*lines(run,-8,red)+.74*lines(run,8,red)-.32*lines(run,9,chip)-.25*lines(run,-8,chip)
        val+=.40*lines(run,17,red)-.55*lines(run,-26,red)-.40*lines(run,-40,red)
        use=val>best
        turns[use]=angle
        best[use]=val[use]
    pos=np.load(WORK/'registered.npz')['poses']
    capture=np.r_[B0[RIM]//4,ADD,966,718]
    capture=capture[~np.isin(capture,REMOVE)]
    cand=np.column_stack((x-np.sin(turns)*20,y+np.cos(turns)*20))
    d,ix=cKDTree(pos[capture,:2]).query(cand)
    approved=(d>60)&(best>.87)
    loc=cand[approved];a=turns[approved]
    vals=best[approved]
    take=[]
    for j in np.argsort(-vals):
        if take and np.min(np.linalg.norm(loc[take]-loc[j],axis=1))<65:continue
        take.append(j)
        if len(take)>=60:break
    out=[]
    near=cKDTree(pos[:,:2])
    for j in take:
        x,y=loc[j];s,c=np.sin(a[j]),np.cos(a[j])
        d,i=near.query([x,y])
        v,u=np.mgrid[-97:98,-97:98]
        t=cv.remap(im,(x+u*c-v*s).astype('f'),(y+v*c+u*s).astype('f'),cv.INTER_LINEAR)
        cv.putText(t,f'{i} {d:.0f} {vals[j]:.2f}',(5,188),0,.65,(0,173,255),2,cv.LINE_AA)
        out.append(t)
    np.save(HERE/'stripe.npy',np.c_[loc[take],a[take],vals[take]])
    while len(out)%8:out.append(np.zeros_like(out[0]))
    print(len(take))
    save(HERE/'stripe2.jpg',sheet(out,8))
if __name__=='__main__':find()
