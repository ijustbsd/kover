"""Review tile-level alternatives against the full extent of the motifs.
Re-render active cuts with real neighbours before keeping any exchange.
"""
from ornament_export import *
from ornament_report import reference, evaluate, K
from publish import make_sprite

def tone_cost():
    # Measure the fit of the interior print to the target in lattice coordinates.
    # This applies a penalty to displacing the central red flowers even when
    # the nearest small feature or a dark outline would otherwise match.
    data=np.load(WORK/'tiles.npy')
    k=32
    ref=grid_image(np.load(RUN/'lattice.npy'),projected('direct'),k)
    def channels(v):
        b,g,r=cv.split(v.astype('f')/255)
        val=.30*r+.58*g+.12*b
        return np.stack([val,.9*(r-g),.65*(g-b)],axis=2)
    frame=channels(ref)
    loc=CELL[CAP|SUPPORT]
    dense=np.zeros((4*N,N),'f')
    for sigma,scale in [(2.7,.54),(5.0,.46)]:
        ref=cv.GaussianBlur(frame,(0,0),sigma)
        truth=np.stack([ref[y*k:(y+1)*k,x*k:(x+1)*k][1::3,1::3] for y,x in zip(ROW[loc],COL[loc])])
        # Estimate the brightness bias of photographed pieces vs cover ink,
        # keeping hue and contrast differences in the objective.
        truth=truth-np.float32([.030,.024,.003])
        print_data=[];alpha=[]
        for q in data:
            blur=cv.GaussianBlur(q,(0,0),sigma)
            pic=channels(blur[:,:,:3]/np.maximum(blur[:,:,3:4],.002))
            print_data.append(pic[16:48,16:48])
            alpha.append(q[16:48,16:48,3])
        for rotation in range(4):
            v=np.rot90(np.stack(print_data),rotation,axes=(1,2))[:,1::3,1::3]
            w=np.rot90(np.stack(alpha),rotation,axes=(1,2))[:,1::3,1::3]
            w=w/np.maximum(1,w.sum((1,2),keepdims=True))
            for n in range(0,len(loc),12):
                ix=loc[n:n+12]
                residual=v[:,None]-truth[None,n:n+12]
                # Smooth absolute deviation downweights uncertain foreground.
                err=np.sqrt(.0005+(residual**2).sum(4))
                dense[np.ix_(4*IDS+rotation,ix)]+=scale*(w[:,None]*err).sum((2,3))
    np.save(WORK/'tone.npy',dense)
    return dense

def refine():
    first=np.load(WORK/'candidate.npz')
    start=first['board'].ravel()
    cost=np.load(WORK/'objective.npy')
    np.savez(WORK/'first.npz',**dict(first))
    np.save(WORK/'first_cost.npy',cost)
    soft=tone_cost()
    d=joint_distance()
    params=[
        (5.,1.,1.,.16),(8.,1.15,1.1,.14),(10.,1.5,1.25,.15),
        (12.,1.9,1.5,.16),(15.,2.1,1.8,.13),(8.,2.2,1.7,.16),
        (10.,2.4,2.1,.14),(6.,1.5,2.,.15)]
    trials=[];costs=[]
    for j,(weight,inner,lower,edge) in enumerate(params):
        weights=np.where(abs(COL-19.5)<2,inner,1.)*np.where(BOTTOM,lower,1.)
        f=(cost+weight*(soft-.12)*(CAP|SUPPORT)).astype('f')
        f[:,CAP]*=weights[CAP]
        # Keep confident matching details on the black frame while trying
        # exchanges among ambiguous floral prints and corner inserts.
        f[start,CELL]-=.025+.09*BAND
        b=trial(f,d,edge,j)
        print(j,'moves',np.sum(b!=start),'tone',np.round([soft[b,CELL][q].mean() for q in [TOP,BOTTOM]],4),
              'seams',round(np.nanmean(scores(b.reshape(Y,X),d).reshape(N,4)[CAP]),3),flush=True)
        costs.append(f)
        trials.append(b)
    np.savez(WORK/'review.npz',board=start,trials=trials)
    np.save(WORK/'review_cost.npy',np.mean(costs,axis=0))

if __name__=='__main__':refine()
