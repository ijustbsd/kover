"""Use matching motifs and cut measurements on the opposite half as a soft prior.
All comparisons refer to physical pieces. No image from the left half is exported on the right.
"""
from print_fit import *
from scipy.spatial.distance import cdist

def signals(adjust=False):
    old=np.load(BASE/'final.npz')
    raw,fresh,_=samples(adjust)
    grid=np.load(RUN/'lattice.npy')
    # Grid coordinates vary across the image. Sample in the frame of each cell
    # including the protrusions of the piece. The last row of padding is irrelevant.
    k=24
    ref=grid_image(grid,projected('direct'),k)
    target=cv.copyMakeBorder(ref,6,6,6,6,cv.BORDER_REPLICATE)
    col=np.stack([target[r*k:r*k+36,c*k:c*k+36] for r,c in np.ndindex(Y,X)])
    def smooth(q):
        # Compare local luminance and red ink on a coarser scale than the
        # texture correlations. Exclude table pixels on the cut boundary.
        z=signal(q)
        return cv.resize(cv.GaussianBlur(z,(9,9),2.3),(12,12),interpolation=cv.INTER_AREA)
    patches=np.stack([cv.resize(normalized(fresh[i] if i in fresh else read(i),raw[i])[10:130,10:130],(36,36),interpolation=cv.INTER_AREA) for i in range(N)])
    photos=np.stack([smooth(im) for im in patches])
    basis=stamp()
    w=cv.resize(basis,(12,12),interpolation=cv.INTER_AREA)
    w=np.sqrt(w/w.sum())[:,:,None]
    vec=(photos*w).reshape(N,-1)
    # Keep the frame as an option even if the box did not show that part.
    mirror=4*(PRE[::-1]//4)+(PRE[::-1]+2)%4
    quality=old['quality'].ravel()[::-1]
    pri=np.load(RUN/'refit_direct.npz')['score']
    strength=pri[mirror,CELL]
    trust=np.clip((strength-.43)/.33,0,1)*(.35+.325*quality)
    trust[RIM]=.46
    observed=np.stack([smooth(pic) for pic in col])
    print_cost=np.zeros((4*N,N),'f')
    geo=np.zeros_like(print_cost)
    opposite=np.zeros_like(print_cost)
    for k in range(4):
        ix=CELL[RIGHT&(PARITY==k%2)]
        posed=np.rot90(observed[ix],-k,axes=(1,2))
        basis=(posed*w).reshape(len(ix),-1)
        cmp=cdist(vec[POOL],basis)
        t=4*POOL+k
        indices=np.ix_(t,ix)
        print_cost[indices]=cmp
        r=(mirror[ix]-k)%4
        assert (r%2==0).all()
        other=photos[mirror[ix]//4].copy()
        other[r==2]=other[r==2,::-1,::-1]
        opposite[indices]=cdist(vec[POOL],(other*w).reshape(len(ix),-1))
        # Compare measured scales, shoulder offsets and neck widths. Reduce
        # influence where the boundary is unreliable or a table edge is visible.
        a=raw[POOL][:,:,[1,2,3,4,5,6]]
        b=raw[mirror[ix,None]//4,(r[:,None]+np.arange(4))%4][:,:,[1,2,3,4,5,6]]
        z=np.float32([6,.075,5.2,3.2,5.7,5.7])
        gap=np.zeros((len(t),len(ix)))
        for s in range(4):
            gap+=np.minimum(cdist(a[:,s]/z,b[:,s]/z),4.)/4
        geo[indices]=gap
    colour=(print_cost-.20)*INNER
    pair=(opposite-.20)*trust
    shape=(geo-2.6)*(.25+.75*trust)
    np.savez(RUN/('adjusted_pairs.npz' if adjust else 'pairs.npz'),colour=colour,pair=pair,shape=shape,trust=trust)
    z=np.load(RUN/'candidate.npz')['board'].ravel()
    for label,f in [('target',colour),('rotated',pair),('shape',shape)]:
        print(label,np.round(np.percentile(f[z,CELL][CENTRE],[5,25,50,75,95]),3))
if __name__=='__main__':signals('adjust' in sys.argv)
