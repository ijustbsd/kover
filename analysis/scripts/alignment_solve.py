"""Joint one-to-one assignment, with fill, contour and across-cut checks."""
from alignment_cost import *
from ornament_solve import joint_distance
from solve import scores, neighbors, DIRECTIONS
from scipy.optimize import linear_sum_assignment

def measures():
    a,b=[np.load(WORK/(v+'.npz'))['score'] for v in ('direct','mirror')]
    e=dict(np.load(OUT/'colour.npz'))
    e['sift']=np.load(WORK/'sift.npy')
    e['fineShift']=np.load(OUT/'dense.npz')['fit']
    e['a'],e['b']=a,b
    e['sim']=.55*a+.45*b
    e['eligible']=np.isin(CELL,PART).repeat(4)[:,None]&MOBILE
    e['eligible']&=np.arange(4*N)[:,None]%2==INITIAL%2
    e['threshold']=np.partition(np.where(e['eligible'],e['sim'],-1.),-3,axis=0)[-3]
    # A rearrangement must not break a clear match merely to free up
    # another tile for a weakly constrained part of the pattern.
    incumbent=e['sim'][INITIAL,CELL]
    lower=incumbent-np.choose(GRADE,[.27,.135,.064])
    e['eligible']&=e['sim']>=lower
    e['eligible']&=(e['fineShift']<=e['fineShift'][INITIAL,CELL]+np.choose(GRADE,[.10,.064,.033]))
    raw=np.load(WORK/'cuts.npz')['profiles']
    widths=raw[:,:,0]
    aspect=(widths-np.roll(widths,-1,axis=1)).ravel()
    e['aspect']=np.clip(aspect[:,None]/19,-1,1)
    return e

def objective(e,params):
    ncc,detail,layout,continuity,prior,variant=params
    sim=e['sim']+.14*variant*(e['a']-e['b'])
    certainty=np.minimum(e['coverage']*1.3,1.)
    chroma=1.65*(e['fine']-.185)+2.95*(e['soft']-.135)+2.75*(e['ink']-.103)
    color=(.72+.28*certainty)*layout*chroma
    contrast=.68-sim+.18*abs(e['a']-e['b'])-.27*np.maximum(sim-e['threshold'],0)
    value=ncc*contrast*(.32+.68*certainty)+color
    value+=detail*certainty*(e['fineShift']-.14)
    value+=.048*e['aspect']-.26*e['sift']
    value[INITIAL,CELL]-=prior*(.031+.094*GRADE+.038*OLD['agreement']+.051*BAND)
    return np.where(e['eligible'],value,100).astype('f')

def assign(b,cells,cost,dist,factor,rng,noise=0):
    base=4*(b[cells]//4)[:,None]+INITIAL[cells]%2
    best=np.full(base.shape,1e3,'f')
    take=base.copy()
    for turn in [0,2]:
        tokens=base+turn
        m=cost[tokens,cells]
        if factor:
            for k,(dy,dx) in enumerate(DIRECTIONS):
                adjacent=b[cells+dx+dy*X]
                u=4*(tokens//4)+(tokens+k)%4
                v=4*(adjacent//4)+(adjacent+k+2)%4
                m+=factor*dist[u,v]
        if noise:m+=rng.normal(0,noise,m.shape)
        hit=m<best
        best[hit]=m[hit]
        take[hit]=tokens[hit]
    i,j=linear_sum_assignment(best)
    b[cells[j]]=take[i,j]

def energy(t,cost,d,w):
    return cost[t[LOC],LOC].sum()+w*np.nansum(scores(t.reshape(Y,X),d))*.5

def optimize(cost,d,w,j):
    rng=np.random.default_rng(j+328)
    def energy_at(b):return energy(b,cost,d,w)
    b=INITIAL.copy()
    best=b.copy()
    assign(b,LOC,cost,d,w*(j%3)*.30,rng)
    for it in range(6):
        for k in [(j+it)%2,1-(j+it)%2]:
            loc=LOC[(COL[LOC]+ROW[LOC])%2==k]
            assign(b,loc,cost,d,w*min(1.,.72+.15*it),rng,.021*max(0,1-it/3))
        if it in [1,4]:
            other=b.copy()
            assign(other,LOC,cost,d,.69*w,rng)
            if energy_at(other)<energy_at(b):b=other
        if energy_at(b)<energy_at(best):best=b.copy()
    assert np.array_equal(np.sort(best//4),CELL)
    assert (best[~MOBILE]==INITIAL[~MOBILE]).all() and (best%2==INITIAL%2).all()
    return best

WEIGHTS=[(1.03,3.15,1.,.16,.85,0),(.90,4.,1.16,.14,.72,1),(1.16,2.55,.85,.20,1.,-1),
         (1.22,3.75,.65,.18,.79,1),(.81,3.4,1.29,.19,.89,-1),(.82,2.9,1.23,.125,1.2,0),
         (1.11,2.6,.96,.24,.63,1),(1.,3.,1.,.17,.46,-1)]

def run():
    e=measures()
    d=joint_distance()
    default=objective(e,WEIGHTS[0])
    np.save(OUT/'objective.npy',default)
    def report(n,b):
        edge=np.nanmean(scores(b.reshape(Y,X),d).reshape(N,4)[MOBILE])
        quality=np.round([e[k][b[LOC],LOC].mean() for k in ('sim','fineShift','soft')],4)
        moved=np.bincount(GRADE[b!=INITIAL],minlength=3)
        print(n,round(float(energy(b,default,d,WEIGHTS[0][3])),3),'moves',moved,'core, color, lowpass',quality,'edges',round(edge,4),flush=True)
    report('start',INITIAL)
    trials=[]
    for k,p in enumerate(WEIGHTS):
        b=optimize(objective(e,p),d,p[3],k)
        trials.append(b)
        report(k,b)
    best=min(trials,key=lambda b:energy(b,default,d,WEIGHTS[0][3]))
    np.savez(OUT/'positions.npz',board=best,trials=trials)
if __name__=='__main__':run()
