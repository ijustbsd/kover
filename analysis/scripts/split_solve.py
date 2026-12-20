"""Conserve the 500 placements at left, optimise the other 500 as a unique assignment."""
from print_fit import *
from rim import rank
from scipy.optimize import linear_sum_assignment
from solve import boundary, scores, DIRECTIONS

def evidence(adjust=False):
    old=np.load(BASE/'final.npz')
    a,photos,turns=samples(adjust)
    opp=np.load(RUN/'opposite.npy')
    raw=np.load(RUN/('adjusted_print.npz' if adjust else 'print.npz'))
    prefix='adjusted_' if adjust else 'refit_'
    d=np.load(RUN/(prefix+'direct.npz'))['score']
    m=np.load(RUN/(prefix+'mirror.npz'))['score']
    photo,coarse,sift,vis=[raw[k] for k in ('photo','coarse','sift','visible')]
    sim=.54*d+.46*m
    # Discount the difference between camera views, especially where the print
    # on the reference is reconstructed from the other half of the medallion.
    valid=np.isin(np.arange(N),POOL).repeat(4)[:,None]&(np.arange(4*N)[:,None]%2==PARITY)
    cutoff=np.partition(np.where(valid,sim,-1.),-3,axis=0)[-3]
    colour=.75*np.minimum(photo,coarse+.26)+.25*coarse
    pattern=colour-.31
    texture=.68-sim-.3*np.maximum(sim-cutoff,0)+.19*abs(d-m)
    pattern[:,RIM]=0
    texture[:,RIM]=0
    # Score exterior edges and keep the original boundary classification as
    # a soft prior. Corners stay corners. Their rotation determines the corner.
    rank1=rank(a,np.load(I/'rim_features.npy'))
    for i in turns:rank1[i]=-1.45
    fact=.48*a[:,:,16]+.17*np.clip(rank1+1.45,-1.1,1.1)
    def rotated(arr):
        return np.stack([np.roll(arr,-k,axis=1) for k in range(4)],axis=1).reshape(-1,4)
    flags=rotated(old['flags'])
    rim=rotated(fact)
    outer=SIDES.T.astype('f')
    border=.36*outer.sum(0)-.88*rim@outer+.55*np.maximum(rim-.12,0)@(1-outer)
    border+=.22*(flags.sum(1)[:,None]+outer.sum(0)-2*flags@outer)
    corner=(flags.sum(1)==2)[:,None]
    valid&=corner==(outer.sum(0)==2)
    valid&=~corner|((flags@outer)==2)
    # Prefer a measurable socket opposite a tab at the split and vice versa.
    loss=(opp[:,:,7]-a[:,:,14]).ravel()
    for i in turns:loss[4*i:4*i+4]=0.
    token=np.arange(4*N)
    across=4*(token//4)+(token+3)%4
    border[:,COL==SIDE]+=.177*np.clip(loss[across,None],-.50,.52)
    # Observed width and height differ on this die. Keep that information
    # independent of the expected orientation of each cell.
    aspect=(a[:,:,0]-np.roll(a[:,:,0],1,axis=1)).ravel()
    border+=np.clip(aspect[:,None]/20,-1,1)*.041
    base=border-.24*sift
    base[~valid]=100.
    return dict(base=base,texture=texture,pattern=pattern,sim=sim,direct=d,second=m,
                colour=colour,sift=sift,cutoff=cutoff,visible=vis)

def edge_cost(adjust=False):
    dist=np.load(I/'distances.npy')
    dist[dist>10]=1.70
    if adjust:
        data=np.load(RUN/'realigned.npz')
        for i,v in zip(data['ids'],data['transform']):
            if abs(v[2])>.10 or np.linalg.norm(v[:2])>12:
                dist[4*i:4*i+4,:]=dist[:,4*i:4*i+4]=1.58
    return dist.clip(.53,2.30)

def assign(cost,b,cells,dist=None,weight=0,noise=0,rng=None):
    # Only the current pieces of these cells may move. All four turns have
    # been measured. The inferred tab direction leaves two per cell.
    ids=b[cells]//4
    choices=4*ids[:,None,None]+PARITY[cells]+np.array([0,2])[None,:,None]
    value=cost[choices,cells]
    if weight:
        positions=np.arange(N).reshape(Y,X)
        for k,(dy,dx) in enumerate(DIRECTIONS):
            adj=np.roll(positions,(-dy,-dx),axis=(0,1)).ravel()[cells]
            u=4*(choices//4)+(choices+k)%4
            v=4*(b[adj]//4)+(b[adj]+k+2)%4
            value+=weight*dist[u,v]*(~SIDES[cells,k])
    if noise:value+=rng.normal(0,noise,value.shape)
    ii,jj=linear_sum_assignment(value.min(1))
    rot=value[ii,:,jj].argmin(1)
    b[cells[jj]]=choices[ii,rot,jj]
    assert cost[b[cells],cells].max()<50

def energy(b,cost,dist,weight):
    edges=scores(b.reshape(Y,X),dist)
    return float(cost[b[RIGHT],CELL[RIGHT]].sum()+weight*np.nansum(edges[:,SIDE:])/2)

def solve(cost,dist,weight,seed):
    rng=np.random.default_rng(184+seed)
    b=PRE.copy()
    assign(cost,b,CELL[RIGHT])
    best=b.copy()
    def value(t):return energy(t,cost,dist,weight)
    for n in range(8):
        if n in [1,3,5]:
            other=b.copy()
            assign(cost,other,CELL[RIGHT],dist,.67*weight)
            if value(other)<value(b):b=other
        for p in [seed%2,1-seed%2]:
            ix=CELL[RIGHT&(PARITY==p)]
            assign(cost,b,ix,dist,weight*min(1,(n+2)/4),.024*max(0,1-n/5),rng)
        if value(b)<value(best):best=b.copy()
    assert len(set(best//4))==N and np.array_equal(best[~RIGHT],PRE[~RIGHT])
    assert np.all(best%2==PARITY)
    return best

def run(paired=False,adjust=False,render=False):
    e=evidence(adjust)
    dist=edge_cost(adjust)
    if paired:
        pair=np.load(RUN/('adjusted_pairs.npz' if adjust else 'pairs.npz'))
        target,peer,shape=[pair[k].astype('f') for k in ('colour','pair','shape')]
        aux=2.6*target+1.38*peer+.068*shape
        e['base']+=aux
    if render:
        cut=np.load(RUN/'render_cost.npy')
        e['base']+=2.2*cut
    cost=(e['base']+1.06*e['texture']+.92*e['pattern']).astype('f')
    trials=[]
    for i,(t,p,w) in enumerate([(1.06,.92,.102),(.92,1.25,.077),(1.30,.58,.071),
                          (.91,.86,.145),(1.16,1.18,.115),(.71,1.45,.099),(1.28,.77,.152),(1.12,1.03,.09)]):
        variant=e['base']+t*e['texture']+p*e['pattern']
        if i:
            delta=e['direct']-e['second']
            variant+=.25*((i%3)-1)*delta*INNER
            variant+=.08*((i%4)-1.5)*e['sift']
        if paired and i:
            variant+=((i%4)-1.5)*.85*target+((i%3)-1)*.6*peer+(-1)**i*.032*shape
        if render and i:variant+=(i-4)*.52*cut
        b=solve(variant.astype('f'),dist,w,i)
        v=energy(b,cost,dist,.102)
        print('trial',i,round(v,3),'centre',round(e['sim'][b,CELL][CENTRE].mean(),3),
              'colour',round(e['colour'][b,CELL][CENTRE].mean(),3),flush=True)
        trials.append(b)
    b=min(trials,key=lambda a:energy(a,cost,dist,.102))
    for prefix in ('','render_' if render else 'adjusted_' if adjust else 'paired_' if paired else 'split_'):
        np.save(RUN/(prefix+'objective.npy'),cost)
        np.savez(RUN/(prefix+'candidate.npz'),board=b.reshape(Y,X),trials=np.array(trials).reshape(-1,Y,X),adjust=adjust)
    print('stable centre',sum((np.mean(np.array(trials)==b,axis=0)>=.75)&CENTRE))
    print('changing rim',sum(~np.isin(b[RIM&RIGHT]//4,PRE[RIM&RIGHT]//4)))
if __name__=='__main__':run('paired' in sys.argv,'adjust' in sys.argv,'render' in sys.argv)
