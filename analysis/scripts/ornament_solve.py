"""One-to-one search on the two medallion ends and the four inner border rows."""
from ornament_score import *
from scipy.optimize import linear_sum_assignment
from solve import scores,neighbors,DIRECTIONS

def ingredients():
    d=np.load(WORK/'direct.npz')
    m=np.load(WORK/'mirror.npz')
    a,b=d['score'],m['score']
    sim=.55*a+.45*b
    data=dict(np.load(WORK/'colour.npz'))
    p,imgs=cuts()
    raw=p['profiles']
    s=np.load(WORK/'sift.npy')
    # Local evidence is comparable on both halves; no half determines the
    # candidate pool. A well-supported incumbent receives a small tie break.
    ids=np.isin(CELL,IDS)
    free=ids.repeat(4)[:,None]&VISIT
    normal=np.arange(4*N)[:,None]%2==PARITY
    # At a change of die direction the split can fall on either side of
    # a piece. Accept another turn only with support from both photographs.
    flexible=(abs(COL-19.5)<2)&(np.minimum(a,b)>.53)&(sim>.615)
    free&=normal|flexible
    # A replacement just outside the main masks must improve that position.
    for c in CELL[SUPPORT]:
        allowed=((sim[:,c]>=sim[START[c],c]+.012)&(data['soft'][:,c]<=data['soft'][START[c],c]))|(
                 (sim[:,c]>=.42)&(data['soft'][:,c]<data['soft'][START[c],c]-.019)&
                 (data['ink'][:,c]<data['ink'][START[c],c]-.02)&(data['fine'][:,c]<data['fine'][START[c],c]))
        allowed[START[c]]=True
        free[:,c]&=allowed
    peak=np.partition(np.where(free,sim,-1.),-3,axis=0)[-3]
    weight=np.minimum(data['coverage']*1.15,1.)
    fine=data['fine'];soft=data['soft'];ink=data['ink']
    texture=(.68-sim-.27*np.maximum(sim-peak,0)+.19*abs(a-b))*(.25+.75*weight)
    offset=np.linalg.norm(d['delta'].astype('f'),axis=2)
    detail=weight*(fine-.18)+.00045*np.square(np.minimum(offset,8))
    layout=(soft-.13)*(.55+.45*weight)
    colour=(ink-.10)*(.55+.45*weight)
    t=np.arange(4*N)
    width=raw[:,:,0]
    aspect=(width-np.roll(width,-1,axis=1)).ravel()
    fixed=.041*np.clip(aspect[:,None]/19,-1,1)-.23*s
    prior=np.zeros_like(sim)
    prior[START,CELL]=-(.012+.035*OLDQ+.025*(LAST['agreement']>.79))
    # Pairing priors become relevant for the two columns sharing a die joint.
    flipped=raw[:,:,14]-p['opp'][:,:,7]
    local=flipped.reshape(-1)
    for x,k in [(19,1),(20,3)]:
        gain=local[4*(t//4)+(t+k)%4]
        fixed[:,COL==x]-=.065*np.clip(gain[:,None],-.44,.44)
    fixed+=.096*(~normal)
    prior[START[SUPPORT],CELL[SUPPORT]]=-.04
    # More weight on the central flowers and the thin line above and below.
    texture*=1.+.53*(CAP&(abs(COL-19.5)<2))
    return dict(sim=sim,a=a,b=b,sift=s,visible=data['visible'],peak=peak,free=free,
                fixed=fixed,prior=prior,detail=detail,layout=layout,texture=texture,colour=colour,
                photo=.48*fine+.32*soft+.20*ink)

def objective(e,params):
    core,fine,soft,colour,prior,_=params
    value=e['fixed']+prior*e['prior']+fine*e['detail']+soft*e['layout']+colour*e['colour']+core*e['texture']
    return np.where(e['free'],value,100).astype('f')

def assign(b,loc,cost,dist,weight,rng,temperature=0):
    pool=b[loc]//4
    choices=4*pool[:,None,None]+np.arange(4)[None,:,None]+np.zeros(len(loc),dtype='i')
    v=cost[choices,loc]
    if weight:
        for k,(dy,dx) in enumerate(DIRECTIONS):
            adjacent=b[loc+dx+X*dy]
            u=4*(choices//4)+(choices+k)%4
            other=4*(adjacent//4)+(adjacent+k+2)%4
            v+=weight*dist[u,other]
    if temperature:v+=rng.normal(0,temperature,v.shape)
    i,j=linear_sum_assignment(v.min(1))
    b[loc[j]]=choices[i,v[i,:,j].argmin(1),j]
    assert cost[b[loc],loc].max()<50

def energy(b,cost,dist,w):
    return float(cost[b[SLOTS],SLOTS].sum()+w*np.nansum(scores(b.reshape(Y,X),dist))/2)

def trial(cost,dist,w,seed):
    rng=np.random.default_rng(461+seed)
    def value(t):return energy(t,cost,dist,w)
    b=START.copy()
    best=b.copy()
    if seed%3!=2:assign(b,SLOTS,cost,dist,(seed%3)*w*.6,rng)
    for step in range(8):
        if step in [1,3,5]:
            other=b.copy()
            assign(other,SLOTS,cost,dist,.6*w,rng)
            if value(other)<value(b):b=other
        # Use position parity, not cut orientation. Across the join the latter
        # agrees but the former must differ for a simultaneous update.
        for k in [seed%2,1-seed%2]:
            loc=CELL[VISIT&(PHASE==k)]
            assign(b,loc,cost,dist,w*min(1,(step+2)/4),rng,.025*max(0,1-step/4))
        if value(b)<value(best):best=b.copy()
    assert np.array_equal(best[LOCK],START[LOCK])
    assert np.array_equal(np.sort(best//4),CELL)
    assert np.all((best%2==PARITY)|(VISIT&(abs(COL-19.5)<2)))
    return best

WEIGHTS=[(.93,2.55,4.2,3.4,.75,.141),(1.14,3.1,3.5,2.1,1.3,.125),
         (.73,2.8,5.5,4.8,.6,.145),(.81,2.3,3.7,3.1,.7,.204),
         (1.27,1.9,4.6,3.2,.9,.165),(.57,3.6,5.9,3.2,.55,.109),
         (.86,2.4,3.9,5.1,.5,.167),(1.03,3.1,4.1,3.7,1.1,.131)]

def joint_distance():
    dist=np.load(WORK/'edges.npy')
    f,_=cuts()
    gain=(f['profiles'][:,:,14]-f['opp'][:,:,7]).ravel()
    # Two nominal tabs or two nominal sockets can only fit if at least one
    # independent silhouette measurement supports a reversal.
    for sign in [0,1]:
        sl=slice(sign,None,2)
        best=np.maximum(gain[sl,None],gain[None,sl])
        dist[sl,sl]+=.14+.75*np.clip(.17-best,0,.60)
    return dist

def solve():
    e=ingredients()
    dist=joint_distance()
    cost=objective(e,WEIGHTS[0])
    trials=[]
    def metric(b):
        return energy(b,cost,dist,WEIGHTS[0][-1])
    def report(i,b):
        print(i,round(metric(b),3),'moves',[np.sum(b[z]!=START[z]).item() for z in [TOP,BOTTOM,BAND]],
        'photo',np.round([e['photo'][b,CELL][z].mean() for z in [TOP,BOTTOM,BAND]],4),
        'edges',round(np.nanmean(scores(b.reshape(Y,X),dist).reshape(N,4)[VISIT]),3),flush=True)
    report('base',START)
    for i,weights in enumerate(WEIGHTS):
        b=trial(objective(e,weights),dist,weights[-1],i)
        report(i,b)
        trials.append(b)
    best=min(trials,key=metric)
    print('phase exceptions',CELL[best%2!=PARITY],best[best%2!=PARITY]//4,'support',best[SUPPORT]//4)
    np.save(WORK/'objective.npy',cost)
    np.savez(WORK/'candidate.npz',board=best.reshape(Y,X),trials=np.array(trials).reshape(-1,Y,X))
if __name__=='__main__':solve()
