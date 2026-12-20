"""One-to-one placement on the rim, with explicit inward and lateral neighbours."""
from corner_match import *
from corner_motifs import marked
from scipy.optimize import linear_sum_assignment

D=np.array([-X,1,X,-1])
IN=RUNS+D[(DIR+2)%4]
ACROSS=np.array([[1,1,-1,-1,1,-1,-1]],'f')
def distances():
    p,_=sources()
    tr=np.load(HERE/'traces.npy')
    t=np.arange(4*N)
    # Compare shoulders and tab separately to avoid rewarding mismatched types.
    cost=np.zeros((4*N,4*N),'f')
    for use,scale in [(np.r_[3:15:2,38:50:2],.54),(np.r_[16:37:3],.46)]:
        def norm(x):return x.reshape(len(tr),-1)
        a=norm(tr[:,use])
        b=norm(tr[:,::-1][:,use])
        sq=(a*a).sum(1)
        term=sq[:,None]+sq-2*a@b.T
        cost+=scale*np.sqrt(np.maximum(0,term)/len(use))
    pp=p.reshape(-1,7)
    sign=(pp[:,5]>0)
    side=(np.roll(p[:,:,1],1,1)+np.roll(p[:,:,1],-1,1)).ravel()
    for v,k,g in [(side,1,.0009),(pp[:,3],-1,.0014),(pp[:,5],-1,.0013)]:
        cost+=g*np.minimum(abs(v[:,None]-k*v),24)
    return cost,sign,side

def inner_cost(weight):
    cost=np.load(HERE/'coarse.npy')+weight*np.load(HERE/'fine.npy')
    ids=np.isin(CELL,IDS).repeat(4)
    valid=(np.arange(4*N)[:,None]%2==B0%2)&ids[:,None]&RANGE[None,:]
    cost[~valid]=50
    # The cropped rim of the lid cannot explain a black flower placed
    # across the gold wave. Give extra weight to the visible run of gold.
    target=cost[B0,CELL]
    cost-=np.minimum(1.,target)
    pref=np.choose(Q0,[.060,.126,.205])
    pref*=np.where(TR,.35,1.)
    pref[TR&EDGE]=.004
    pref[~TR]+=.082
    pref[TR&(ROW>=4)&~EDGE]+=.23
    pref[TR&~EDGE]+=.038
    cost[B0,CELL]-=pref
    # Red-to-gold transition transcribed from the source sheet. Only reward
    # the correct direction of a stripe. It cannot be used crosswise.
    ids,rot=marked()
    turns=dict(zip(ids,rot))
    for i in [355,618,641,92,146,53,623,516,578,907,32]:turns.pop(i,None)
    turns.update({8:2,30:2,627:0,123:3,49:3,85:1,523:2,952:0,569:0,67:1,32:2})
    top=CELL[(ROW==1)&(COL>=22)&(COL<=37)]
    right=CELL[(COL==38)&(ROW>=2)&(ROW<=6)]
    for direction,region in enumerate((top,right)):
        z=4*np.array(list(turns))+(np.array(list(turns.values()))-direction)%4
        cost[np.ix_(z,region)]-=.32
        debt=~np.isin(np.arange(N*4),z)
        cost[np.ix_(debt,region)]+=.26
        bad=[123,49,980,569,67,46,206,56,169,109,376,545,494,250,179,220,260,85,523,952,627,642,968,710,315,519,83]
        for i in bad:
            if i in turns:cost[4*i+(turns[i]-direction)%4,region]+=.39
        cost[:,region]*=1.58
    # Measure an intact row of repeated motifs across the seams.
    zone=TR&~EDGE&(ROW>=2)&(ROW<=4)
    cost[:,zone]*=1.64
    cost[:,78]=50
    cost[4*93+1,78]=-.9
    cost[:,116]*=2.4
    cost[:,105]*=1.75
    cost[:,150]*=2.25
    # The rosette and its dark surround cannot contain a zigzag piece.
    for i in turns:
        cost[4*i:4*i+4,(ROW>=2)&(ROW<4)&(COL>=23)&(COL<=37)]+=1.25
    # Keep unaffected places when a photo matches well.
    adjust=np.load(HERE/'residual.npy')
    cost+=adjust
    # Features immediately under the upper rosettes and the second braid.
    for c,i,k in [(105,879,1),(116,355,0),(108,474,2),(148,38,3)]:
        cost[4*i+k,c]-=1.0
    cost[:,TR&~EDGE&(ROW>=2)&(ROW<=3)]*=1.12
    # Avoid sacrificing a clear neighbouring stripe to improve an ambiguous one.
    cost[B0[EDGE&~TR],CELL[EDGE&~TR]]-=.114
    for i in [479,229,30,50,44]:
        cost[4*i:4*i+4,TR&EDGE]+=.07
    cost[4*355,116]=-4.
    cost[4*644,916]=-3.
    # The previous straight run in the upper left must remain intact.
    for c in range(41,52):
        cost[B0[c],c]=-8.
    cost[4*64,73]=-.91
    cost[4*171+2,75]=-.86
    for c,i,k in [(71,50,2),(76,28,1),(113,25,1),(112,604,0),(151,436,2),(72,366,1)]:
        cost[i*4+k,c]=-4.
    cost[4*38+3,148]=-1.55
    cost[4*879+1,105]=-1.65
    cost[4*646:4*646+4,151]=20.
    # Preserve the previous right-centre work away from the two runs.
    keep=TR&~EDGE&(ROW>=4)&~RIM&~np.isin(B0//4,ADD)
    cost[B0[keep],CELL[keep]]-=1.8
    cost[4*964+2,110]=-2.
    cost[4*391+1,150]=-3.
    cost[4*234:4*234+4,111]=20.
    cost[B0[TR&(ROW>=5)&~EDGE],CELL[TR&(ROW>=5)&~EDGE]]-=.32
    # Restore well-matched pairs that do not participate in the corner.
    for c in CELL[(~TR)&(~EDGE)&RANGE&~np.isin(B0//4,ADD)]:
        cost[B0[c],c]-=.06
    cost[(cost>19)]=50
    return cost

def neighbors(c,t,b,dist,sides=None):
    v=0
    for k in range(4) if sides is None else sides:
        other=ortho(b[c+D[k]],k+2)
        v=v+dist[ortho(t,k),other]
    return v

def interior(base,dist,w,rng,init):
    t=4*IDS[:,None]+B0[SLOTS]%2
    b=init.copy()
    def solve(use,alpha,noise):
        loc=SLOTS[use]
        pool=np.arange(len(IDS)) if not alpha else np.searchsorted(order,b[loc]//4)
        old=IDS if not alpha else order[pool]
        cand=4*old[:,None]+B0[loc]%2
        val=[]
        for turn in (0,2):
            t=cand+turn
            sc=base[t,loc]
            if alpha:
                sc+=alpha*neighbors(loc,t,b,dist)
            if noise:sc+=rng.normal(0,noise,sc.shape)
            val.append(sc)
        i,j=linear_sum_assignment(np.minimum(*val))
        b[loc[j]]=cand[i,j]+2*(val[1][i,j]<val[0][i,j])
    order=np.sort(IDS)
    solve(np.ones(len(SLOTS),bool),0,0)
    for i in range(4):
        for k in (0,1):solve((ROW[SLOTS]+COL[SLOTS])%2==k,w,max(0,2-i)*.005)
    return b

def lines():
    # Estimate the braid from peaks of pale yarn between two bands of red.
    # Some pictures have a secondary peak in the black/gold triangles.
    p,ims=sources()
    vals={}
    for i in EDGES:
        k=FLAT[i]
        img=np.rot90(ims[i] if i in ims else read(i),k)
        b,g,r=cv.split(img.astype('f'))
        lum=np.clip((g-57)/116,0,1)
        yellow=np.clip((g-b-10)/19,0,1)
        red=np.clip((r-g-36)/60,0,1)
        gold=gaussian_filter1d((lum*yellow)[:,76:180].mean(1),2)
        flank=gaussian_filter1d(red[:,76:180].mean(1),2)
        y0=128-p[i,k,1]
        y=np.arange(68,142)
        rate=gold[y]+.38*(flank[y+11]+flank[y-10])-.52*(gold[y+12]+gold[y-11])
        rate-=.28*((y-109)/36)**2
        vals[i]=(y[np.argmax(rate)]-y0)/(p[i,k,1]+p[i,(k+2)%4,1])
    return np.array([vals.get(i,0.) for i in CELL])

def rim_cost(dist,sign,length,b):
    loc=RUNS
    # Compare positions of repeated black diamonds and cream rosettes along the red field.
    ys,xs=np.mgrid[-Z:Z,-Z:Z]/Z+.5+.5/Z
    t=4*EDGES+FLAT[EDGES]
    tiles=np.load(HERE/'photographs.npy')
    v=np.stack([np.rot90(tiles[i],FLAT[i]) for i in EDGES])
    x=np.where(DIR==0,COL[loc],np.where(DIR==1,ROW[loc],np.where(DIR==2,X-1-COL[loc],Y-1-ROW[loc])))
    height=length[ortho(t,1)]
    span=length[t]
    broad=lines()
    delta=(span-height)[:,None]-np.where(DIR%2,14,-17)
    pos=np.choose(DIR,[.395,.225,.388,.455])
    cost=np.minimum((delta/21)**2,3)*.123
    cost+=np.minimum(abs(broad[EDGES,None]-pos),.25)*2.5
    samplex=(xs>.015)&(xs<.985)
    for k in range(4):
        ix=DIR==k
        # Black and white motifs alternate. This template only selects pieces.
        # All rendered pixels come from the table.
        dx=xs[None]+x[ix,None,None]
        wave=2*np.pi*(dx-1.035)/[2.17,1.96,2.16,1.96][k]
        y0=[.91,.75,.91,.91][k]
        amp=np.exp(-((ys-y0)/.28)**2)
        white=np.clip((np.cos(wave)-.32)*2,0,1)*amp
        black=np.clip((-np.cos(wave)-.42)*2,0,1)*amp
        lum=.25+.51*white-.18*black
        chrom=.365-.34*(white+black)
        mask=samplex&(ys>y0-.31)&(ys<y0+.24)
        pat=np.stack([lum,chrom],axis=3)[:,mask]
        data=v[:,mask]
        a=data[:,:,:2]
        m=data[:,:,3]
        err=m@(pat**2).sum(2).T-2*a.reshape(len(v),-1)@pat.reshape(len(pat),-1).T
        err+=(a*a/np.maximum(m[:,:,None],.01)).sum((1,2))[:,None]
        cost[:,ix]+=1.17*np.sqrt(np.maximum(.0001,err/m.sum(1)[:,None]))
    tip=ortho(t,2)
    inner=ortho(b[IN],DIR)
    cost+=dist[tip[:,None],inner]*.78
    conflict=sign[tip,None]==sign[inner]
    cost+=conflict*.91
    cost+=.045*(t[:,None]%2!=(B0[RUNS]+DIR)%2)
    # Prefer the strongest registrations on the run visible in the crop.
    cost*=np.where(TR[loc],1.58,1.)
    cost[EDGES==996,:]+=TR[loc]*2.
    cost[EDGES==874,loc==38]+=2.
    cost[EDGES==794,loc==79]-=.75
    cost[EDGES==686,loc==119]+=2.
    cost[EDGES==672,loc==119]-=.95
    cost[EDGES==547,:]+=TR[loc]*1.5
    cost[np.isin(EDGES,[659,966,726,471,750,811,867,897,820,996,399,799,583]),:]+=TR[loc]*.64
    cost[:,loc==ANCHOR]=100
    cost[EDGES==798,:]=100
    cost[EDGES==798,loc==ANCHOR]=0
    return cost,t

def rim_solve(b,base,t,dist,sign,rng,w):
    a=ortho(t,1)
    d=ortho(t,3)
    pair=dist[a[:,None],d]*w+(sign[a,None]==sign[d])*1.05
    # The outer 122 non-corner cells form four paths with known endpoints.
    where=np.full(N,-1)
    where[RUNS]=np.arange(len(t))
    one=base.copy()
    links=[]
    for k,v in enumerate(SIDELIST):
        ix=where[v[0,1:-1]]
        links.extend(zip(ix[:-1],ix[1:]))
        for slot,end,u,side in [(ix[0],v[0,0],d,1),(ix[-1],v[0,-1],a,3)]:
            adj=ortho(b[end],k+side)
            one[:,slot]+=dist[u,adj]*w+2.9*(sign[u]==sign[adj])
    left,right=np.array(links).T
    def energy(p):
        return one[p,np.arange(len(p))].sum()+pair[p[left],p[right]].sum()
    def unary(p):
        current=one.copy()
        current[:,left]+=pair[:,p[right]]
        current[:,right]+=pair[p[left]].T
        return current
    best=np.argsort(linear_sum_assignment(one)[1])
    value=energy(best)
    for trial in range(10):
        p=np.argsort(linear_sum_assignment(one+rng.normal(0,.065,one.shape))[1])
        for step in range(22):
            parity=step%2
            ix=np.flatnonzero((ROW[RUNS]+COL[RUNS])%2==parity)
            val=unary(p)[np.ix_(p[ix],ix)]
            i,j=linear_sum_assignment(val+rng.normal(0,max(0,13-step)*.008,val.shape))
            p[ix[j]]=p[ix[i]]
        # Joint swaps can change the polarity of two adjacent pieces.
        for _ in range(150):
            cost=unary(p)[p]
            delta=cost+cost.T-cost.diagonal()[:,None]-cost.diagonal()
            a,d=p[left],p[right]
            correction=pair[d,a]+pair[a,d]-pair[a,a]-pair[d,d]
            delta[left,right]+=correction;delta[right,left]+=correction
            i,j=np.unravel_index(delta.argmin(),delta.shape)
            if delta[i,j]>-1e-6:break
            p[[i,j]]=p[[j,i]]
        if energy(p)<value:best=p.copy();value=energy(p)
    b[RUNS]=ortho(t[best],-DIR)
    return b

def run():
    dist,sign,length=distances()
    trials=[]
    for j,(weight,w,lam) in enumerate([(1.58,.193,.92),(1.05,.135,1.08),(2.5,.25,.91),(1.8,.30,1.13)]):
        rng=np.random.default_rng(j+823)
        cost=inner_cost(weight)
        b=B0.copy()
        for c,(i,k) in END.items():b[c]=4*i+k
        b=interior(cost,dist,w,rng,b)
        assert b[78]//4==93
        b[78]=4*93+2
        cost[b[78],78]=-.9
        rim,t=rim_cost(dist,sign,length,b)
        b=rim_solve(b,rim,t,dist,sign,rng,lam)
        assert np.array_equal(np.sort(b//4),CELL)
        assert np.array_equal(boundary(b.reshape(Y,X),SIDES),FL)
        trials.append(b)
        print('trial',j,'changed',np.sum(b!=B0),'in corner',np.sum((b!=B0)&TR),'outer',np.sum(b[RIM]!=B0[RIM]),flush=True)
        cost[:,RUNS]=100
        cost[ortho(t[:,None],-DIR),RUNS]=rim
        np.save(HERE/f'cost{j}.npy',cost)
    np.save(HERE/'boards.npy',np.stack(trials))
if __name__=='__main__':run()
