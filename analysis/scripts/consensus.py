"""Combine feature votes, local colour/geometry scores and full-image correlation."""
from refine import *
def main(verify=False):
    e=dict(np.load(I/'evidence.npz'))
    e['coarse']=np.load(I/'box_coarse.npz')['cost']
    detail=np.load(I/'detail_cost.npz')['detail']
    e['cost']=.32*e['cost']+.68*detail
    base,sides=generate(e)
    cells=np.arange(N)
    ncc=np.load(I/'ncc.npz')['ncc']
    alt=np.load(I/'ncc_alt.npz')['ncc'] if verify else ncc
    first=ncc.copy()
    ncc=.53*first+.47*alt
    rim=sides.any(1)
    sim=ncc.copy()
    sim[:,rim]=0
    # Scale the value of correlation by how distinctive it is in each direction.
    # The gap to the second-best alternative is useful only for non-plain patches.
    cutoff=np.partition(sim,-3,axis=0)[-3]
    boost=np.maximum(sim-cutoff,0)
    cost=base.copy()
    cost[:,~rim]*=.67
    cost-=(1.20 if verify else .99)*sim+.40*boost
    if verify:
        # A feature visible from more than one camera angle is less likely to be a reflection.
        cost[:,~rim]+=.18*np.abs(first[:,~rim]-alt[:,~rim])
    a=np.load(I/'profiles.npy')
    spans=a[:,:,0]
    aspect=(spans-np.roll(spans,1,axis=1)).ravel()
    cost+=np.clip(aspect[:,None]/22,-1,1)*.029
    dist=np.load(I/'distances.npy')
    dist[dist>10]=1.70
    dist=np.clip(dist,.53,2.3)
    trials=[]
    for seed in range(8 if verify else 6):
        # Vary the contributions as well as the initialization to expose ambiguities.
        random=np.random.default_rng(146+seed)
        change=(.12*sim-.15*e['bonus'])*(seed-2.5)/2.5
        f=(cost+change+random.normal(0,.008,cost.shape)).astype('f')
        if verify:
            f+=.14*((seed%3)-1)*(first-alt)
        b=optimise(f,dist,assign(f),seed+58,loops=10)
        print(seed,'NCC',round(sim[b.ravel(),cells][~rim].mean(),3),'energy',energy(b,cost,dist),flush=True)
        trials.append(b)
    board=min(trials,key=lambda b:energy(b,cost,dist))
    ix=board.ravel()
    flat=boundary(board,sides)
    confidence(board,cost,dist,e,trials)
    checks=dict(np.load(R/'checks.npz'))
    corr=sim[ix,cells]
    checks['correlation']=corr
    checks['advantage']=corr-cutoff
    # A high label requires multiple stable trials and independent photographic
    # evidence. Assignments in the occluded and missing strips stay provisional.
    geom=checks['meanSeam']<1.72
    vote=checks['sift']>.51
    visible=checks['visible']>.76
    stable=checks['agreement']>=.8
    margin=checks['gap']>.025
    good=visible&geom&stable&margin&((vote&(corr>.49))|((corr>.70)&(corr>cutoff+.02)))
    fair=~rim&geom&(checks['agreement']>=.6)&(corr>.54)&(checks['gap']>-.07)
    quality=np.where(good,2,fair.astype(int)).reshape(Y,X)
    old=np.load(R/'refined.npz')['board'].ravel()
    for label,b in [('previous',old),('consensus',ix)]:
        print(label,'mean ncc',np.round(sim[b,cells][~rim].mean(),3),'colour error',np.round(e['coarse'][b,cells][~rim].mean(),3),'cost',energy(b.reshape(Y,X),cost,dist))
    print('cells',np.bincount(quality.ravel(),minlength=3))
    if verify:
        dual=(first[ix,cells]>.64)&(alt[ix,cells]>.62)
        quality[(good&(~vote)&(~dual)).reshape(Y,X)]=1
        checks['secondMatch']=alt[ix,cells]
        np.save(I/'combined_cost.npy',cost+.09*neighbors(board,dist))
    name='final' if verify else 'consensus'
    np.savez(R/(name+'.npz'),board=board,flags=flat,quality=quality,trials=trials,**checks)
    overview(board,name+'.jpg')
    export(board,flat,quality,'guided')
if __name__=='__main__':main('verify' in sys.argv)
