"""Update the step data, confidence labels, and sprite sheet from the split solution."""
from split_solve import *
from solve import neighbors
from publish import export, shared
from arrange import overview

def profiles_for_joint(t,a,turns):
    old=np.load(BASE/'final.npz')
    flags=old['flags']
    p=np.where(flags[:,:,None],a[:,:,7:14],a[:,:,:7])
    seam=shared(p,flags,old['board'])[2][:,SIDE-1,1]
    # The scan assumed two opposing tabs on every piece. Only switch the
    # measured outline when the refit actually follows the photograph better.
    opp=np.load(RUN/'opposite.npy')
    right=t[COL==SIDE]
    i,k=right//4,(right+3)%4
    gain=a[i,k,14]-opp[i,k,7]
    use=(gain>.035)&~np.isin(i,list(turns))
    a[i[use],k[use],:7]=opp[i[use],k[use],:7]
    np.savez(RUN/'joint.npz',gain=gain,refitted=use,locked=seam)
    return a,seam

def registration(turns):
    from table import B
    info=dict(np.load(I/'poses.npz'))
    for i,move in turns.items():
        dx,dy,da=move[:3]
        z=info['poses'][i]
        c,s=np.cos(z[2]),np.sin(z[2])
        z[:2]+=np.array([dx*c-dy*s,dx*s+dy*c])*2/3
        z[2]+=da
        z[3:5]=move[3:5]
        info['ref'][i]=project(z[None,:2]/2,B)[0]
        info['xy'][i]=(info['ref'][i]-[0,870])/[4080,2160]
    np.savez(RUN/'registered.npz',**info)
    return info

def publish():
    result=np.load(RUN/'candidate.npz')
    b,trials=result['board'],result['trials']
    t=b.ravel()
    assert np.array_equal(t[~RIGHT],PRE[~RIGHT])
    assert all(np.array_equal(np.sort(r.ravel()//4),CELL) for r in [b,*trials])
    adjust=bool(result.get('adjust',False))
    e=evidence(adjust)
    cost=np.load(RUN/'objective.npy')
    dist=edge_cost(adjust)
    candidates=cost+.102*neighbors(b,dist)
    new=candidates[t,CELL].copy()
    candidates[t,CELL]=100
    gap=candidates.min(0)-new
    candidates[t,CELL]=new
    candidates[:,~RIGHT]=np.load(BASE/'combined_cost.npy')[:,~RIGHT]
    np.save(I/'combined_cost.npy',candidates)
    checks={k:v.copy() for k,v in np.load(BASE/'final.npz').items() if v.ndim==1}
    sim=e['sim'][t,CELL]
    second=e['second'][t,CELL]
    first=e['direct'][t,CELL]
    same=np.mean(trials.reshape(-1,N)==t,axis=0)
    sift=e['sift'][t,CELL]
    seam=np.nanmean(scores(b,dist),axis=2).ravel()
    advantage=sim-e['cutoff']
    photo=e['colour'][t,CELL]
    for k,v in dict(gap=gap,meanSeam=seam,agreement=same,sift=sift,visible=e['visible'],
                    photo=photo,correlation=sim,advantage=advantage,secondMatch=second).items():
        checks[k][RIGHT]=v[RIGHT]
    support=(e['visible']>.76)&(seam<1.72)&(same>=.8)&(gap>.025)
    corroborated=(sift>.51)&(sim>.49)|(np.minimum(first,second)>.63)&(sim>.70)&(advantage>.02)
    good=INNER&support&corroborated&(COL!=SIDE)&(photo<.38)
    fair=INNER&(seam<1.72)&(same>=.6)&(sim>.54)&(gap>-.07)&(photo<.44)
    q=np.load(BASE/'final.npz')['quality'].ravel()
    q[RIGHT]=np.where(good,2,fair.astype(int))[RIGHT]
    q=q.reshape(Y,X)
    flat=boundary(b,SIDES)
    np.savez(R/'checks.npz',**checks)
    np.savez(R/'final.npz',board=b,flags=flat,quality=q,trials=trials,adjust=adjust,**checks)
    raw,photos,turns=samples(adjust)
    profiles,locked=profiles_for_joint(t,raw,turns)
    info=registration(turns)
    print('centre',np.bincount(q.ravel()[CENTRE]),flush=True)
    export(b,flat,q,'guided',profiles=profiles,locked_seam=locked,photos=photos,registration=info)
    shutil.copyfile(R/'assembly.jpg',R/'final.jpg')
if __name__=='__main__':publish()
