"""Build the refined version, leaving all unaffected placements and table points alone."""
from ornament_solve import *
from publish import export,shared
from solve import boundary

def joint(t,flat,output=WORK):
    f,photos=cuts()
    p=f['profiles']
    old=np.load(HISTORY/'joint.npz')
    seam=old['locked'].copy()
    gains=p[:,:,14]-f['opp'][:,:,7]
    # Keep geometry and printed cut separate at every ambiguous junction.
    # The table outline only changes when the refitted shape improves the
    # measured silhouette. Mark every unresolved junction as provisional.
    display=np.where(flat[:,:,None],p[:,:,7:14],p[:,:,:7])
    disputed=np.zeros(N,bool)
    log=[]
    for c in CELL:
        for s,d in [(1,1),(2,X)]:
            if SIDES[c,s]:continue
            n=c+d
            a,b=t[c],t[n]
            if a%2!=b%2:continue
            i=np.array([a//4,b//4])
            k=np.array([(a+s)%4,(b+s+2)%4])
            if LOCK[c] and LOCK[n]:
                if s==1 and COL[c]==19 and old['refitted'][ROW[c]]:
                    p[i[1],k[1],:7]=f['opp'][i[1],k[1],:7]
                continue
            vals=gains[i,k].copy()
            vals[[LOCK[c],LOCK[n]]]=-np.inf
            j=int(vals.argmax())
            u,v=i[j],k[j]
            measured=vals[j]>.05
            if measured:
                p[u,v,:7]=f['opp'][u,v,:7]
                display[u,v]=p[u,v,:7]
            else:
                display[u,v,5]*=-1
                disputed[[c,n]]=True
            log.append([c,n,u,v,float(vals[j]),int(measured)])
    active=VISIT.reshape(Y,X)[:,SIDE-1]
    seam[active]=shared(display,flat,t.reshape(Y,X))[2][active,SIDE-1,1]
    np.savez(output/'joint.npz',joints=np.asarray(log),disputed=disputed,display=seam)
    return p,photos,seam,display,disputed

def result():
    f=np.load(WORK/'candidate.npz')
    board,trials=f['board'],f['trials']
    t=board.ravel()
    assert np.array_equal(t[LOCK],START[LOCK])
    assert all(np.array_equal(np.sort(v.ravel()//4),CELL) for v in [board,*trials])
    dist=joint_distance()
    e=ingredients()
    costs=np.load(WORK/'objective.npy')+WEIGHTS[0][-1]*neighbors(board,dist)
    base=np.load(HISTORY/'combined_cost.npy')
    selected=costs[t,CELL].copy()
    costs[t,CELL]=100
    gap=costs.min(0)-selected
    costs[t,CELL]=selected
    base[:,VISIT]=costs[:,VISIT]
    np.save(I/'combined_cost.npy',base)
    checks={k:v.copy() for k,v in LAST.items() if v.shape==(N,)}
    agreement=np.mean(trials.reshape(-1,N)==t,axis=0)
    sim=e['sim'][t,CELL]
    second=e['b'][t,CELL]
    advantage=sim-e['peak']
    seam=np.nanmean(scores(board,dist),axis=2).ravel()
    sift=e['sift'][t,CELL]
    photo=e['photo'][t,CELL]
    for key,v in dict(gap=gap,meanSeam=seam,agreement=agreement,sift=sift,visible=e['visible'],photo=photo,
                      correlation=sim,advantage=advantage,secondMatch=second).items():
        checks[key][VISIT]=v[VISIT]
    good=(e['visible']>.76)&(seam<1.72)&(agreement>=.8)&(gap>.035)&(photo<.195)
    good&=((sift>.51)&(sim>.50))|((np.minimum(second,e['a'][t,CELL])>.63)&(sim>.7)&(advantage>.02))
    good&=abs(COL-19.5)>1
    fair=(seam<1.83)&(agreement>=.60)&(sim>.535)&(gap>-.092)&(photo<.224)
    q=OLDQ.copy()
    q[VISIT]=np.where(good,2,fair.astype(int))[VISIT]
    flat=boundary(board,SIDES)
    assert np.array_equal(flat,LAST['flags'])
    p,photos,locked,display,disputed=joint(t,flat)
    q[VISIT&disputed]=0
    q[VISIT&(t%2!=PARITY)]=0
    np.savez(R/'final.npz',board=board,flags=flat,quality=q.reshape(Y,X),trials=trials,adjust=True,ornament=True,**checks)
    np.savez(R/'checks.npz',**checks)
    info=dict(np.load(WORK/'registered.npz'))
    export(board,flat,q.reshape(Y,X),'guided',profiles=p,photos=photos,locked_seam=locked,
           registration=info,clean_cells=(RIGHT|VISIT).reshape(Y,X),display_cuts=display)
    shutil.copyfile(R/'assembly.jpg',R/'final.jpg')
if __name__=='__main__':result()
