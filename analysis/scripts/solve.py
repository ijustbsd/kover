"""One-to-one matching against the print, with neighbour consistency and ambiguity estimates."""
from reference import *
from compare import compare
from publish import export
import sys

def generate(e):
    cells=np.arange(N)
    sides=np.array([cells<X,cells%X==X-1,cells>=N-X,cells%X==0]).T
    flat=np.load(I/'flat.npy')
    raw=np.load(I/'profiles.npy')
    s=rank(raw,np.load(I/'rim_features.npy'))
    evidence=.48*raw[:,:,16]+.17*np.clip(s+1.45,-1.1,1.1)
    # Reward straight runs at the exterior only, with an extra penalty for
    # interior-facing edges having a very distinct rim print.
    flags=np.stack([np.roll(evidence,-k,axis=1) for k in range(4)],axis=1).reshape(4*N,4)
    ext=sides.any(1)
    score=np.where(ext[None,:],0.,(.32*e['coarse']+.68*e['cost'])*(.68+.32*e['vis']))
    score-=.35*e['bonus']
    score-=.91*flags@sides.T.astype('f')
    score+=.57*np.maximum(flags-.12,0)@(~sides).T.astype('f')
    score+=.38*sides.sum(1)
    parity=(cells%X+cells//X+int(e['phase']))%2
    score[(np.arange(4*N)[:,None]%2)!=parity[None,:]]=100
    return score.astype('f'),sides

def assign(cost):
    view=cost.reshape(N,4,N)
    c=view.min(1)
    ids,sl=linear_sum_assignment(c)
    board=np.zeros(N,'i')
    board[sl]=4*ids+view[ids,:,sl].argmin(1)
    assert cost[board,np.arange(N)].max()<50
    return board.reshape(Y,X)

def boundary(board,sides):
    flags=np.zeros((N,4),bool)
    for t,f in zip(board.ravel(),sides):
        flags[t//4]=np.roll(f,int(t%4))
    return flags

def neighbors(board,dist):
    # Cost of placing each candidate next to the four current neighbours.
    m=np.zeros((4*N,N),'f')
    candidate=np.arange(4*N)
    for k,(dy,dx) in enumerate(DIRECTIONS):
        y,x=np.mgrid[:Y,:X]
        ok=((x+dx>=0)&(y+dy>=0)&(x+dx<X)&(y+dy<Y)).ravel()
        other=np.roll(board,(-dy,-dx),axis=(0,1)).ravel()
        a=candidate//4*4+(candidate+k)%4
        b=other//4*4+(other+k+2)%4
        m[:,ok]+=dist[a[:,None],b[None,ok]]
    return m

def optimise(score,dist,start,seed=43,loops=12):
    rng=np.random.default_rng(seed)
    board=start.copy()
    cells=np.arange(N)
    # Refine independent checkerboard sets. Every move is an assignment
    # between interchangeable cells and conserves the number of pieces.
    for it in range(loops):
        strength=.09*min(1,(it+2)/5)
        temp=.032*max(0,1-it/(loops-3))**2
        for parity in [0,1]:
            ix=np.flatnonzero((cells//X+cells%X)%2==parity)
            ids=board.ravel()[ix]//4
            ng=neighbors(board,dist)
            tokens=4*ids[:,None]+np.arange(4)
            c=score[tokens[:,:,None],ix]+strength*ng[tokens[:,:,None],ix]
            if temp:c+=rng.normal(0,temp,c.shape)
            i,j=linear_sum_assignment(c.min(axis=1))
            board.ravel()[ix[j]]=tokens[i,c[i,:,j].argmin(axis=1)]
        if it<loops-3 and it%3==1:
            cand=assign(score+.6*strength*neighbors(board,dist))
            if energy(cand,score,dist)<energy(board,score,dist):board=cand
    return board

def energy(b,score,dist):
    return np.sum(score[b.ravel(),np.arange(N)])+.09*np.nansum(scores(b,dist))/2

def confidence(b,sc,dist,e,trials):
    ids=b.ravel()
    loc=np.arange(N)
    match=ids//4
    local=sc+.09*neighbors(b,dist)
    local[ids,loc]+=0
    gap=-local[ids,loc]
    local[ids,loc]=100
    gap+=local.min(0)
    seam=np.nanmean(scores(b,dist),axis=2).ravel()
    sift=e['bonus'][ids,loc]
    same=np.mean(np.array(trials).reshape(-1,N)==ids,axis=0)
    covered=e['vis']>.75
    photo=e['cost'][ids,loc]
    ok=(same>=.8)&(gap>.03)&(seam<1.8)&covered&((sift>.43)|(photo<.43))
    plausible=(same>=.6)&(gap>-.055)&(seam<2.0)&((photo<.64)|(sift>.3))&covered
    q=plausible.astype(int)
    q[ok]=2
    print('sift',np.sum(sift>.45),'stable',np.sum(same>.79),'gap',np.round(np.percentile(gap,[10,50,90]),3),'quality',np.bincount(q,minlength=3))
    np.savez(R/'checks.npz',gap=gap,meanSeam=seam,agreement=same,sift=sift,visible=e['vis'],photo=photo)
    return q.reshape(Y,X)

def main():
    e=dict(np.load(I/'evidence.npz'))
    e['coarse']=np.load(I/'box_coarse.npz')['cost']
    score,sides=generate(e)
    start=assign(score)
    overview(start,'start.jpg')
    flat=boundary(start,sides)
    print('corners',np.where(flat.sum(1)==2)[0],flush=True)
    # The previous blind experiment marked its own edges as non-matchable.
    # Treat them neutrally if the cover evidence changes the perimeter.
    dist=np.load(I/'distances.npy')
    dist[dist>10]=1.72
    dist=np.clip(dist,.50,2.45)
    trials=[]
    for seed in range(4):
        b=optimise(score,dist,start,seed+75)
        print('trial',seed,'energy',round(energy(b,score,dist),2),'same as first',np.sum(b==start),flush=True)
        trials.append(b)
    board=min(trials,key=lambda b:energy(b,score,dist))
    flat=boundary(board,sides)
    q=confidence(board,score,dist,e,trials)
    np.savez(R/'solution.npz',board=board,flags=flat,quality=q,trials=trials)
    overview(board,'solution.jpg')
    export(board,flat,q,'guided')
if __name__=='__main__':main()
