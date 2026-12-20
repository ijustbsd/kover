"""Compare full neighbourhoods for small permutations of photographed pieces."""
from ornament_refine import *

def cycles(a,b):
    perm=np.argsort(a//4)[b//4]
    visited=np.zeros(N,bool)
    for i in CELL[a!=b]:
        if visited[i]:continue
        path=[]
        while not visited[i]:
            visited[i]=True
            path.append(i)
            i=perm[i]
        yield np.array(path)

def renderer():
    original=get_atlas(False)
    start=np.load(WORK/'first.npz')['board'].ravel()
    cache={}
    def render(t):
        image=original.copy()
        changed=(t!=start).reshape(Y,X)
        around=cv.dilate(changed.astype('uint8'),cv.getStructuringElement(cv.MORPH_CROSS,(3,3))).ravel()
        if around.any():
            flat=LAST['flags']
            p,photos,lock,display,disputed=joint(t,flat)
            b=t.reshape(Y,X)
            par=np.where(flat[:,:,None],p[:,:,7:14],p[:,:,:7])
            param,flags,_=shared(par,flat,b)
            tab=shared(display,flat,b)[2]
            tab[:,19,1]=lock
            tab[:,20,3]=lock*np.float32([1,1,1,-1,1,-1,-1])
            for c in CELL[around>0]:
                y,x=divmod(int(c),X)
                i,r=divmod(int(t[c]),4)
                key=(c,t[c],param[y,x].tobytes(),tab[y,x].tobytes())
                if key not in cache:
                    cache[key]=make_sprite(i,r,param[y,x],flags[y,x],tab[y,x],photos.get(i),RIGHT[c] or VISIT[c])
                image[y*T:(y+1)*T,x*T:(x+1)*T]=cache[key]
        return assemble(image,K)
    return render

def select():
    review=np.load(WORK/'review.npz')
    first=np.load(WORK/'first.npz')
    start=review['board'].ravel()
    assert np.array_equal(start,np.load(R/'final.npz')['board'].ravel())
    render=renderer()
    ref,valid=reference()
    target=cv.GaussianBlur(cv.cvtColor(ref,cv.COLOR_BGR2GRAY).astype('f'),(0,0),K*.12)
    zones=[TOP,BOTTOM,TOP&(abs(COL-19.5)<2),BOTTOM&(abs(COL-19.5)<2),BAND,SUPPORT]
    masks=[np.repeat(np.repeat(z.reshape(Y,X),K,axis=0),K,axis=1)&valid for z in zones]
    def metric(t):
        pic=render(t)
        lum=cv.GaussianBlur(cv.cvtColor(pic,cv.COLOR_BGR2GRAY).astype('f'),(0,0),K*.12)
        scores=[]
        for valid1 in masks:
            a=lum[valid1];b=target[valid1]
            scores.append([np.corrcoef(a,b)[0,1],np.abs(a-b).mean()])
        return np.array(scores)
    tests=[start,*review['trials']]
    seen=set()
    for b in review['trials']:
        for ix in cycles(start,b):
            if not CAP[ix].any():continue
            cand=start.copy()
            cand[ix]=b[ix]
            key=cand.tobytes()
            if key in seen:continue
            seen.add(key)
            tests.append(cand)
    results=[]
    base=metric(start)
    for i,b in enumerate(tests):
        z=metric(b)
        # Preserve all three patterns, prefer improvements in the weak middle
        # of the end flowers and avoid replacing an error with a nearby one.
        delta=(z[:,0]-base[:,0])-.017*(z[:,1]-base[:,1])
        merit=delta@np.array([1.,1.1,.45,.8,2.,.015])+np.minimum(delta[:4],0).sum()*.65
        results.append((merit,z))
        if i<=8:print(i,round(merit,4),np.round(z[:4,0],3),np.round(z[:2,1],2),flush=True)
    # Combine disjoint cycles only. Every accepted solution must improve
    # both ends and the frame compared with the previous web deployment.
    old=assemble(get_atlas(True),K)
    prev=np.array([[val['luminanceCorrelation'],val['meanAbsoluteError']]
                   for val in [evaluate(old,ref,valid,mask) for mask in zones]])
    def merit_fn(z):
        delta=z[:,0]-prev[:,0]-.016*(z[:,1]-prev[:,1])
        if (delta[[0,1,4]]<=0).any() or (z[[0,1,4],0]<=prev[[0,1,4],0]).any():return -1.
        return float(delta@np.array([1.,1.,.4,.5,1.5,.01])+.65*min(delta[0],delta[1]))
    opts=[j for j in range(1,len(tests)) if merit_fn(results[j][1])>0.]
    for k,j in enumerate(opts):
        moved=tests[j]!=start
        for h in opts[:k]:
            if np.any(moved&(tests[h]!=start)):continue
            b=np.where(moved,tests[j],tests[h])
            if b.tobytes() in seen:continue
            seen.add(b.tobytes())
            tests.append(b)
            results.append((0.,metric(b)))
    results=[(merit_fn(z),z) for _,z in results]
    winner=int(np.argmax([s for s,z in results]))
    assert results[winner][0]>0, 'No common improvement on the frame and both ends'
    b=tests[winner]
    print('best',winner,'of',len(tests),np.round(results[winner][1],4),'changed',CELL[start!=b],flush=True)
    np.savez(WORK/'comparisons.npz',boards=tests,metrics=[m for _,m in results],merit=[s for s,_ in results])
    # Keep an equal number of perturbed solutions from both runs for the
    # guide. These are independent trials, unlike the local review options.
    trials=np.vstack([first['trials'][::2],review['trials'][1::2].reshape(-1,Y,X)])
    np.savez(WORK/'candidate.npz',board=b.reshape(Y,X),trials=trials)
    base=np.load(WORK/'first_cost.npy')
    other=np.load(WORK/'review_cost.npy')
    np.save(WORK/'objective.npy',np.where(base>50,base,.65*base+.35*other))
if __name__=='__main__':select()
