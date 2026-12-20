"""Find flat borders mistakenly left among the patterned interior."""
from corner import *
from rim import normalized
from scipy.spatial.distance import cdist

def find():
    f,photos=cuts()
    p=f['profiles']
    cells=np.hstack([v[0,1:-1] for v in SIDELIST])
    turns=np.hstack([np.full_like(v[0,1:-1],k) for k,v in enumerate(SIDELIST)])
    tokens=ortho(B0[cells],turns)
    good=tokens[~np.isin(tokens//4,[897,896,736,880,904,631,710,798,646,290,916,786,519,775,649,980,364,889,874])]
    keys=[]
    for i in range(N):
        raw=photos[i] if i in photos else read(i)
        for k in range(4):
            im=normalized(np.rot90(raw,k).copy(),np.roll(p[i],-k,axis=0))
            a=im[31:88,34:106].astype('f')
            keys.append(cv.resize(a,(4,19),interpolation=cv.INTER_AREA).ravel())
    keys=np.stack(keys)
    d=cdist(keys,keys[good])/np.sqrt(keys.shape[1])
    cost=d.min(1)+.4*np.partition(d,2,axis=1)[:,2]-p[:,:,16].ravel().clip(-.15,.4)*25
    pos=np.argsort(B0//4)
    cost=cost.reshape(-1,4)
    ids=np.argsort(cost.min(1))
    take=ids[~RIM[pos[ids]]][:110]
    t=take*4+cost.argmin(1)[take]
    save(HERE/'possible.jpg',mosaic(t,photos,[f'{pos[i]} #{i} {round(cost[i].min())}' for i in take],10,.55))
    np.save(HERE/'rank.npy',cost)
    ids=np.argsort(-np.sort(p[:,:,16],axis=1)[:,-2])
    take=ids[:60]
    save(HERE/'flat.jpg',mosaic(take*4,photos,[f'{pos[i]} #{i}' for i in take],10,.57))
    take=ids[~RIM[pos[ids]]][:70]
    save(HERE/'flat_inside.jpg',mosaic(take*4,photos,[f'{pos[i]} #{i}' for i in take],10,.5))
    take=[385,820,464,702,880,631,290,916,897,874,364,775,786,904,896,736,710,798,646,519,649,980,889,799]
    save(HERE/'odd.jpg',mosaic(np.array(take)*4,photos,[f'{pos[i]} #{i}' for i in take],6,.85))
if __name__=='__main__':find()
