"""Compare every tab with every socket by its fitted profile and the colour of the print."""
from rim import *
from scipy.ndimage import gaussian_filter1d

def sample(i,im,p):
    items=[]
    for s in range(4):
        u=np.rot90(im,s)
        v=p[i,s].copy()
        # Re-estimate side length from the adjoining baselines.
        left,right=p[i,(s-1)%4,1],p[i,(s+1)%4,1]
        v[0]=left+right
        x,y=path(v[None])
        x[0,:16]+=(right-left)*.5*np.linspace(1,0,16)
        x[0,-16:]+=(right-left)*.5*np.linspace(0,1,16)
        X,Y=128+x[0],128-y[0]
        dx,dy=np.gradient(X),np.gradient(Y)
        norm=np.maximum(np.hypot(dx,dy),.01)
        q=np.arange(4,14,2,dtype='f')[:,None]
        colors=cv.remap(u,X-q*dy/norm,Y+q*dx/norm,cv.INTER_LINEAR)
        items.append(colors)
    return items

def root_mean_diff(a,b):
    return np.sqrt(cdist(a.reshape(len(a),-1),b.reshape(len(b),-1),'sqeuclidean').astype('f')/np.prod(a.shape[1:]))

def compare():
    a=np.load(I/'profiles.npy')
    mask=np.load(I/'flat.npy')
    par=np.where(mask[:,:,None],a[:,:,7:14],a[:,:,:7])
    rgb=np.array([sample(i,read(i),par) for i in range(len(a))]).reshape(-1,5,53,3)
    # Soft colour classes are less sensitive to highlights and the black cardboard bevel.
    palette=np.float32([[23,18,21],[39,36,133],[92,146,185],[175,195,211]])
    dist=np.sum((rgb[:,:,:,None].astype('f')-palette)**2,axis=-1)
    color=np.exp(-(dist-dist.min(-1,keepdims=True))/3500)
    color/=color.sum(axis=-1,keepdims=True)
    traces=gaussian_filter1d(color.mean(1),1.3,axis=1)
    np.save(I/'traces.npy',traces)
    ix=np.arange(len(traces))
    tab=ix[1::2]
    slot=ix[::2]
    p=par.reshape(-1,7).copy()
    p[:,0]=(np.roll(par[:,:,1],1,axis=1)+np.roll(par[:,:,1],-1,axis=1)).ravel()
    # Opposite traversals reverse the sign of the centre displacement.
    geo=p[:,[0,3,4,5,6]].copy()
    geo[:,3]=np.abs(geo[:,3])
    geo[slot,1]*=-1
    geo[slot,4]*=-1
    geo/=np.float32([10,6,3,5,5])
    geom=root_mean_diff(geo[tab],geo[slot])
    sh=np.full_like(geom,100.)
    for shift in [0,-1,1,-2,2]:
        d=root_mean_diff(traces[tab,3:50:2],traces[slot,::-1][:,3+shift:50+shift:2])
        sh=np.minimum(sh,d+.009*abs(shift))
    cost=sh+.074*np.minimum(geom,3.)
    cost[(tab[:,None]//4==slot[None,:]//4)|mask.ravel()[tab,None]|mask.ravel()[None,slot]]=100.
    print('geometry',np.percentile(geom,[5,50,95]),'best score',np.percentile(cost.min(1),[5,50,95]))
    # Normalise against each side’s typical alternatives to reduce plain-colour bias.
    score=np.full((len(ix),len(ix)),50.,'f')
    rank1=np.partition(cost,4,axis=0)[4:5].clip(.08,.36)
    rank2=np.partition(cost,4,axis=1)[:,4:5].clip(.08,.36)
    cost=cost/(np.sqrt(rank1*rank2))
    score[1::2,0::2]=cost
    score[0::2,1::2]=cost.T
    choice=np.argmin(score,axis=1)
    valid=~mask.ravel()
    reciprocal=valid&(choice[choice]==ix)
    gap=np.partition(score,1,axis=1)[:,1]-score.min(1)
    print('mutual',sum(reciprocal)//2,'large margin',sum(reciprocal&(gap>.15)&(gap[choice]>.15))//2)
    np.save(I/'distances.npy',score)
    np.savez(I/'quality.npz',choice=choice,reciprocal=reciprocal,gap=gap)
    # Preview strongest and typical pairings.
    ids=np.where(reciprocal&(ix%2==1))[0]
    ids=ids[np.argsort(-np.minimum(gap[ids],gap[choice[ids]]))]
    pairs=[]
    for k in np.r_[ids[:12],ids[len(ids)//2:len(ids)//2+12]]:
        j=choice[k]
        l=np.rot90(read(k//4),int(k%4)-1)
        r=np.rot90(read(j//4),int(j%4)-3)
        pairs.append(np.hstack([l,r]))
    save(I/'pairs.jpg',sheet(pairs,4),.55)
if __name__=='__main__':compare()
