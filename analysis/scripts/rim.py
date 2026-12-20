from edges import *
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment

def normalized(im,cut):
    # upright, 80x80 core, surrounding margins 30px
    grid=np.mgrid[-70:70,-70:70].astype('f')/80
    top,right,bot,left=cut[:,1]
    x=128+(right-left)*.5+grid[1]*(right+left)
    y=128+(bot-top)*.5+grid[0]*(bot+top)
    return cv.remap(im,x,y,cv.INTER_LINEAR)

def panel(ix,name,ncol=10):
    imgs=[]
    for k in ix:
        i,s=divmod(k,4)
        a=np.rot90(read(i),s).copy()
        cv.putText(a,str(k),(10,231),cv.FONT_HERSHEY_SIMPLEX,1.25,(255,90,0),3,cv.LINE_AA)
        imgs.append(a)
    save(I/(name+'.jpg'),sheet(imgs,ncol),.45)

def features(a):
    feats=[]
    for i in range(len(a)):
        im=normalized(read(i),a[i])
        for s in range(4):
            u=np.rot90(im,s)
            strip=u[32:69,33:107].astype('f')
            colors=strip.mean(axis=1)
            med=np.quantile(strip,[.2,.8],axis=1).transpose(1,0,2).reshape(-1,6)
            feats.append(cv.resize(np.column_stack([colors,med]),(9,15),interpolation=cv.INTER_AREA).ravel())
    return np.array(feats)

def rank(a,feat):
    delta=a[:,:,16].ravel()
    good=np.argsort(-delta)[:60]
    diff=cdist(feat,feat[good])/np.sqrt(feat.shape[1])
    match=np.mean(np.sort(diff,axis=1)[:,:3],axis=1)
    # Estimate strength of a long, near-horizontal stripe of the outer carpet band.
    score=delta*.46-match/21.-a[:,:,15].ravel()*.28
    return score.reshape(-1,4)

def choose(score):
    # Include four corners (one horizontal tab pair and one vertical pair per long side).
    corners=score+np.roll(score,-1,axis=1)
    # A 40 by 25 grid has two corners of each handedness.
    row,corner=linear_sum_assignment(-np.repeat(corners.reshape(-1,2,2).max(1).T,2,axis=0))
    flags=np.zeros(score.shape,bool)
    for i,j in zip(corner,row//2):
        k=j+2*corners[i,j::2].argmax()
        flags[i,k]=flags[i,(k+1)%4]=True
    # A regular 40x25 alternating die has 65 flat sides of each polarity.
    val=score.copy()
    val[corner]=-1000
    cost=np.repeat(val.reshape(-1,2,2).max(1).T,61,axis=0)
    slots,edge=linear_sum_assignment(-cost)
    s=slots//61+2*val.reshape(-1,2,2)[edge,:,slots//61].argmax(axis=1)
    flags[edge,s]=True
    return flags

if __name__=='__main__':
    a=np.load(I/'profiles.npy')
    feat=features(a)
    np.save(I/'rim_features.npy',feat)
    score=rank(a,feat)
    mask=choose(score)
    ix=np.flatnonzero(mask.ravel())
    print('corners',np.where(mask.sum(1)==2),np.where(mask.sum(1)==2,score.max(1),-10).max())
    print('scores',np.percentile(score[mask],[0,10,50,90,100]))
    panel(ix[np.argsort(-score.ravel()[ix])],'frame')
    panel(np.argsort(-np.where(mask,-1000,score).ravel())[:60],'possible')
    np.save(I/'flat.npy',mask)
