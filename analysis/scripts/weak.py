"""Inspect the cells whose supporting measurements disagree."""
from print_fit import *
from edges import sheet

def inspect():
    b=np.load(R/'final.npz')
    t=b['board'].ravel()
    ids=t//4
    prop=np.load(I/'poses.npz')['poses']
    prof=np.load(I/'profiles.npy')
    score=b['correlation']
    loss=prof[ids,:,14].mean(1)
    cells=CELL[CENTRE]
    selected=cells[np.argsort(score[cells])[:48]]
    images=[]
    for c in selected:
        tile=np.rot90(read(ids[c]),t[c]%4).copy()
        cv.putText(tile,f"{c}/{ids[c]}",(9,243),cv.FONT_HERSHEY_SIMPLEX,.84,(255,110,0),2,cv.LINE_AA)
        images.append(tile)
    save(RUN/'weak.jpg',sheet(images,8),.55)
    for group in [CENTRE&(score<.55),CENTRE&(score>.76),CENTRE&(score>=.55)&(score<=.76)]:
        print(group.sum(),'quality',prop[ids[group],-1].mean(),'loss',loss[group].mean(),
          'width',prof[ids[group],t[group]%4,0].mean(),'height',prof[ids[group],(t[group]+1)%4,0].mean())
    delta=np.load(RUN/'refit_direct.npz')['delta'][t,CELL]
    def mean_by(mask,axis,dim):
        return [np.median(delta[mask&(axis==k)],axis=0) for k in range(dim) if (mask&(axis==k)).any()]
    mask=INNER&(score>.68)
    print('offset x',np.round(np.stack(mean_by(mask,COL,X))[:,0],2))
    print('offset y',np.round(np.stack(mean_by(mask,ROW,Y))[:,1],2))
if __name__=='__main__':inspect()
