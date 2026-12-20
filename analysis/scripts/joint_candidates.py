"""Inspect near-matches that were filtered by the die assumption."""
from ornament_solve import *
def inspect():
    f,pics=cuts()
    b=np.load(R/'final.npz')['board'].ravel()
    z=f['profiles'][:,:,14]-f['opp'][:,:,7]
    d=np.load(WORK/'direct.npz')['score']
    a=np.load(WORK/'mirror.npz')['score']
    rev=np.argsort(b//4)
    cols=[219,220,258,259,260,299,300,338,340,659,660,699,700,738,739,740,741,780]
    rows=[]
    target=grid_image(np.load(RUN/'lattice.npy'),projected('direct'),96)
    for c in cols:
        x,y=COL[c]*96,ROW[c]*96
        patch=target[y-25:y+121,x-25:x+121]
        tile=cv.resize(patch,(256,256))
        cv.putText(tile,str(c),(9,242),cv.FONT_HERSHEY_SIMPLEX,1,(255,110,0),2,cv.LINE_AA)
        row=[tile]
        tokens=[b[c],*np.argsort(-(.56*d[:,c]+.44*a[:,c]))[:6]]
        for t in tokens:
            i,k=divmod(int(t),4)
            q=np.rot90(pics[i] if i in pics else read(i),k).copy()
            cv.putText(q,f'{i}/{rev[i]}',(8,238),cv.FONT_HERSHEY_SIMPLEX,.88,(255,110,0) if k%2==PARITY[c] else (0,60,250),2,cv.LINE_AA)
            row.append(q)
        rows.extend(row)
    save(WORK/'special.jpg',sheet(rows,8),.441)
    for i in [306,384,837,194,673,928,690,779,957,838,940,252,42,469,729,989]:
        c=rev[i]
        print(i,c,round(float(d[b[c],c]),2),OLDQ[c],np.round(z[i],2))
if __name__=='__main__':inspect()
