"""Compare the suggested assignments near the two ends using their full rendered colours."""
from ornament_export import *
from ornament_report import reference,evaluate,K,AREAS
import json

def rows():
    z=np.load(WORK/'candidate.npz')
    ref,v=reference()
    a=assemble(get_atlas(True))
    b=assemble(get_atlas(False))
    maps=[]
    for pic in [a,b]:
        gray=lambda t:cv.GaussianBlur(cv.cvtColor(t,cv.COLOR_BGR2GRAY).astype('f'),(0,0),K*.12)
        err=abs(gray(pic)-gray(ref))
        maps.append(err.reshape(Y,K,X,K).mean((1,3)).ravel())
    for y in [5,6,7,8,9,15,16,17,18,19]:
        ix=y*40+np.arange(16,24)
        print(y,'before',np.rint(maps[0][ix]).astype(int),'after',np.rint(maps[1][ix]).astype(int),'id',z['board'].ravel()[ix]//4)
    parts=[]
    for m in [TOP,BOTTOM]:
        for pic in [ref,a,b]:
            y,x=np.nonzero(m.reshape(Y,X))
            parts.append(pic[y.min()*K:(y.max()+1)*K,x.min()*K:(x.max()+1)*K])
    save(WORK/'ends_compare.jpg',np.vstack((np.hstack(parts[:3]),np.hstack(parts[3:]))))
if __name__=='__main__':rows()
