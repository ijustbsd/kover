"""Estimate die cuts and sample the print on the inside of each fitted seam."""
from common import *
from scipy.ndimage import gaussian_filter1d
from fit import sheet

def read(i):
    return cv.imread(str(P/f'{i:04d}.jpg'))

def basis(flat=False):
    # Coordinates run clockwise from corner to corner.
    if flat:
        return np.linspace(-.5,.5,53,dtype='f'),np.zeros(53,'f')
    x=np.array([-1,-.88,-.81,-.8,-.93,-1,-.97,-.81,-.59,-.31,0,.31,.59,.81,.97,1,.93,.8,.81,.88,1])
    y=np.array([0,.03,.08,.17,.33,.52,.68,.82,.92,.98,1,.98,.92,.82,.68,.52,.33,.17,.08,.03,0])
    return np.float32(np.r_[np.linspace(-.5,-.17,16),x,np.linspace(.17,.5,16)]),np.float32(np.r_[np.zeros(16),y,np.zeros(16)])

def path(param,flat=False):
    span,Y,slope,shift,radius,depth,lean=param.T[:,:,None]
    X,Z=basis(flat)
    x=span*X
    if not flat:
        x[:,16:-16]=radius*X[16:-16]+shift+lean*Z[16:-16]
        t=np.linspace(0,1,17,dtype='f')[:16]
        x[:,:16]=-span*.5*(1-t)+x[:,16:17]*t
        x[:,-16:]=span*.5*(1-t[::-1])+x[:,-17:-16]*t[::-1]
    y=Y+slope*x+depth*Z
    return x,y

def evaluate(field,par,initial,flat):
    x,y=path(par,flat)
    v=field[np.arange(len(x))[:,None],np.clip(np.rint(128-y).astype('i'),0,154),np.clip(np.rint(x+128).astype('i'),0,255)]
    norm=np.float32([12,7,.09,8,4,6,6])
    # Robust loss truncates the contribution of obscured edges.
    return (np.minimum(np.abs(v)*.13,1.8)**1.4).mean(1)+.018*np.sum(((par-initial)/norm)**2,1)

def fit(field,p0,flat):
    p=p0.copy()
    if flat:p[:,5]=0
    best=evaluate(field,p,p0 if not flat else p,flat)
    start=p.copy()
    for fac in [1,.5,.25,.125]:
        for k in ([1,2,1] if flat else [1,2,3,5,4,6,1,3]):
            base=p.copy()
            for sign in (-1,1):
                cand=base.copy()
                cand[:,k]+=sign*fac*[0,6,.082,6,3,6,5][k]
                val=evaluate(field,cand,start,flat)
                hit=val<best
                best[hit]=val[hit]
                p[hit]=cand[hit]
    return p,best

def main():
    poses=np.load(I/'poses.npz')['poses']
    results=[]
    for b in range(0,len(poses),100):
        fields=[]
        for i in range(b,b+100):
            a=read(i)
            blue,green,red=cv.split(cv.GaussianBlur(a,(5,5),1))
            m=((green<154)|(cv.subtract(red,blue)>21)|(cv.subtract(green,blue)>17)).astype('uint8')*255
            m=cv.morphologyEx(m,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(9,9)))
            m=cv.morphologyEx(m,cv.MORPH_OPEN,cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5)))
            d=cv.distanceTransform(m,cv.DIST_L2,5)-cv.distanceTransform(255-m,cv.DIST_L2,5)
            for s in range(4):fields.append(np.rot90(d,s)[:155])
        field=np.array(fields)
        wh=np.tile(poses[b:b+100,3:5],(1,2)).ravel()*1.5
        span=wh.reshape(-1,2)[:,::-1].ravel()
        z=np.zeros_like(wh)
        p=np.column_stack([wh,span/2,z,z,z+19,np.tile([-34,34],len(z)//2),z]).astype('f')
        cut,loss=fit(field,p,False)
        flat,loss0=fit(field,p,True)
        delta=loss-loss0
        results.append(np.column_stack([cut,flat,loss,loss0,delta]))
    a=np.vstack(results).reshape(-1,4,17)
    np.save(I/'profiles.npy',a)
    d=a[:,:,16]
    print('difference flat / cut',np.percentile(d,[0,10,25,50,75,90,95,96,97,98,99,100]))
    print('number above',[(t,int((d>t).sum())) for t in [0,.1,.2,.3,.4,.5,.6]])
    print('top corner IDs',np.argsort(-np.sort(d,axis=1)[:,-2])[:15])
    ix=np.argsort(-d.ravel())
    for name,ids in [('straight',ix[:144]),('other',ix[144:192])]:
        out=[]
        for k in ids:
            i,s=divmod(k,4)
            im=np.rot90(read(i),s).copy()
            cv.putText(im,str(k),(14,233),cv.FONT_HERSHEY_SIMPLEX,1.3,(255,110,0),3,cv.LINE_AA)
            out.append(im)
        save(I/(name+'.jpg'),sheet(out,12),.44)
if __name__=='__main__':main()
