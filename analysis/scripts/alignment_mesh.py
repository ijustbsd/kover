"""Fit a shared, smooth lattice to account for variable cut widths and camera scale.
Each point belongs to the entire assembly. No separate pixel motion at a seam.
"""
from alignment_base import *
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

def basis(n,k,sub):
    # Linear interpolation from regularly spaced control points at cell corners.
    x=((np.arange(n*k)+.5)/k)*sub
    col=np.floor(x).astype(int)
    i=np.arange(n*k)
    return csr_matrix((np.r_[col+1-x,x-col],(np.r_[i,i],np.r_[col,col+1])),shape=(n*k,n*sub+1))

def field(nodes,k):
    sub=(nodes.shape[0]-1)//Y
    by,bx=basis(Y,k,sub),basis(X,k,sub)
    return np.stack([by@(bx@q.T).T for q in nodes.transpose(2,0,1)],-1).astype('f')

def fit(pic,sub=1,limit=.13,penalty=.014,steps=36,strain=0.):
    target=FROZEN['ref']
    valid=FROZEN['valid']
    x,y=np.meshgrid(np.arange(X*K,dtype='f'),np.arange(Y*K,dtype='f'))
    shape=(Y*sub+1,X*sub+1,2)
    by,bx=basis(Y,K,sub),basis(X,K,sub)
    def gray(a):
        return cv.cvtColor(a,cv.COLOR_BGR2GRAY).astype('f')/255
    def blur(v):
        return cv.GaussianBlur(v,(0,0),K*.12,borderType=cv.BORDER_REFLECT)
    goal=blur(gray(target))
    goal=(goal-goal[valid].mean())/(goal[valid].std()+1.e-8)
    start=gray(pic)
    dx=cv.Sobel(start,cv.CV_32F,1,0,ksize=3,scale=1/8)
    dy=cv.Sobel(start,cv.CV_32F,0,1,ksize=3,scale=1/8)
    source=cv.merge([start,dx,dy])
    def project(v):
        return np.stack([by@(bx@a.T).T for a in v.transpose(2,0,1)],axis=-1).astype('f')
    def objective(v):
        pos=v.reshape(shape)
        dr=project(pos)*K
        current,gx,gy=cv.split(cv.remap(source,x+dr[:,:,0],y+dr[:,:,1],cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE))
        q=blur(current)
        norm=q[valid].std()+1.e-8
        a=(q-q[valid].mean())/norm
        corr=float(np.mean((a*goal)[valid]))
        adj=blur((corr*a-goal)*valid)*(K/(valid.sum()*norm))
        grad=np.stack([by.T@(bx.T@(adj*g).T).T for g in [gx,gy]],axis=2)
        # Resist changes in cell size, shear and displacement of the perimeter.
        loss=1-corr
        for axis in (0,1):
            delta=np.diff(pos,axis=axis)
            weight=penalty*sub**2/(.11**2*delta.size)
            loss+=weight*np.sum(delta**2)
            pad=[(1,1) if j==axis else (0,0) for j in range(3)]
            grad+=2*weight*np.diff(np.pad(-delta,pad),axis=axis)
            if strain:
                # Large local changes of scale or shear are incompatible
                # with a photograph of largely rigid interlocking pieces.
                excess=delta-np.clip(delta,-.16/sub,.16/sub)
                w=strain*sub**2/delta.size
                loss+=w*np.sum(excess**2)
                grad+=2*w*np.diff(np.pad(-excess,pad),axis=axis)
        bias=penalty*.65/(.105**2*pos.size)
        loss+=bias*np.sum(pos**2)
        grad+=2*bias*pos
        return loss,grad.ravel()
    initial=np.zeros(shape)
    b=np.full(shape,limit)
    b[[0,-1]]=0
    b[:,[0,-1]]=0
    res=minimize(objective,initial.ravel(),jac=True,bounds=list(zip(-b.ravel(),b.ravel())),
                 method='L-BFGS-B',options={'maxiter':steps,'maxcor':7,'ftol':1.e-7,'gtol':1.e-7})
    nodes=res.x.reshape(shape)
    dr=field(nodes,K)*K
    output=cv.remap(pic,x+dr[:,:,0],y+dr[:,:,1],cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    print('fit',sub,limit,penalty,res.nit,res.message,'rms',np.round(np.sqrt(np.mean(nodes**2)),4),
          'scores',metrics(output),flush=True)
    return nodes,output

if __name__=='__main__':
    pic=assemble(atlas0(),K)
    for n,limit,w in [(1,.13,.015),(1,.16,.005),(2,.12,.009)]:
        nodes,q=fit(pic,n,limit,w)
        label='test_mesh_'+str(n)+'_'+str(limit)
        np.save(OUT/(label+'.npy'),nodes)
        save(OUT/(label+'.jpg'),q)
