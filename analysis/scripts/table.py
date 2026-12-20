from common import *
from scipy.spatial import cKDTree

# Back and front intersections with two straight table joints on the overview.
SRC=np.float32([[460,379],[1197,369],[1290,1185],[390,1197]])*2.5
DST=np.float32([[1050,0],[3090,0],[3090,2090],[1050,2090]])
F=cv.getPerspectiveTransform(SRC,DST)
B=np.linalg.inv(F)
W,L=4140,2090
S=3
def local_field(n,grid):
    a=np.load(I/f'map{n}.npz')
    xy,uv,H=a['xy'],a['uv'],a['H']
    m=np.linalg.inv(H)
    error=xy-project(uv,m)
    d,ix=cKDTree(uv).query(grid,k=48)
    v=error[ix]
    med=np.median(v,axis=1,keepdims=True)
    weight=(np.linalg.norm(v-med,axis=2)<2.8)*np.exp(-.5*(d/np.maximum(18,d[:,10:11]))**2)
    corr=(weight[:,:,None]*v).sum(axis=1)/np.clip(weight.sum(axis=1,keepdims=True),.001,None)
    return project(grid,m)+corr

def build():
    # Dense field sampled at 10 px intervals in the rectified space.
    grid=project(np.mgrid[:L+1:10,:W+1:10][::-1].transpose(1,2,0),B)
    im=np.zeros((L*S,W*S,3),np.uint8)
    quality=np.zeros(im.shape[:2],np.float32)
    y,x=np.mgrid[:L+1:10,:W+1:10]
    for n in [4701,4710,4713,4717]:
        if n==4701:
            xy=grid
        else:
            xy=local_field(n,grid)
        xy=xy.reshape(y.shape+(2,))
        q=np.minimum(1,np.minimum.reduce([xy[:,:,0],xy[:,:,1],4079-xy[:,:,0],3059-xy[:,:,1]])/100.)
        if n==4701: q*=.25
        else: q*=1-0.3*(((xy[:,:,0]-2040)/2040)**2+((xy[:,:,1]-1530)/1530)**2)
        print('align',n,flush=True)
        a=photo(n)
        for i in range(0,L*S,240):
            j=min(i+240,L*S)
            u,v=np.meshgrid(np.arange(W*S,dtype=np.float32)/(10*S),np.arange(i,j,dtype=np.float32)/(10*S))
            uv=cv.remap(xy.astype('f'),u,v,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
            w=cv.remap(q.astype('f'),u,v,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
            c=cv.remap(a,4*uv+1.5,None,cv.INTER_LINEAR)
            take=w>quality[i:j]
            im[i:j][take]=c[take]
            quality[i:j][take]=w[take]
        del a
    save(I/'table.jpg',im,1,97)
    save(I/'rectified.jpg',im,1/8)
    save(I/'crop.jpg',im[2700:3450,5700:6750])
    del im
    # Full-frame map in original photograph coordinates with room to pan.
    a=photo(4701,2)
    save(WEB/'table.jpg',a[1740:6060],.75,89)
    save(WEB/'thumb.jpg',a[1740:6060],.06,88)
    dump(I/'calibration.json',dict(rectifiedToPhoto=B,scale=S,width=W,height=L))
if __name__=='__main__': build()
