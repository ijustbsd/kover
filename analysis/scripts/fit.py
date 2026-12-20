from detect import *
import ctypes,subprocess

def scan(m,c,flexible=False):
    so=I/'fit.so'
    subprocess.run(['c++','-std=c++17','-O3','-fPIC','-shared',str(WORK/'scripts'/'fit.cpp'),'-o',str(so)],check=True)
    lib=ctypes.CDLL(str(so))
    f=lib.searchFlexible if flexible else lib.search
    ptr=np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS')
    f.argtypes=[ptr,ctypes.c_int,ctypes.c_int,ptr,ctypes.c_int,ptr]
    f.restype=None
    out=np.zeros((len(c),7),'f')
    field=cv.distanceTransform(m,cv.DIST_L2,5)-cv.distanceTransform(255-m,cv.DIST_L2,5)
    f(field,*m.shape[::-1],np.ascontiguousarray(c,'f'),len(c),out)
    return out

def unique(c,dist=64):
    tree=cKDTree(c[:,:2])
    skip=np.zeros(len(c),bool)
    ids=[]
    for i in np.argsort(-c[:,6]):
        if skip[i]:continue
        ids.append(i)
        skip[tree.query_ball_point(c[i,:2],dist)]=True
    return c[ids]

def tiles(im,poses,size=224,scale=1.5):
    z=np.arange(size,dtype='f')-size/2
    u,v=np.meshgrid(z,z)
    for x,y,a,w,h,flags,score in poses:
        C,D=np.cos(a),np.sin(a)
        yield cv.remap(im,scale*x+C*u-D*v,scale*y+D*u+C*v,cv.INTER_LINEAR)

def sheet(images,cols):
    a=np.array(images)
    n,h,w=a.shape[:3]
    return a.reshape((-1,cols,h,w)+a.shape[3:]).swapaxes(1,2).reshape((n//cols*h,cols*w)+a.shape[3:])

def stats(c):
    print(len(c),'score',np.round(np.percentile(c[:,6],[0,5,10,25,50,75,95,100]),2))
    print('sides',np.bincount(c[:,5].astype(int),minlength=16),'size',np.round(np.percentile(c[:,3:5],[5,25,50,75,95],axis=0),2))

if __name__=='__main__':
    m=cv.imread(str(I/'mask.png'),0)
    a=np.load(I/'seeds.npz')
    out=scan(m,a['xy'])
    np.save(I/'search.npy',out)
    c=unique(out)
    stats(c)
    stats(c[:1000])
    print('scores near 1000',c[900:1050:10,6])
    im=cv.imread(str(I/'table.jpg'))
    for name,idx in [('random',np.linspace(0,min(len(c)-1,999),48).astype(int)),('weak',np.arange(968,1016).clip(max=len(c)-1))]:
        save(I/(name+'.jpg'),sheet(list(tiles(im,c[idx])),8),.72)
    np.save(I/'matches.npy',c)
