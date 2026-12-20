from compare import *
import ctypes,subprocess
from itertools import product

X,Y=40,25
DIRECTIONS=((-1,0),(0,1),(1,0),(0,-1))

def initial(mask,parity,seed):
    rng=np.random.default_rng(seed)
    cells=np.zeros((Y,X),int)
    cells[0,:]|=1
    cells[:,-1]|=2
    cells[-1,:]|=4
    cells[:,0]|=8
    sides=np.sum(mask*(1<<np.arange(4)),axis=1)
    board=np.full((Y,X),-1,'i')
    free=set(range(Y*X))
    for count in [2,1,0]:
        for y,x in np.argwhere(np.vectorize(int.bit_count,otypes=[int])(cells.astype(object))==count):
            k=(x+y+parity)%2
            rot=np.array([k,k+2])
            target=cells[y,x]
            opt=((target<<rot)|(target>>(4-rot)))&15
            a=np.array(sorted(free))
            i,j=np.where(sides[a,None]==opt)
            if not len(i):raise ValueError((x,y,k,target))
            u=rng.integers(len(i));idx=a[i[u]]
            board[y,x]=4*idx+rot[j[u]]
            free.remove(idx)
    return board

def scores(board,cost):
    out=np.full((Y,X,4),np.nan)
    for k,(dy,dx) in enumerate(DIRECTIONS):
        y,x=np.mgrid[:Y,:X]
        ok=(x+dx>=0)&(x+dx<X)&(y+dy>=0)&(y+dy<Y)
        other=np.roll(board,(-dy,-dx),axis=(0,1))
        a=board//4*4+(board+k)%4
        b=other//4*4+(other+k+2)%4
        out[:,:,k][ok]=cost[a[ok],b[ok]]
    return out

def overview(board,name):
    par=np.load(I/'profiles.npy')
    pics=[]
    for t in board.ravel():
        im=normalized(read(t//4),par[t//4])
        pics.append(np.rot90(im,t%4)[30:110,30:110])
    save(R/name,sheet(pics,X),.48)

def run(iterations=7000000,runs=6):
    so=I/'arrange.so'
    subprocess.run(['c++','-std=c++17','-O3','-shared','-fPIC',str(WORK/'scripts'/'arrange.cpp'),'-o',str(so)],check=True)
    cost=np.load(I/'distances.npy')
    flat=np.load(I/'flat.npy')
    boards=np.stack([initial(flat,k%2,k) for k in range(runs)])
    near=np.argpartition(cost,23,axis=1)[:,:24]
    near=np.take_along_axis(near,np.argsort(np.take_along_axis(cost,near,axis=1),axis=1),axis=1).astype('i')
    a=np.load(I/'profiles.npy')
    aspect=a[:,:,0]-np.roll(a[:,:,0],1,axis=1)
    bias=np.clip(aspect/16,-1,1).astype('f')*.16
    solver=ctypes.CDLL(str(so)).solve
    f=np.ctypeslib.ndpointer('f',flags='C_CONTIGUOUS')
    i=np.ctypeslib.ndpointer('i',flags='C_CONTIGUOUS')
    solver.argtypes=[f,f,i,i,ctypes.c_int,ctypes.c_int]
    solver.restype=None
    solver(cost,bias,near,boards,iterations,runs)
    np.save(I/'trials.npy',boards)
    energy=[]
    for b in boards:
        assert np.array_equal(np.sort(b.ravel()//4),np.arange(X*Y))
        sc=scores(b,cost)
        print(np.round(np.nanpercentile(sc,[0,25,50,75,95,100]),2),int(np.sum(sc<1)/2))
        energy.append(np.nanmean(sc)+bias.ravel()[b].mean()*.5)
    best=boards[np.argmin(energy)]
    np.save(R/'blind.npy',best)
    overview(best,'blind.jpg')
if __name__=='__main__':run()
