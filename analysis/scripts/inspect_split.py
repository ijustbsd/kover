"""Contact sheets for checking the inferred change in the cut pattern."""
from realign import *
from edges import sheet

def inspect(t,label):
    arr=t.reshape(Y,X)
    for name,cols,n in [('joint',[19,20],10),('corners',[0,39],10)]:
        m=[np.rot90(read(v//4),v%4).copy() for v in arr[:,cols].ravel()]
        save(RUN/f'{name}_{label}.jpg',sheet(m,n),.42)
    profiles=np.load(I/'profiles.npy')
    z=[normalized(np.rot90(read(v//4),v%4).copy(),np.roll(profiles[v//4],-v%4,axis=0))[30:110,30:110] for v in t.ravel()]
    save(RUN/f'cores_{label}.jpg',sheet(z,40),.32)
    a=profiles[:,:,14]
    b=np.load(RUN/'opposite.npy')[:,:,7]
    d=a-b
    for x,s in [(19,1),(20,3),(21,3),(39,1)]:
        tok=arr[:,x]
        print(x,'opposite vs original',np.round(d[tok//4,(tok+s)%4].mean(),3),
              'flat',round(profiles[tok//4,(tok+s)%4,16].mean(),3))

if __name__=='__main__':
    if len(sys.argv)>1:inspect(np.load(RUN/'candidate.npz')['board'],'split')
    else:
        inspect(np.load(BASE/'final.npz')['board'],'old')
        inspect(np.load(RUN/'proposal.npy'),'proposal')
