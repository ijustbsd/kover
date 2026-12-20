from box import *
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
def strongest(a):
    d=[]
    for i in range(1000):
        group=a[(a[:,0]==i)&(a[:,5]<.85)&(a[:,4]>.52)&(a[:,4]<.91)]
        if len(group)<2:continue
        counts=np.linalg.norm(group[:,None,2:4]-group[None,:,2:4],axis=2)<12
        w=counts*(group[:,1:2]==group[:,1])*(.93-group[None,:,5])
        best=w.sum(1).argmax()
        if (w[best]>0).sum()>=2 and w[best].sum()>.42:
            d.append(np.average(group,axis=0,weights=w[best]))
    return np.array(d)

def periodic(data):
    for x in data[:,2:4].T:
        freq=np.arange(64.,115.,.05)
        z=np.mean(np.exp(2j*np.pi*x[None,:]/freq[:,None]),axis=1)
        k=np.argmax(abs(z))
        print('pitch',freq[k],'cohesion',abs(z[k]),'phase',np.angle(z[k])/2/np.pi,'limits',np.percentile(x,[0,2,50,98,100]))
    print('scale',np.percentile(data[:,4],[5,50,95]),'n',len(data))

if __name__=='__main__':
    a=np.load(I/'box_sift.npy')
    data=strongest(a)
    periodic(data)
    np.save(I/'cluster_votes.npy',data)
    print('x',np.histogram(data[:,2],np.arange(0,3601,45))[0])
    print('y',np.histogram(data[:,3],np.arange(0,2251,45))[0])
    print('n samples phase by layer')
    for x in data[:,2:4].T:print(np.round(np.sort(x)[:30],1))
