"""Study which side of the line carries the red ground and which carries the dots."""
from corner_match import *
def waves():
    v=np.load(HERE/'photographs.npy')
    f,ims=cuts()
    dst=[]
    for k in range(4):
        z=np.rot90(v,k,axes=(1,2))[:,16:48,18:46]
        def attr(u,l,h):
            return (u*z[:,:,:,3])[:,l:h].sum((1,2))/(z[:,l:h,:,3].sum((1,2))+.001)
        y,r,g,a=z.transpose(3,0,1,2)
        y,r,g=np.moveaxis(z[:,:,:,:3]/np.maximum(z[:,:,:,3:],.001),3,0)
        score=attr(r,0,9)+attr(np.clip(g*3,0,.6),12,31)+attr(y,13,29)-attr(g,0,7)-.23*attr(y,0,9)
        dst.append(score)
    d=np.array(dst).T
    j=np.argsort(-d.max(1))
    j=j[~np.isin(j,RING)][:204]
    t=j*4+d[j].argmax(1)
    labels=[f'{i//4}/{i%4} {POS[i//4]}' for i in t]
    save(HERE/'waves.jpg',mosaic(t,ims,labels,14,.477))
    np.save(HERE/'wave.npy',d)
if __name__=='__main__':waves()
