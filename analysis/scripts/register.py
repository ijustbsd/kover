"""Match photos to the 4080 px wide reference. Store inlier pairs for local distortion correction."""
from common import *
from time import time
import sys

def points(im):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    k,desc = cv.SIFT_create(nfeatures=45000, contrastThreshold=.05).detectAndCompute(gray,None)
    desc = np.sqrt(desc / (desc.sum(axis=1,keepdims=True)+1.e-6))
    return np.float32([x.pt for x in k]),desc

def main():
    ref = photo(4701,4)
    print(ref.shape,flush=True)
    save(I/'ref.jpg',ref,.4)
    save(I/'overview.jpg',ref)
    for n in [4701,4710,4713,4717]:
        a=photo(n,2)
        y,x=np.array(a.shape[:2])//2
        save(I/f'sample{n}.png',a[y-450:y+450,x-600:x+600])
        del a
    if 'samples' in sys.argv: return
    k0,d0=points(ref)
    tree=cv.FlannBasedMatcher(dict(algorithm=1,trees=5),dict(checks=64))
    tree.add([d0])
    tree.train()
    transforms={4701:np.eye(3)}
    for n in [4710,4713,4717,4728,4732,4734,4736,4739,4741,4746,4748,4751,4754,4756,4800,4618]:
        t=time()
        scale=4 if 4701<=n<=4717 else 1
        im=photo(n,scale)
        sm=cv.resize(im,None,fx=.6,fy=.6,interpolation=cv.INTER_AREA)
        k,d=points(sm)
        hits=[m for m,b in tree.knnMatch(d,k=2) if m.distance < .72*b.distance]
        xy=k[[m.queryIdx for m in hits]]/.6
        uv=k0[[m.trainIdx for m in hits]]
        H,mask=cv.findHomography(xy,uv,cv.USAC_MAGSAC,6.)
        e=np.linalg.norm(project(xy,H)-uv,axis=1)
        keep=e<12
        xy,uv=xy[keep],uv[keep]
        print(n,len(xy),np.round(np.median(e[keep]),2),np.rint(project([[0,0],im.shape[1::-1]],H)).astype(int).ravel(),round(time()-t,2),flush=True)
        transforms[n]=H
        np.savez(I/f'map{n}.npz',xy=xy,uv=uv,H=H)
        dump(I/'transforms.json',transforms)
if __name__=='__main__': main()
