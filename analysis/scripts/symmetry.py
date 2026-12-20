from refine import *
from scipy.spatial import cKDTree
def mirror_model():
    a=cv.imread(str(I/'box_rect.jpg'))
    mask=cv.imread(str(I/'box_mask.png'),0)
    s=cv.SIFT_create(nfeatures=26000)
    def desc(a,m):
        k,d=s.detectAndCompute(cv.cvtColor(a,cv.COLOR_BGR2GRAY),m)
        return np.float32([p.pt for p in k]),np.sqrt(d/d.sum(1,keepdims=True))
    xy,d=desc(a,mask)
    tree=cv.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=72))
    tree.add([d]);tree.train()
    warped=[]
    for code in [1,0,-1]:
        src=cv.flip(a,code)
        m=cv.flip(mask,code)
        uv,g=desc(src,m)
        good=[(p.queryIdx,p.trainIdx) for p,q in tree.knnMatch(g,k=2)
            if p.distance<q.distance*.82 and np.linalg.norm(uv[p.queryIdx]-xy[p.trainIdx])<80]
        p,q=np.array(good).T
        H,inlier=cv.findHomography(uv[p],xy[q],cv.USAC_MAGSAC,10)
        print('mirror',code,'n',len(p),'inliers',int(inlier.sum()),'corners',np.rint(project([[0,0],[U,V]],H)).astype(int).ravel(),flush=True)
        w=cv.warpPerspective(src,H,(U,V))
        support=cv.warpPerspective(m,H,(U,V))
        warped.append((w,support))
        np.save(I/f'sym_{code}.npy',H)
    # Robust colour average on the reference only. Hold back the support masks
    # so that the unseen parts of the carpet are never labelled as observed.
    ref=a.copy()
    for w,valid in warped:
        cells=(mask==0)&(valid>200)
        ref[cells]=w[cells]
        mask[cells]=255
    save(I/'complete_reference.jpg',ref,1,97)
    save(I/'symmetry_check.jpg',ref,.28)
    return ref
if __name__=='__main__':mirror_model()
