"""Second silhouette search in the close-up crops of weakly segmented pieces."""
from print_fit import *
from fit import scan,sheet
from edges import fit

def mask(im):
    b,g,r=cv.split(cv.GaussianBlur(im,(5,5),1.1))
    m=(g<115)|(cv.subtract(r,b)>19)|(cv.subtract(g,b)>12)
    u=m.astype('uint8')*255
    for method,size in [(cv.MORPH_CLOSE,7),(cv.MORPH_OPEN,5)]:
        u=cv.morphologyEx(u,method,cv.getStructuringElement(cv.MORPH_ELLIPSE,(size,size)))
    return u

def warp(im,transform):
    x,y,da=transform[:3]
    mat=cv.getRotationMatrix2D((128+x,128+y),float(np.rad2deg(da)),1.)
    mat[:,2]-=[x,y]
    return cv.warpAffine(im,mat,(256,256),borderMode=cv.BORDER_REPLICATE)

def measure(photos,dims,reverse=False):
    # Independent silhouette error, measured at the original photo scale.
    records=[]
    for start in range(0,len(photos),50):
        fields=[]
        for im in photos[start:start+50]:
            m=mask(im)
            d=cv.distanceTransform(m,cv.DIST_L2,5)-cv.distanceTransform(255-m,cv.DIST_L2,5)
            fields.extend([np.rot90(d,k)[:155] for k in range(4)])
        f=np.stack(fields)
        span=np.tile(dims[start:start+50],(1,2)).ravel()*1.5
        ext=span.reshape(-1,2)[:,::-1].ravel()*.5
        z=np.zeros_like(span)
        par=np.stack([span,ext,z,z,z+19,np.tile([-34,34],len(z)//2),z],axis=1).astype('f')
        if reverse:par[:,5]*=-1
        a,l=fit(f,par,False)
        b,u=fit(f,par,True)
        records.append(np.column_stack([a,b,l,u,l-u]).reshape(-1,4,17))
    return np.concatenate(records)

def main():
    old=np.load(BASE/'final.npz')
    q=np.load(I/'poses.npz')['poses']
    valid=POOL[(q[POOL,6]<7.2)&~old['flags'][POOL].any(1)]
    ids=valid[:]
    # Use exactly the same scale as the initial coarse scan, this time from
    # the highest resolution observation and a more selective background mask.
    images=[read(i) for i in ids]
    pitch=204
    grid=np.zeros((((len(valid)+15)//16)*pitch,16*pitch),'uint8')
    y,x=np.divmod(np.arange(len(ids)),16)
    centers=np.stack([x*pitch+pitch//2,y*pitch+pitch//2],1)
    for im,(x,y) in zip(images,centers):
        grid[y-85:y+85,x-85:x+85]=cv.resize(mask(im),(170,170),interpolation=cv.INTER_NEAREST)
    save(RUN/'local_masks.png',grid)
    poses=scan(grid,centers)
    poses[:,:2]=(poses[:,:2]-centers)*256/170
    poses[:,2]=(poses[:,2]+np.pi/2)%np.pi-np.pi/2
    proposed=np.stack([warp(a,b) for a,b in zip(images,poses)])
    old=measure(images,q[ids,3:5])
    new=measure(proposed,poses[:,3:5])
    gain=(np.minimum(old[:,:,14],old[:,:,15]+.21)-np.minimum(new[:,:,14],new[:,:,15]+.21)).mean(1)
    keep=(gain>.077)&(poses[:,6]>4.1)&(np.linalg.norm(poses[:,:2],axis=1)<30)
    selected=ids[keep]
    print('tested',len(valid),'adopted',keep.sum(),'turns',sum(keep&(abs(poses[:,2])>.1)),flush=True)
    print('residual drop',np.round(np.percentile(gain,[5,50,75,90,95,99]),3))
    np.savez(RUN/'realigned.npz',ids=selected,transform=poses[keep],profiles=new[keep],images=proposed[keep])
    samples=np.argsort(-gain*keep)[:min(30,int(sum(keep)))]
    if len(samples):
        pairs=[np.hstack([images[j],proposed[j]]) for j in samples]
        while len(pairs)%4:pairs.append(np.zeros_like(pairs[0]))
        save(RUN/'pose_pairs.jpg',sheet(pairs,4),.51)
if __name__=='__main__':main()
