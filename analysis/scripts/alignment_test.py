"""Measure residual and deformation after the joint assignment."""
from alignment_mesh import *

def limits(nodes):
    n=(nodes.shape[0]-1)//Y
    u=np.diff(nodes,axis=1)*n
    v=np.diff(nodes,axis=0)*n
    u[:,:,0]+=1;v[:,:,1]+=1
    def det(a,b):return a[:,:,0]*b[:,:,1]-a[:,:,1]*b[:,:,0]
    d=np.concatenate([det(a,b) for a in (u[:-1],u[1:]) for b in (v[:,:-1],v[:,1:])])
    return dict(minimum=float(d.min()),maximum=float(d.max()),percentile=np.percentile(d,[1,50,99]),
                rms=float(np.sqrt((nodes**2).mean())),maximumDisplacement=float(abs(nodes).max()))

if __name__=='__main__':
    orig=assemble(np.load(OUT/'assigned.npy'),K)
    balanced=np.load(OUT/'balanced.npy')
    stats={}
    for i,(sub,limit,w,strain,level) in enumerate([
        (2,.12,.009,0.,1.),(2,.115,.006,3.,1.),(2,.115,.005,6.,.55),
        (2,.115,.005,7.,0.),(2,.103,.004,10.,.65),(2,.093,.003,12.,.8)]):
        pic=cv.addWeighted(orig,1-level,balanced,level,0)
        nodes,q=fit(pic,sub,limit,w,strain=strain)
        info=limits(nodes)
        print('det',np.round([info['minimum'],*info['percentile'],info['maximum']],3),flush=True)
        stats[str(i)]=dict(determinant=info,results=metrics(q),options=[sub,limit,w,strain,level])
        np.save(OUT/f'option_{i}.npy',nodes)
        save(OUT/f'option_{i}.jpg',q)
    dump(OUT/'fit_summary.json',stats)
