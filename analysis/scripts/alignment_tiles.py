"""Render real crop candidates without changing the site's current assets."""
from alignment_cost import *
from ornament_export import joint
from publish import make_sprite,shared,contour
from concurrent.futures import ThreadPoolExecutor

def geometry(b):
    flags=OLD['flags']
    raw,photos,lock,display,uncertain=joint(b,flags,OUT)
    par=np.where(flags[:,:,None],raw[:,:,7:14],raw[:,:,:7])
    board=b.reshape(Y,X)
    params,flat,_=shared(par,flags,board)
    tab=shared(display,flags,board)[2]
    tab[:,19,1]=lock
    tab[:,20,3]=lock*np.float32([1,1,1,-1,1,-1,-1])
    return photos,params,flat,tab,uncertain

def create(b):
    photos,params,flat,tab,_=geometry(b)
    atlas=np.zeros((Y*T,X*T,4),'uint8')
    def one(c):
        y,x=divmod(int(c),X)
        i,k=divmod(int(b[c]),4)
        a=make_sprite(i,k,params[y,x],flat[y,x],tab[y,x],photos.get(i),True)
        atlas[y*T:(y+1)*T,x*T:(x+1)*T]=a
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(one,CELL))
    return atlas

if __name__=='__main__':
    cv.setNumThreads(1)
    t=np.load(OUT/'positions.npz')['board'].ravel()
    atlas=create(t)
    pic=assemble(atlas,K)
    diagnostics(pic,'assigned')
    np.save(OUT/'assigned.npy',atlas)
