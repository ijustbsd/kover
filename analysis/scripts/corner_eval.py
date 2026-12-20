"""Refit the shared registration to the new cuts with motion capped at 0.1 cell."""
from corner_render import *
from alignment_render import apply_to_tiles
from alignment_test import limits

def compare(b,n):
    atlas,conflict=recreate(b)
    raw=assemble(atlas,K)
    print('before fitting',scorepic(raw),flush=True)
    nodes,pic=fit(raw,2,.10,.0011,strain=10.,steps=48)
    result=apply_to_tiles(atlas,nodes)
    image=assemble(result,None)
    report(image,'candidate'+str(n))
    print('geometry',limits(nodes),'conflicts',CELL[TR&conflict],flush=True)
    np.save(HERE/f'nodes{n}.npy',nodes)
    save(HERE/f'full{n}.jpg',image,.44)
    return scorepic(cv.resize(image,(X*K,Y*K),interpolation=cv.INTER_AREA))

if __name__=='__main__':
    cv.setNumThreads(1)
    report(assemble(oldatlas(),None),'published')
    b=np.load(HERE/'refined.npy')
    for label in sys.argv[1:] or range(len(b)):
        if str(label).startswith('local'):
            compare(np.load(HERE/'local.npy')[int(label[5:])],label)
        else:compare(b[int(label)],label)
