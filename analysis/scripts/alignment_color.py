"""One exposure correction per table photograph, plus a common red ink calibration.
No position, edge, motif or local reference value is used to change a pixel.
"""
from alignment_base import *

def percentiles(colors):
    b,g,r=colors.astype('f').T
    y=.114*b+.587*g+.299*r
    return np.r_[np.percentile(y,[5,95]),np.percentile(r-g,94)]

def fit_camera(atlas,board):
    # Compute the ink range from the complete photographed pieces, including
    # tabs, before mapping into any target coordinate system.
    images=np.load(WORK/'registered.npz')['source'][board//4]
    pools=[]
    for c in CELL:
        x,y=COL[c]*T,ROW[c]*T
        tile=atlas[y:y+T:3,x:x+T:3]
        pools.append(tile[tile[:,:,3]>230,:3])
    common=percentiles(np.concatenate(pools))
    ref=FROZEN['ref'][FROZEN['valid']]
    goal=percentiles(ref)
    cal={}
    for n in np.unique(images):
        ids=CELL[images==n]
        local=percentiles(np.concatenate([pools[i] for i in ids]))
        # Shrink towards the overall exposure for rarely used cameras.
        local=common+(local-common)*len(ids)/(len(ids)+35)
        scale=np.clip((goal[1]-goal[0])/(local[1]-local[0]),.96,1.17)
        offset=np.clip(goal[0]-scale*local[0],-9.,9.)
        red=np.clip(goal[2]/(common[2]*scale)-1,0,.32)
        cal[int(n)]=[float(scale),float(offset),float(red)]
    dump(OUT/'cameras.json',dict(source=common,reference=goal,cameras=cal))
    return cal

def apply_camera(tile,values):
    factor,offset,red=values
    rgb=tile[:,:,:3].astype('f')*factor+offset
    b,g,r=cv.split(rgb)
    # Only boost red chroma, leaving the beige and gold inks alone.
    rgb[:,:,2]+=red*np.maximum(r-np.maximum(g,b)-14,0)
    tile[:,:,:3]=np.clip(np.rint(rgb),0,255).astype('uint8')
    return tile

def calibrate(atlas,board,cal):
    sources=np.load(WORK/'registered.npz')['source'][board//4]
    for c in CELL:
        x,y=COL[c]*T,ROW[c]*T
        apply_camera(atlas[y:y+T,x:x+T],cal[int(sources[c])])
    return atlas
if __name__=='__main__':
    atlas=np.load(OUT/'assigned.npy')
    board=np.load(OUT/'positions.npz')['board'].ravel()
    values=fit_camera(atlas,board)
    pic=assemble(calibrate(atlas,board,values),K)
    diagnostics(pic,'balanced')
    np.save(OUT/'balanced.npy',pic)
