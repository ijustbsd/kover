"""Apply the same board-coordinate calibration to each transparent crop in isolation.
The box has no role in resampling: all pixels are read from the assigned photos.
"""
from alignment_base import *
from alignment_color import calibrate
from alignment_test import limits
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

PITCH=180
def coords(c,unit,sub,n):
    u=(np.arange(PITCH,dtype='f')-(PITCH-1)/2)/unit
    v=np.clip((u+c+.5)*sub,0,n*sub)
    j=np.minimum(v.astype('i'),n*sub-1)
    return u*unit+(T-1)/2,j,(v-j).astype('f')

def apply_to_tiles(source,nodes):
    sub=(nodes.shape[0]-1)//Y
    assert nodes.shape==(Y*sub+1,X*sub+1,2)
    assert abs(nodes).max()<=.13
    assert limits(nodes)['minimum']>.30
    # Extra transparent padding allows shared boundaries to move beyond the
    # old 160px sprite bounds. The target grid pitch stays 88 by 98 pixels.
    out=np.zeros((Y*PITCH,X*PITCH,4),'uint8')
    nodes=nodes.astype('f')
    def process(c):
        x,y=COL[c],ROW[c]
        px,ix,u=coords(x,CW,sub,X)
        py,iy,v=coords(y,CH,sub,Y)
        row=nodes[:,ix,:]*(1-u[None,:,None])+nodes[:,ix+1,:]*u[None,:,None]
        d=row[iy]*(1-v[:,None,None])+row[iy+1]*v[:,None,None]
        mx=px[None,:]+d[:,:,0]*CW
        my=py[:,None]+d[:,:,1]*CH
        tile=source[y*T:(y+1)*T,x*T:(x+1)*T].astype('f')
        tile[:,:,:3]*=tile[:,:,3:4]/255
        mapped=cv.remap(tile,mx,my,cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT)
        mapped[:,:,:3]*=255/np.maximum(mapped[:,:,3:4],1.)
        assert mapped[[0,-1],:,3].max()==0 and mapped[:,[0,-1],3].max()==0
        out[y*PITCH:(y+1)*PITCH,x*PITCH:(x+1)*PITCH]=np.clip(np.rint(mapped),0,255)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(process,CELL))
    return out

def encode(atlas,path):
    Image.fromarray(cv.cvtColor(atlas,cv.COLOR_BGRA2RGBA)).save(path,quality=91,method=4)
    decoded=cv.imread(str(path),cv.IMREAD_UNCHANGED)
    assert decoded.shape==atlas.shape and np.array_equal(decoded[:,:,3],atlas[:,:,3])
    return decoded

def run():
    cv.setNumThreads(1)
    board=np.load(OUT/'positions.npz')['board'].ravel()
    alpha=np.load(OUT/'assigned.npy')
    summary=json.loads((OUT/'fit_summary.json').read_text())
    cameras=json.loads((OUT/'cameras.json').read_text())['cameras']
    balanced=calibrate(alpha.copy(),board,{int(k):value for k,value in cameras.items()})
    scores={}
    selected=None
    for n in ['5','4','2','1']:
        level=summary[n]['options'][-1]
        nodes=np.load(OUT/f'option_{n}.npy')
        raw=cv.addWeighted(alpha,1-level,balanced,level,0)
        output=apply_to_tiles(raw,nodes)
        path=OUT/f'pieces_{n}.webp'
        actual=encode(output,path)
        pic=assemble(actual,K)
        val=metrics(pic)
        save(OUT/f'encoded_{n}.jpg',pic)
        scores[n]=dict(measurements=val,exposureMix=level,geometry=limits(nodes),fileSize=path.stat().st_size)
        print(n,val,'max shift',abs(nodes).max(),path.stat().st_size,flush=True)
        if min(v['luminanceCorrelation'] for v in val.values())>=.9:
            selected=n
            break
    assert selected is not None, 'The encoded version needs further registration'
    np.save(OUT/'nodes.npy',np.load(OUT/f'option_{selected}.npy'))
    dump(OUT/'rendered.json',dict(selected=selected,trials=scores))
if __name__=='__main__':run()
