"""Snapshot the input and decompose error using the frozen board registration."""
from ornament import (I, R, WEB, WORK, np, cv, X, Y, N, get_atlas, assemble, dump, save,
                      RIM, TOP, BOTTOM, BAND, CENTRE, CELL, COL, ROW, VISIT, RIGHT, sequence, CW, CH, T)
from overall import extended_reference, reference, evaluate, K
from zipfile import ZipFile
import json, shutil, sys

OUT=I/'alignment'
OUT.mkdir(exist_ok=True)
ARCHIVE=R/'before_alignment'
if 'resnapshot' in sys.argv or (OUT/'baseline').exists():ARCHIVE=OUT/'baseline'
ALL=np.ones(N,bool)

def archive():
    ARCHIVE.mkdir(exist_ok=True)
    for path in [R/f for f in ('final.npz','assembly.jpg','assembly.json','overall.json','ornament.json',
                            'verified.json','checks.npz','alternatives.json','steps.csv','kover-pages.zip')]+[
                            I/'combined_cost.npy',I/'overall_masks.npz',I/'right'/'lattice.npy']:
        if 'resnapshot' in sys.argv or not (ARCHIVE/path.name).exists():
            shutil.copyfile(path,ARCHIVE/path.name)
    a=extended_reference()
    direct=reference()
    frozen=ARCHIVE/'targets.npz'
    if 'resnapshot' in sys.argv or not frozen.exists():
        np.savez_compressed(frozen,ref=a[0],valid=a[1],direct=direct[0],visible=direct[1])

if __name__=='__main__':archive()
FROZEN=dict(np.load(ARCHIVE/'targets.npz'))
OLD=dict(np.load(ARCHIVE/'final.npz'))
INITIAL=OLD['board'].ravel()
GRADE=OLD['quality'].ravel()

def atlas0():
    with ZipFile(ARCHIVE/'kover-pages.zip') as z:
        return cv.imdecode(np.frombuffer(z.read('docs/assets/pieces.webp'),'uint8'),cv.IMREAD_UNCHANGED)

def smooth(pic,scale=K):
    return cv.GaussianBlur(cv.cvtColor(pic,cv.COLOR_BGR2GRAY).astype('f'),(0,0),scale*.12)

def metrics(pic):
    return {k:evaluate(pic,FROZEN[t],FROZEN[m],ALL)
            for k,t,m in [('direct','direct','visible'),('expanded','ref','valid')]}

def expand(mask):
    return np.repeat(np.repeat(mask.reshape(Y,X),K,0),K,1)

def diagnostics(pic,name):
    dst=FROZEN['ref']
    mask=FROZEN['valid']
    r=smooth(dst);p=smooth(pic)
    bias=r[mask].mean()-p[mask].mean()
    both=[p,r]
    error=((p-p[mask].mean())/p[mask].std()-(r-r[mask].mean())/r[mask].std())**2*mask
    print(name,metrics(pic),'std and mean',[(round(float(x[mask].std()),2),round(float(x[mask].mean()),2)) for x in both])
    groups={'upper':TOP,'lower':BOTTOM,'frame':BAND,'middle':~(RIM|BAND|TOP|BOTTOM),
          'left':~RIGHT,'right':RIGHT,'weak':GRADE==0,'fair':GRADE==1,'strong':GRADE==2}
    stats={}
    for key,loc in groups.items():
        v=mask&expand(loc)
        stats[key]=dict(correlation=round(float(np.corrcoef(r[v],p[v])[0,1]),4),
          fraction=round(float(v.sum()/mask.sum()),4),errorShare=round(float(error[v].sum()/error.sum()),4))
        print(key,*stats[key].values())
    # Estimate how much mismatch is due to global ink/exposure differences.
    q=cv.GaussianBlur(pic.astype('f'),(0,0),K*.12)
    design=np.column_stack((q[mask],np.ones(mask.sum())))
    coef=np.linalg.lstsq(design,r[mask],rcond=None)[0]
    print('BGR to Y',np.round(coef,4),'global calibration',np.corrcoef(design@coef,r[mask])[0,1])
    loss=error.reshape(Y,K,X,K).mean((1,3))
    dump(OUT/(name+'.json'),dict(metrics=metrics(pic),areas=stats,cellLoss=loss))
    save(OUT/(name+'.jpg'),pic)
    save(OUT/(name+'_loss.png'),cv.applyColorMap(cv.resize(np.clip(loss*225,0,255).astype('uint8'),(X*22,Y*22),interpolation=cv.INTER_NEAREST),cv.COLORMAP_INFERNO))
if __name__=='__main__':
    pic=assemble(atlas0(),K)
    m=metrics(pic)
    saved=json.loads((ARCHIVE/'overall.json').read_text())
    assert m['expanded']==saved['withSymmetry']['after'] and m['direct']==saved['after']
    diagnostics(pic,'initial')
