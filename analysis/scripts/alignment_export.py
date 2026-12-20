"""Use the new assignment for the step guide and preserve the photographed outlines."""
from alignment_solve import *
from ornament_export import joint
from solve import boundary
from print_fit import SIDES
from publish import export

def tables():
    chosen=np.load(OUT/'positions.npz')
    b=chosen['board'].ravel()
    trials=chosen['trials'].reshape(-1,Y,X)
    board=b.reshape(Y,X)
    flat=boundary(board,SIDES)
    assert np.array_equal(flat,OLD['flags'])
    assert np.all(b[~MOBILE]==INITIAL[~MOBILE])
    assert all(np.array_equal(np.sort(z.ravel()//4),CELL) for z in [board,*trials])
    e=measures()
    d=joint_distance()
    candidate=np.load(OUT/'objective.npy')+WEIGHTS[0][3]*neighbors(board,d)
    selected=candidate[b,CELL].copy()
    candidate[b,CELL]=100.
    gap=candidate.min(0)-selected
    candidate[b,CELL]=selected
    base=np.load(ARCHIVE/'combined_cost.npy')
    # Keep the original alternatives for the fixed irregular joint and rim.
    base[:,MOBILE]=candidate[:,MOBILE]
    np.save(I/'combined_cost.npy',base)
    a=e['a'][b,CELL]
    alt=e['b'][b,CELL]
    sim=e['sim'][b,CELL]
    sift=e['sift'][b,CELL]
    advantage=sim-e['threshold']
    photo=e['fineShift'][b,CELL]
    agreement=(trials.reshape(-1,N)==b).mean(0)
    seam=np.nanmean(scores(board,d),axis=2).ravel()
    checked={k:v.copy() for k,v in OLD.items() if v.shape==(N,)}
    for key,v in dict(gap=gap,meanSeam=seam,agreement=agreement,sift=sift,visible=e['visible'],
                      photo=photo,correlation=sim,advantage=advantage,secondMatch=alt).items():
        checked[key][MOBILE]=v[MOBILE]
    # These grades are assigned before registration. Visual fit is not
    # evidence for the physical location of a piece.
    strong=(agreement>=.8)&(gap>.035)&(seam<1.72)&(e['visible']>.76)&(photo<.165)
    strong&=((sift>.51)&(sim>.5))|((np.minimum(a,alt)>.63)&(sim>.70)&(advantage>.02))
    fair=(agreement>=.6)&(gap>-.09)&(seam<1.8)&(sim>.54)&(photo<.205)
    q=GRADE.copy()
    q[MOBILE]=np.where(strong,2,fair.astype(int))[MOBILE]
    # Do not promote unchanged pieces only because the search protected them.
    same=b==INITIAL
    q[same]=np.minimum(q[same],GRADE[same])
    profiles,photos,lock,display,disputed=joint(b,flat,OUT)
    q[disputed]=0
    np.savez(R/'checks.npz',**checked)
    np.savez(R/'final.npz',board=board,trials=trials,flags=flat,quality=q.reshape(Y,X),
             adjust=True,ornament=True,aligned=True,**checked)
    info=dict(np.load(WORK/'registered.npz'))
    selected=json.loads((OUT/'rendered.json').read_text())['selected']
    path=OUT/f'pieces_{selected}.webp'
    export(board,flat,q.reshape(Y,X),'guided',profiles=profiles,photos=photos,locked_seam=lock,
           registration=info,display_cuts=display,rendered=path)
    shutil.copyfile(R/'assembly.jpg',R/'final.jpg')
    print('moved',sum(b//4!=INITIAL//4),'turned only',sum((b//4==INITIAL//4)&~same))
if __name__=='__main__':tables()
