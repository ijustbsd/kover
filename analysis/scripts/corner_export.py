"""Export one physical piece per location and flag suspect neighbouring cuts."""
from corner_eval import *
from publish import export

SELECTED=3
# The selected refinement restores the black flower without moving a
# second rosette at the bottom or changing the central medallion.
LOCAL=0

def cut_warnings(params,check_pairs):
    sides=params.reshape(N,4,7)[:,:,5]
    warnings={}
    for s,d,first,second in [(1,1,'справа','слева'),(2,X,'снизу','сверху')]:
        c=CELL[~SIDES[:,s]]
        same=np.sign(sides[c,s])==np.sign(sides[c+d,(s+2)%4])
        for a in sorted(set(c[same])|{u for u,v in check_pairs if v-u==d}):
            warnings.setdefault(int(a),[]).append(first)
            warnings.setdefault(int(a+d),[]).append(second)
    def prompt(v):
        if len(v)==1:return 'Проверьте стык '+v[0]+'.'
        return 'Проверьте стыки '+', '.join(v[:-1])+' и '+v[-1]+'.'
    messages={str(c):prompt(v) for c,v in warnings.items()}
    messages[str(ANCHOR)]='Проверьте прямой край снизу.'
    return messages

def run():
    cv.setNumThreads(1)
    trials=np.load(HERE/'refined.npy')
    t=np.load(HERE/'local.npy')[LOCAL]
    assert np.array_equal(np.sort(t//4),CELL)
    assert np.array_equal(boundary(t.reshape(Y,X),SIDES),FL)
    assert np.array_equal(t[RIM],trials[SELECTED,RIM])
    b=t.reshape(Y,X)
    for a in trials:
        assert np.array_equal(np.sort(a//4),CELL)
        assert np.array_equal(boundary(a.reshape(Y,X),SIDES),FL)
    assert all(t[c]==4*i+k for c,(i,k) in END.items())
    check_pairs=set()
    raw,images,p,flags,tab,problem=collect(t,check_pairs)
    warnings=cut_warnings(p,check_pairs)
    for c in warnings:problem[int(c)]=True
    atlas,_=recreate(t)
    nodes=np.load(HERE/f'nodeslocal{LOCAL}.npy')
    assert abs(nodes).max()<=.1 and limits(nodes)['minimum']>.30
    rendered=HERE/'pieces.webp'
    decoded=encode(apply_to_tiles(atlas,nodes),rendered)
    pic=assemble(decoded,K)
    print('Encoded',metrics(pic),scorepic(pic),flush=True)
    change=t!=B0
    q=Q0.copy()
    q[change|problem|RIM]=0
    cost=np.load(PREV/'combined_cost.npy')
    base=np.load(HERE/f'cost{SELECTED}.npy')
    cost[:,change|RIM]=base[:,change|RIM]
    # At a corner only the three remaining pieces with two straight
    # sides can be considered, each in exactly one orientation.
    for c in END:
        cost[:,c]=100
        for i in CORNERS:
            for k in range(4):
                if np.array_equal(np.roll(FL[i],-k),SIDES[c]):cost[4*i+k,c]=1.
    cost[t,CELL]=np.minimum(cost[t,CELL],0)
    np.save(I/'combined_cost.npy',cost)
    checks=dict(agreement=(trials==t).mean(0),conflicting=problem,changed=change)
    np.savez(R/'checks.npz',**checks)
    np.savez(R/'final.npz',board=b,flags=FL,quality=q.reshape(Y,X),trials=trials.reshape(-1,Y,X),
             adjust=True,ornament=True,aligned=True,corner=True,**checks)
    export(b,FL,q.reshape(Y,X),'guided',profiles=raw,photos=images,
           registration=dict(np.load(WORK/'registered.npz')),rendered=rendered)
    shutil.copyfile(R/'assembly.jpg',R/'final.jpg')
    data=json.loads((R/'assembly.json').read_text())
    data['warnings']=warnings
    old=json.loads((PREV/'assembly.json').read_text())
    assert {p[0]:p[3:5] for p in data['pieces']}=={p[0]:p[3:5] for p in old['pieces']}
    dump(R/'assembly.json',data)
    (WEB/'puzzle.js').write_text('window.PUZZLE='+json.dumps(data,separators=(',',':'))+';\n')
    print('corner checks',[(i+1,p[0],warnings[str(c)]) for i,p in enumerate(data['pieces'])
                            if (c:=p[2]*X+p[1]) in CELL[TR] and str(c) in warnings])
    dump(HERE/'export.json',dict(selected=SELECTED,local=LOCAL,geometry=limits(nodes),metrics=metrics(pic),
         warnings=warnings,changed=CELL[change],unresolved=CELL[problem]))
if __name__=='__main__':run()
