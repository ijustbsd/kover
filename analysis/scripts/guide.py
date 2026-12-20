"""Save possible alternatives for manual checks and a human-readable step list."""
from common import *
import csv

def build():
    record=np.load(R/'final.npz')
    b=record['board'].ravel()
    data=json.loads((R/'assembly.json').read_text())
    N=len(b)
    order=np.array([x+y*data['cols'] for _,x,y,*_ in data['pieces']])
    assert np.array_equal(np.sort(order),np.arange(N))
    assert np.array_equal(np.sort(b//4),np.arange(N))
    assert [row[0] for row in data['pieces']]==list(b[order]//4)
    steps=np.argsort(order)
    loc=np.argsort(b//4)
    flags=record['flags']
    cost=np.load(I/'combined_cost.npy')
    methods=np.array(record['trials']).reshape(-1,N)
    # Include only pieces with the identical free edge(s) after rotation.
    perimeter=np.stack([np.roll(flags,-k,axis=1) for k in range(4)],axis=1).reshape(-1,4)
    signature=perimeter@(1<<np.arange(4))
    options=[]
    with (R/'steps.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['Шаг','Ряд','Столбец','ID детали','X на фото, доля ширины','Y на фото, доля высоты','Поворот по часовой стрелке, градусы','Оценка','Шаги с альтернативами','Как проверить'])
        for n,cell in enumerate(order):
            i,x,y,u,v,angle,quality=data['pieces'][n]
            freq=np.bincount(methods[:,cell],minlength=4*N)/len(methods)
            objective=cost[:,cell]-.12*freq
            selected=b[cell]
            current=[]
            if quality<2:
                for t in np.argsort(objective):
                    if cost[t,cell]>20:break
                    idx=t//4
                    if idx==i or signature[t]!=signature[selected]:continue
                    j=loc[idx]
                    seq=int(steps[j])
                    if any(a[0]==seq for a in current):continue
                    # Don't suggest dislodging a strongly supported neighbour.
                    if data['pieces'][seq][-1]==2:continue
                    current.append([seq,int((b[j]-t)%4)])
                    if len(current)==2:break
            options.append(current)
            w.writerow([n+1,y+1,x+1,i,u,v,round((-angle*180/np.pi)%360,1),['Предположение','Проверить','Хорошее совпадение'][quality],', '.join(str(a[0]+1) for a in current), data.get('warnings',{}).get(str(cell),'')])
    dump(R/'alternatives.json',options)
    (WEB/'options.js').write_text('window.OPTIONS='+json.dumps(options,separators=(',',':'))+';\n')
    print('options',np.bincount([len(o) for o in options]))
if __name__=='__main__':build()
