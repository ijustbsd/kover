"""Reproduce the changes in visual similarity while keeping the reference fixed."""
from alignment_base import *
from alignment_color import calibrate
from ornament_report import font
from PIL import Image, ImageDraw


def montage(pictures, stages):
    w, margin = 590, 22
    h = round(w * Y * CH / (X * CW))
    detail = round(w * 13 * CH / (16 * CW))
    canvas = Image.new('RGB', (3*w+4*margin, 140+h+detail+margin), '#f8f5ee')
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 99+h), 'Медальон крупным планом', font=font(21), fill='#413735')
    for j, (key, title) in enumerate([('before','До'), ('reassigned','После перестановок'),
                                       ('published','После выравнивания')]):
        x = margin + j*(w+margin)
        score = stages[key]['expanded']['luminanceCorrelation']
        draw.text((x, 15), title, font=font(27), fill='#812731')
        draw.text((x, 49), f'Сходство с учётом симметрии  {score:.4f}'.replace('.',','),
                  font=font(18), fill='#413735')
        pic = pictures[key]
        for patch, y, height in [(pic,80,h), (pic[6*K:19*K,12*K:28*K],140+h,detail)]:
            image = Image.fromarray(cv.cvtColor(patch, cv.COLOR_BGR2RGB))
            canvas.paste(image.resize((w,height), Image.Resampling.LANCZOS),(x,y))
    canvas.save(R/'alignment.jpg',quality=96,subsampling=0)


def main():
    data = np.load(R/'final.npz')
    folder = R
    fetch = lambda: get_atlas(False)
    if bool(data.get('corner',False)):
        from corner import PREV,oldatlas
        folder,fetch = PREV,oldatlas
        data = np.load(folder/'final.npz')
    b = data['board'].ravel()
    assert data['aligned'] and np.array_equal(b, np.load(OUT/'positions.npz')['board'].ravel())
    assert np.array_equal(np.sort(b//4),CELL)
    rendered = json.loads((OUT/'rendered.json').read_text())
    trial = rendered['trials'][rendered['selected']]
    level = trial['exposureMix']
    cal = json.loads((OUT/'cameras.json').read_text())['cameras']
    atlas = np.load(OUT/'assigned.npy',mmap_mode='r')
    adjusted = calibrate(atlas.copy(),b,{int(k):v for k,v in cal.items()})
    pictures = dict(before=assemble(atlas0(),K), reassigned=assemble(atlas,K),
                    exposure=assemble(cv.addWeighted(atlas,1-level,adjusted,level,0),K),
                    published=assemble(fetch(),K))
    stages = {key:metrics(pic) for key,pic in pictures.items()}
    totals = json.loads((folder/'overall.json').read_text())
    for key,name in [('before','before'),('published','after')]:
        assert stages[key]['direct']==totals[name]
        assert stages[key]['expanded']==totals['withSymmetry'][name]
    assert stages['published']==trial['measurements']
    regions = {region:{key:evaluate(pic,FROZEN['ref'],FROZEN['valid'],mask)
                       for key,pic in pictures.items()}
               for region,mask in [('upperMedallion',TOP),('lowerMedallion',BOTTOM),
                                   ('frame',BAND),('left',~RIGHT),('right',RIGHT)]}
    summary = dict(moved=int(np.sum(b//4!=INITIAL//4)),
                   rotatedInPlace=int(np.sum((b//4==INITIAL//4)&(b!=INITIAL))),
                   tentative=int((data['quality']==0).sum()), stages=stages, regions=regions,
                   exposureMix=level, geometry=trial['geometry'], fittedOnReference=True)
    dump(R/'alignment.json',summary)
    montage(pictures,stages)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    main()
