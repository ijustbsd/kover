"""Exercise the static site in headless Chrome, including the mobile layout."""
from playwright.sync_api import sync_playwright
from pathlib import Path
import numpy as np
import sys
root=Path(__file__).resolve().parents[2]
out=root/'analysis'/'results'
chrome='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
def check(page,width,height,tag):
    problems=[]
    def issue(err):
        print('page error',err,flush=True)
        problems.append(str(err))
    page.on('pageerror',issue)
    page.on('console',lambda msg:problems.append(msg.text) if msg.type=='error' else None)
    page.set_viewport_size(dict(width=width,height=height))
    page.goto((root/'docs'/'index.html').as_uri())
    page.wait_for_function("document.getElementById('loading').hidden")
    def snap(name):
        page.wait_for_timeout(240)
        page.screenshot(path=str(out/(tag+'-'+name+'.png')))
    def step(n):
        page.locator('#seek').evaluate("(el,n)=>{el.value=n;el.dispatchEvent(new Event('input'))}",n)
    def count():
        return int(page.locator('#count').inner_text().replace(' ',''))
    snap('initial')
    page.click('#photo')
    page.wait_for_function('window.OUTLINES && tabletop.naturalWidth>0')
    assert page.evaluate("focusPiece===0")
    page.click('#variant')
    assert page.evaluate('focusPiece!==selected && option===1')
    snap('alternative')
    page.keyboard.press('Escape')
    page.click('main [data-zoom="1.5"]')
    assert page.evaluate('field.z>1')
    page.click('main [data-zoom="0"]')
    assert page.evaluate('field.z===1')
    page.click('#step')
    def wait(n):
        try:
            page.wait_for_function("n=>placed===n && !motion",arg=n,timeout=7000)
        except Exception:
            print(page.evaluate('()=>({placed,ready,motion,frame})'))
            raise
    wait(1)
    page.click('#back');wait(0)
    step(412)
    snap('half')
    page.click('#photo')
    page.wait_for_function("window.OUTLINES && tabletop.naturalWidth>0")
    snap('photo')
    page.click('[data-zoom="find"]')
    snap('zoom')
    page.click('#place');wait(413)
    assert '414' in page.inner_text('#current')
    page.keyboard.press('Escape')
    page.select_option('#speed',label='10×')
    page.click('#auto');page.wait_for_function("placed>=416")
    page.click('#auto')
    stopped=count()
    assert stopped>413
    page.wait_for_timeout(500)
    assert count()==stopped
    page.click('#auto');page.wait_for_function('n=>placed>n',arg=stopped)
    assert count()>stopped
    page.click('#reset')
    assert count()==0
    if tag=='desktop':
        # Exercise all transitions in the actual viewer without depending on wall time.
        page.evaluate("""()=>{
            const saved=window.requestAnimationFrame;
            let call;
            window.requestAnimationFrame=fn=>{call=fn;return 1;};
            try {
              auto();
              for(let i=0;i<1000;i++){
                if(!motion || motion.n!==i)throw Error('state '+i);
                call(lastTime+110);
                if(placed!==i+1)throw Error('counter '+i);
              }
              if(playing||motion||placed!==1000)throw Error('completion');
            } finally {
              window.requestAnimationFrame=saved; seek(0);
            }
        }""")
    # The map marker must follow the photographed piece after a change of cell.
    with np.load(root/'analysis/intermediate/ornament/registered.npz') as registration:
        xy=registration['xy']
    landmarks={(39,0):464,(38,1):93}
    for x,y in [(20,7),(19,18),(36,12),(39,0),(38,1),(37,1),(38,2)]:
        idx=page.evaluate('([x,y])=>pieces.findIndex(p=>p[1]===x && p[2]===y)',[x,y])
        assert idx>=0
        step(idx)
        page.click('#photo')
        assert page.evaluate('n=>focusPiece===n && selected===n && OUTLINES[n].length>0',idx)
        assert page.inner_text('#target')==f'Ряд {y+1} сверху, {x+1} слева'
        piece=page.evaluate('pieces[focusPiece][0]')
        if (x,y) in landmarks:
            assert piece==landmarks[x,y]
        if (x,y) in [(38,1),(37,1),(38,2)]:
            warning=page.evaluate('([x,y])=>PUZZLE.warnings[y*cols+x]',[x,y])
            assert warning and page.inner_text('#check')==warning
        page.click('[data-zoom="find"]')
        assert page.evaluate("""([u,v])=>{
            const {x,y,w,h,px,py}=fitTable(photoView);
            return photoView.z>1 && Math.abs((px-x)/w-u)<1e-6 && Math.abs((py-y)/h-v)<1e-6;
        }""",xy[piece].tolist())
        if y==7:snap('ornament')
        if (x,y)==(39,0):snap('corner')
        if (x,y)==(38,1):
            snap('bend')
            if page.is_visible('#variant'):
                page.click('#variant')
                assert page.inner_text('#check').startswith('Альтернатива со шага ')
                for _ in range(page.evaluate('OPTIONS[selected].length')):
                    page.click('#variant')
                assert page.inner_text('#check')==warning
        page.keyboard.press('Escape')
    # Probe the corrected half of the medallion in the real table viewer.
    centre=page.evaluate("pieces.findIndex(p=>p[1]===23 && p[2]===12)")
    assert 0<=centre<999
    step(centre)
    page.click('#photo')
    assert page.evaluate("n=>focusPiece===n && selected===n && OUTLINES[n].length>0",centre)
    assert page.inner_text('#target')=='Ряд 13 сверху, 24 слева'
    page.click('[data-zoom="find"]')
    snap('centre')
    page.click('#place')
    wait(centre+1)
    assert page.evaluate("n=>focusPiece===n+1",centre)
    page.keyboard.press('Escape')
    step(997)
    page.click('#auto')
    page.wait_for_function("document.getElementById('step').disabled",timeout=8000)
    assert count()==1000
    page.wait_for_timeout(2700)
    snap('end')
    page.click('#reset')
    assert count()==0
    print(tag,'errors',problems,'control positions',page.locator('footer button').evaluate_all('els=>els.map(e=>[e.id,e.offsetLeft,e.offsetTop,e.offsetWidth])'),flush=True)
    assert not problems
if __name__=='__main__':
    with sync_playwright() as p:
        b=p.chromium.launch(executable_path=chrome,headless=True)
        for dims in [(1360,860,'desktop'),(390,844,'mobile')]:
            pg=b.new_page()
            check(pg,*dims)
            pg.close()
        pg=b.new_page(viewport={'width':844,'height':390})
        pg.goto((root/'docs'/'index.html').as_uri())
        pg.wait_for_function('ready')
        pg.click('#photo')
        pg.wait_for_function('window.OUTLINES && tabletop.naturalWidth>0')
        pg.screenshot(path=str(out/'landscape.png'))
        assert pg.evaluate("document.querySelector('.dialogBody').scrollWidth<=innerWidth")
        b.close()
