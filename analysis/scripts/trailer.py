"""Build a 10 s animated README cover and the sound-on H.264 trailer.

Run with analysis/.venv/bin/python analysis/scripts/trailer.py from the repo.
Requires Chrome, FFmpeg with libx264, img2webp, and analysis/requirements.txt.
Use 'proof' for a storyboard, 'frames' to render only, 'encode' for a recut
from existing frames, or 'cover' to optimize just the animated WebP.
"""
import base64
import os
from pathlib import Path
import subprocess
import sys

from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[2]
DOCS=ROOT/'docs'
WORK=ROOT/'analysis'/'intermediate'/'trailer'
SRC=Path(__file__).with_suffix('.js')
CHROME=os.environ.get('CHROME','/Applications/Google Chrome.app/Contents/MacOS/Google Chrome')
WIDTH=1920
FPS=50
LENGTH=10
COVER=ROOT/'.github'/'kover.webp'
MOVIE=DOCS/'preview.mp4'

def run(*args):
    subprocess.run([str(a) for a in args],check=True)

def ffmpeg(*args):
    run('ffmpeg','-hide_banner','-loglevel','error','-y',*args)

def frames(proof=False):
    def data(name,mime):
        return f'data:image/{mime};base64,'+base64.b64encode((DOCS/'assets'/name).read_bytes()).decode()
    folder=WORK/('proof' if proof else 'frames')
    folder.mkdir(exist_ok=True)
    with sync_playwright() as manager:
        browser=manager.chromium.launch(executable_path=CHROME,headless=True)
        page=browser.new_page()
        for name in ['puzzle','outlines']:
            page.add_script_tag(path=DOCS/'assets'/(name+'.js'))
        page.add_script_tag(path=SRC)
        page.evaluate("async o=>{window.draw=await makeFilm(o)}",
            dict(width=1280 if proof else WIDTH,tableURL=data('table.jpg','jpeg'),atlasURL=data('pieces.webp','webp')))
        times=[0,.8,1.35,1.62,1.89,2.15,2.38,2.88,3.24,3.7,4.35,4.9,5.55,6.14,6.64,7.24,7.55,7.93,8.46,8.94,9.36,9.6,9.72,9.88]
        for i,t in enumerate(times if proof else (n/FPS for n in range(FPS*LENGTH))):
            frame=page.evaluate('t=>draw(t).toDataURL("image/jpeg",.975).split(",")[1]',t)
            (folder/f'{i:04d}.jpg').write_bytes(base64.b64decode(frame))
            if i%50==0:print('Rendered',i,'frames',flush=True)
        browser.close()
    if proof:
        ffmpeg('-i',folder/'%04d.jpg','-vf','scale=480:240:flags=lanczos,tile=3x8:padding=4:margin=4:color=white',
               '-frames:v','1','-q:v','2',WORK/'proof.jpg')
        print(WORK/'proof.jpg')

def soundtrack():
    """Short, original plucked-string motif with paper sweeps and wood taps."""
    import numpy as np
    from scipy.io.wavfile import write
    from scipy.signal import butter,sosfilt
    rate=48000
    signal=np.zeros((LENGTH*rate,2))
    rng=np.random.default_rng(101)
    tau=np.pi*2
    def time(length):
        return np.arange(round(length*rate))/rate
    def pan(at,sound,x):
        start=round(at*rate)
        clip=sound[:len(signal)-start]
        signal[start:start+len(clip)]+=clip[:,None]*np.sqrt([.5-x*.5,.5+x*.5])
    def noise(t,low,high):
        filt=butter(2,[low,high],btype='bandpass',fs=rate,output='sos')
        return sosfilt(filt,rng.standard_normal(len(t)))
    def pluck(at,n,vol,decay=.24,x=0.):
        t=time(decay*6)
        f=440*2**((n-69)/12)
        tone=np.zeros_like(t)
        for h,gain in enumerate([1,.45,.29,.16,.12,.067],1):
            phase=tau*f*(t+.00013*(1-np.exp(-230*t)))*h*(1+.00012*h*h)
            tone+=gain*(np.sin(phase)+.29*np.sin(phase*1.0024))*np.exp(-t*h**.65/decay)
        pick=noise(t,1700,6500)*.16*np.exp(-125*t)
        pan(at,vol*(tone+pick)*(1-np.exp(-t*850)),x)
    def tap(at,v,x=0,depth=1.):
        t=time(.13)
        k=depth*rng.uniform(.89,1.16)
        click=noise(t,890,7700)*np.exp(-t*187)
        for f,a,d in [(326,.68,59),(689,.41,95),(1500,.22,86),(3250,.15,150)]:
            click+=a*np.sin(tau*t*f*k)*np.exp(-t*d)
        click+=.33*np.roll(click,478)
        pan(at,v*click*(1-np.exp(-t*2800)),x)
    def sweep(start,length,v,x):
        t=time(length)
        w=np.sin(np.pi*t/length)**2
        pan(start,v*(noise(t,170,950)+.17*noise(t,1200,4900))*w,x)
    def thump(at,v):
        t=time(.34)
        pan(at,v*np.sin(tau*(68*t+1.24*(1-np.exp(-t*71))))*np.exp(-t*15)*(1-np.exp(-t*820)),0)
    # 130 BPM. Short beats echo the acceleration and stop before the last snap.
    beat=60/130
    melody=[(0,62),(.5,69),(1,74),(2.0,76),(2.5,77),(3,81),
            (5,62),(6,65),(6.5,69),(7,74),(7.5,77),
            (8,76),(8.5,72),(9,67),(9.5,64),(10,65),(10.5,69),
            (11,74),(11.5,77),(12,79),(12.5,76),(13,73),(13.5,69),
            (14,76),(14.5,79),(15,81),(17,74),(17.5,77),(18,81),(19,86)]
    for j,(b,n) in enumerate(melody):
        pluck(.012+b*beat,n,.12 if int(b)==b else .082,.28 if b>16 or b<4 else .155,(-1)**j*.26)
    for n,b in [(38,0),(45,3),(38,5),(45,6.5),(36,8),(41,10),(43,12),(45,14),(38,17),(50,19)]:
        pluck(.014+beat*b,n,.138,.35)
        thump(.014+beat*b,.115)
    for t,v in [(.26,.09),(.60,.11),(.91,.13),(1.2,.20),(1.38,.31),(2.32,.54),
                (2.54,.18),(2.71,.23),(2.88,.20),(3.01,.21),(3.16,.16),(7.24,.22),(7.86,.64)]:
        tap(t,v, .4 if t<1.5 else -.19 if t<3 else 0, .73 if t in [2.32,7.86] else 1.25)
    for t in np.arange(3.32,7.19,.056):
        x=np.sin(4*t)*.6
        tap(t+rng.uniform(0,.02),rng.uniform(.032,.1),x,rng.uniform(.85,1.85))
    for args in [(.22,1.02,.065,.4),(1.36,.88,.18,.03),(2.48,.95,.11,-.3),
                 (5.94,1.36,.145,.4),(7.27,.56,.21,-.23),(8.03,.81,.17,.3),(9.45,.55,.095,0)]:
        sweep(*args)
    dry=signal.copy()
    for delay,gain in [(.053,.11),(.105,.085),(.23,.07),(.346,.052),(.46,.034)]:
        n=round(delay*rate)
        signal[n:]+=gain*dry[:-n,::-1]
    signal[-12000:]*=np.linspace(1,0,12000)[:,None]
    audio=np.tanh(1.7*signal)
    write(WORK/'music.wav',rate,(audio*(29100/np.abs(audio).max())).astype(np.int16))

def movie():
    soundtrack()
    ffmpeg('-framerate',FPS,'-i',WORK/'frames'/'%04d.jpg','-i',WORK/'music.wav',
           '-t',LENGTH,'-vf','scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p',
           '-color_primaries','bt709','-colorspace','bt709','-color_trc','bt709',
           '-c:v','libx264','-preset','slow','-crf','23','-maxrate','14M','-bufsize','14M',
           '-movflags','+faststart',
           '-c:a','aac','-b:a','192k','-metadata','title=Ковёр — 1 000 деталей',MOVIE)
    print(MOVIE,MOVIE.stat().st_size,flush=True)

def cover(width=832,quality=60):
    """Encode a looping, soundless Markdown preview from the same frames."""
    output=WORK/f'cover-{width}'
    output.mkdir(exist_ok=True)
    ffmpeg('-framerate',FPS,'-i',WORK/'frames'/'%04d.jpg',
           '-vf',f"select=not(mod(n\\,2)),scale={width}:-1:flags=lanczos",
           '-fps_mode','passthrough','-start_number','0',output/'%04d.png')
    files=[output/f'{i:04d}.png' for i in range(FPS*LENGTH//2)]
    run('img2webp','-loop','0','-kmax','0','-lossy','-m','4','-q',quality,
        '-d',2000//FPS,*files,'-o',COVER)
    print(COVER,COVER.stat().st_size,flush=True)

if __name__=='__main__':
    WORK.mkdir(parents=True,exist_ok=True)
    command=sys.argv[1] if len(sys.argv)>1 else 'all'
    if command=='proof':frames(True)
    if command in ('all','frames'):frames()
    if command in ('all','encode','movie'):movie()
    if command in ('all','encode','cover'):cover(*map(int,sys.argv[2:]))
