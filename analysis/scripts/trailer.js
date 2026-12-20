// A film rendered on an offscreen canvas. Uses the viewer's actual sprites,
// placement order, table coordinates and the measured outline of the first cut.
async function makeFilm({width,tableURL,atlasURL}) {
  const W=1600,H=800,ratio=width/W, TAU=Math.PI*2;
  const {pieces,pitch,cell:[cw,ch],cols,rows}=window.PUZZLE;
  const bw=cols*cw,bh=rows*ch;
  const gold='#f3bd65', cream='#fff1d7', dark='#360c10';
  const sat=t=>Math.min(1,Math.max(0,t)), mix=(a,b,t)=>a+(b-a)*t;
  const phase=(t,a,b)=>sat((t-a)/(b-a));
  const ease=x=>x*x*x*(10+x*(-15+6*x));
  const go=(t,a,b)=>ease(phase(t,a,b));
  const sine=t=>Math.sin(Math.PI*t);
  const logMix=(a,b,t)=>Math.exp(mix(Math.log(a),Math.log(b),t));
  function canvas(w,h) {
    const s=document.createElement('canvas');
    s.width=w; s.height=h;
    return s.getContext('2d',{willReadFrequently:true});
  }
  const c=canvas(width,width/2);
  const read=async url=>{const im=new Image(); im.src=url; await im.decode(); return im;};
  const [table,atlas]=await Promise.all([read(tableURL),read(atlasURL)]);
  const layout=pieces.map(([id,x,y,u,v,r])=>({
    id, tx:(x+.5)*cw,ty:(y+.5)*ch, sx:x*pitch,sy:y*pitch,
    u:u*table.width,v:v*table.height,angle:Math.atan2(Math.sin(r),Math.cos(r))
  }));
  let seed=46128;
  const rand=()=>{seed=(1664525*seed+1013904223)>>>0;return seed/4294967296;};
  const first=layout[0],last=layout.at(-1);
  const outline=OUTLINES[0].map(([x,y])=>[x*table.width-first.u,y*table.height-first.v]);
  const ring=(g,x,y,r,col,w=1)=>{
    g.strokeStyle=col;g.lineWidth=w;g.beginPath();g.arc(x,y,r,0,TAU);g.stroke();
  };
  const line=(g,x,y,u,v,col,w=1)=>{
    g.strokeStyle=col;g.lineWidth=w;g.beginPath();g.moveTo(x,y);g.lineTo(u,v);g.stroke();
  };
  function diamond(g,x,y,r,col) {
    g.fillStyle=col;
    g.beginPath();g.moveTo(x,y-r);g.lineTo(x+r,y);g.lineTo(x,y+r);g.lineTo(x-r,y);g.fill();
  }
  function flower(g,x,y,r,color,inset,core) {
    g.save();g.translate(x,y);g.scale(r,r);
    for(let j=0;j<4;j++){
      g.fillStyle=color;
      g.beginPath();g.moveTo(0,-1);g.lineTo(.25,-.73);g.lineTo(.25,-.55);
      g.lineTo(.55,-.55);g.lineTo(.55,-.25);g.lineTo(.73,-.25);g.lineTo(1,0);
      g.lineTo(0,0);g.fill();
      g.rotate(TAU/4);
    }
    diamond(g,0,0,.62,inset);
    diamond(g,0,0,.35,color);
    diamond(g,0,0,.16,core);
    g.restore();
  }
  function paper(w,h,tint,grain) {
    const g=canvas(w,h),a=g.createImageData(w,h);
    for(let y=0,i=0;y<h;y++) for(let x=0;x<w;x++,i+=4){
      const n=grain*(rand()-.5+.13*((x%4===0)+(y%3===0)));
      for(let k=0;k<3;k++)a.data[i+k]=tint[k]+n;
      a.data[i+3]=255;
    }
    g.putImageData(a,0,0);return g;
  }
  // Jacquard on the stage, with a separate fine linen weave on the board.
  const bg=paper(W,H,[96,18,25],11);
  for(let i=-1;i<=12;i++) for(let j=-1;j<=6;j++){
    const x=i*146,y=j*146;
    flower(bg,x,y,53,'#711d24','#5c101a','#8f3433');
    diamond(bg,x+73,y+73,38,'#6d1b22');
    diamond(bg,x+73,y+73,31,'#561018');
    flower(bg,x+73,y+73,19,'#772128','#57131a','#852a2f');
    for(let a=0;a<4;a++) diamond(bg,x+73+13*Math.cos(a*TAU/4),y+13*Math.sin(a*TAU/4),5,'#802125');
  }
  const light=bg.createRadialGradient(730,275,12,750,350,925);
  light.addColorStop(0,'#c3392380'); light.addColorStop(.60,'#73121c83');light.addColorStop(1,'#26060ec9');
  bg.fillStyle=light;bg.fillRect(0,0,W,H);
  const cloth=paper(720,500,[240,222,190],15);
  const tint=cloth.createLinearGradient(0,0,200,500);
  tint.addColorStop(0,'#fff4d570');tint.addColorStop(1,'#b6865117');
  cloth.fillStyle=tint;cloth.fillRect(0,0,720,500);
  function trim(g,x,y,len) {
    g.save();g.translate(x,y);
    for(const dir of [-1,1]){
      line(g,dir*57,0,dir*len,0,gold,1.6);
      diamond(g,dir*39,0,5,gold);diamond(g,dir*len,0,3.5,gold);
    }
    flower(g,0,0,24,gold,'#761621',cream);
    g.restore();
  }
  function type(text,x,y,font,col,kern=0) {
    c.font=font;c.fillStyle=col;c.letterSpacing=kern+'px';c.textBaseline='alphabetic';c.textAlign='center';
    c.fillText(text,x,y);c.letterSpacing='0px';
  }
  // Stamp an isolated piece and its physical edge. Shadows get wider and
  // more offset as the piece rises away from the table.
  function imageOf(g,n,x,y,size) {
    const p=layout[n];
    g.drawImage(atlas,p.sx,p.sy,pitch,pitch,x-size/2,y-size/2,size,size);
  }
  const mask=canvas(pitch,pitch);
  function silhouette(n,fill) {
    mask.clearRect(0,0,pitch,pitch);
    imageOf(mask,n,pitch/2,pitch/2,pitch);
    mask.globalCompositeOperation='source-in';
    mask.fillStyle=fill;mask.fillRect(0,0,pitch,pitch);
    mask.globalCompositeOperation='source-over';
    return mask.canvas;
  }
  function cut(n,x,y,s,r,h=0,glint=0) {
    const w=s*pitch;
    c.save();c.translate(x,y);c.rotate(r);
    if(h>0) {
      c.save();
      c.shadowOffsetX=-h*.10*ratio;c.shadowOffsetY=h*.34*ratio;
      c.shadowColor='rgba(23,6,3,.66)';c.shadowBlur=ratio*(2+h*.22);
      c.drawImage(silhouette(n,'#4a2618'),-w/2,-w/2+2*s,w,w);
      c.restore();
      c.drawImage(silhouette(n,'#f4d39b'),-w/2,-w/2-s,w,w);
    }
    imageOf(c,n,0,0,w);
    if(glint>0){
      c.globalAlpha*=glint;
      c.drawImage(silhouette(n,'#ffe3b6'),-w/2,-w/2,w,w);
    }
    c.restore();
  }
  const sparks=Array.from({length:29},()=>[rand()*TAU,rand(),rand()]);
  function snap(x,y,r,p) {
    if(p<=0 || p>=1)return;
    c.save();c.translate(x,y);
    const d=1-(1-p)**3;
    c.globalAlpha*=(1-p)**2;
    ring(c,0,0,r*(.61+1.3*d),cream,5*(1-p)+1);
    for(const [a,b,k] of sparks) {
      const z=(.5+d*(.85+1.05*b))*r;
      c.save();c.rotate(a);
      if(k<.45)diamond(c,z,0,5+b*8,gold);
      else line(c,z,0,z+r*(1-p)*.55,0,cream,2+b*5);
      c.restore();
    }
    c.restore();
  }
  // The selector uses the photographed outline in the table's own coordinate system.
  const lensX=1176,lensY=400,lensR=333;
  function lens(t,amount) {
    if(amount<=0)return;
    const z=go(t,.02,1.30), lock=go(t,.36,1.17);
    const s=logMix(.52,1.88,z),dx=(1-z)*79,dy=(1-z)*58;
    c.save();c.translate(lensX,lensY);c.scale(amount,amount);
    c.shadowColor='#21030bcc';c.shadowBlur=54*ratio;c.shadowOffsetY=21*ratio;
    c.fillStyle='#421018';c.beginPath();c.arc(0,0,lensR+12,0,TAU);c.fill();
    c.shadowColor='transparent';
    ring(c,0,0,lensR+11,gold,3);ring(c,0,0,lensR+4,'#a46942',1.6);
    c.save();c.rotate(t*.09);
    for(let j=0;j<96;j++){
      const m=j%12===0;
      if(m)diamond(c,0,lensR+27,8,gold);
      else line(c,0,lensR+21,0,lensR+(j%3===0?30:25),'#f8c478aa',2);
      c.rotate(TAU/96);
    }
    c.restore();
    c.save();
    c.beginPath();c.arc(0,0,lensR,0,TAU);c.clip();
    // Crop at the source rather than shrinking the complete 6K table every frame.
    const d=lensR+2;
    c.drawImage(table,first.u-(d+dx)/s,first.v-(d+dy)/s,2*d/s,2*d/s,-d,-d,d*2,d*2);
    const shade=c.createRadialGradient(dx,dy,36,dx,dy,400);
    shade.addColorStop(0,'#29091300');shade.addColorStop(.38,'#2202132b');shade.addColorStop(1,'#170409af');
    c.fillStyle=shade;c.fillRect(-d,-d,2*d,2*d);
    c.translate(dx,dy);
    c.beginPath();
    outline.forEach(([x,y],i)=>c[i?'lineTo':'moveTo'](x*s,y*s)); c.closePath();
    c.save();
    c.lineJoin='round';c.lineWidth=5;c.strokeStyle='#ffcf54';c.globalAlpha*=lock;
    c.fillStyle='rgba(50,19,12,'+go(t,1.38,1.49)+')';c.fill();
    c.shadowColor='#51320f';c.shadowBlur=5;c.stroke();c.restore();
    const radius=mix(102,162,lock)+13*Math.sin(Math.PI*1.8*t)*(1-lock);
    c.rotate((1-lock)*.9);
    ring(c,0,0,radius+1,'#39180e94',7);ring(c,0,0,radius,'#ffcf54',4);
    for(let j=0;j<4;j++){
      line(c,0,radius-11,0,radius+25,'#ffde88',6);c.rotate(TAU/4);
    }
    c.restore();c.restore();
  }
  // Title and end card are parts of the film, not captured web controls.
  function headline(t,k,ending) {
    if(k<=0)return;
    c.save();c.globalAlpha*=k;
    c.translate((ending?319:409)-150*(1-k),400);
    c.scale(.92+k*.08,.92+k*.08);
    if(ending){
      trim(c,0,-178,169);
      type('Ковёр',0,12,'bold 172px "Times New Roman"',cream,-9);
      c.save();
      const a=go(t,8.63,8.94);
      c.globalAlpha*=a;c.translate(0,127+(1-a)*40);
      c.fillStyle=gold;c.beginPath();c.roundRect(-174,-44,348,88,45);c.fill();
      c.fillStyle=dark;c.beginPath();c.moveTo(-135,-15);c.lineTo(-135,15);c.lineTo(-111,0);c.fill();
      type('Открыть демо',21,12,'bold 34px Arial',dark,-.9);c.restore();
    } else {
      trim(c,0,-212,186);
      type('1\u2009000',0,17,'bold 256px "Times New Roman"',cream,-10);
      type('деталей',0,155,'italic 142px Georgia',gold,-6);
      trim(c,0,240,124);
    }
    c.restore();
  }
  // Exact step order. Times are the points of contact, in seconds.
  const beats=[[0,2.32],[1,2.54],[2,2.61],[3,2.66],[4,2.71],[5,2.88],[6,3.01],
               [8,3.16],[16,3.36],[55,3.65],[125,4.0],[425,4.94],[805,5.96],
               [952,6.51],[984,6.78],[992,6.98],[995,7.09],[998,7.24],[999,7.86]];
  const arrivals=layout.map((p,i)=>{
    const j=Math.max(1,beats.findIndex(([at])=>at>=i));
    const [a,l]=beats[j-1],[b,r]=beats[j];
    return mix(l,r,(i-a)/(b-a));
  });
  const trajectories=layout.map(({tx,ty},i)=>{
    // Each pass spirals clockwise. Loose pieces approach from outside that
    // ring. At peak speed shorten the flights so the print stays readable.
    const dx=tx-bw/2,dy=ty-bh/2;
    const angle=Math.atan2(dy,dx)+rand()*.74-.37;
    const time=arrivals[i];
    const layer=Math.min(tx/cw,ty/ch,(bw-tx)/cw,(bh-ty)/ch);
    const early=i<14;
    const rapid=go(time,3.12,4.35)*(1-go(time,6.48,7.28));
    const len=early?750+rand()*530:mix(1250+rand()*950,(layer*.48+3)*90,rapid);
    return {time,len,angle,spin:rand()-.5, span:early?.47:mix(.38,.19,rapid)*(.86+.24*rand()),rapid};
  });
  const extras=[
    [682,-10,1.22,13],[659,756,1.20,8],[-2,170,1.49,9],[89,719,1.4,8],
    [1538,66,1.1,26],[1590,684,1.46,18],[245,-45,1.31,14]
  ].map(([x,y,s,n],i)=>({x,y,s,n:n*23+i,r:rand()*TAU,w:mix(.37,1,rand())}));
  function floaters(t,k) {
    if(k<=0)return;
    c.save();c.globalAlpha*=k;
    for(const {x,y,s,n,r,w} of extras){
      const a=(t%10)*w*1.8+r;
      const f=k*(1+.06*Math.cos(a));
      cut(n,x+18*Math.cos(a)+(x-800)*(1-k)*.75,y+16*Math.sin(a)+(y-400)*(1-k),s*f,r+.28*Math.sin(a),75*f);
    }
    c.restore();
  }
  // Track a few of the numbered pieces individually in the foreground.
  // Their flight times are longer, but they still land on the correct beat.
  const featured=new Map();
  [81,114,127,167,192,223,254,302,350,393,421,459,503,529,584,618,649,688,730,764,813,838,874,912].forEach((n,i)=>{
    const left=layout[n].tx<bw/2;
    const side=left?-1:1;
    const row=(i*5)%7;
    featured.set(n,{side,x:bw/2+side*(bw/2+340+(row%3)*160),
                    y:100+row*368,s:2.4+rand()*1.6,start:arrivals[n]-1.03-rand()*.27});
  });
  function foreground(t){
    for(const [n,{x,y,s,side,start}] of featured) {
      const {time,spin}=trajectories[n];
      if(t<start||t>=time)continue;
      const p=layout[n];
      const a=phase(t,start,time), enter=go(a,0,.38), land=go(a,.56,1);
      const scale=mix(s,1,land);
      const fx=mix(x+side*(1-enter)*950,p.tx,land);
      const fy=mix(y+spin*520*(a-.6),p.ty,land)-210*sine(land);
      cut(n,fx,fy,scale,(1-land)*(p.angle+spin*2*(1-a)),(1-land)*52);
    }
  }
  const acc=canvas(bw+pitch,bh+pitch);
  const pad=pitch/2;
  let placed=0;
  function placeUntil(t){
    if(placed>0 && arrivals[placed-1]>t){ placed=0; acc.clearRect(0,0,acc.canvas.width,acc.canvas.height); }
    while(placed<layout.length && arrivals[placed]<=t){
      const {tx,ty}=layout[placed];imageOf(acc,placed++,tx+pad,ty+pad,pitch);
    }
  }
  function camera(t){
    const inBoard=go(t,1.48,2.30), wide=go(t,2.40,3.61);
    const close=go(t,6.02,7.31),end=go(t,7.98,8.75);
    let x=mix(1760,600,inBoard),y=mix(290,228,inBoard);
    let s=logMix(1.83,.281,wide);
    x=mix(x,(W-bw*.281)/2,wide);
    y=mix(y,(H-bh*.281)/2,wide);
    // Move the point of interest, interpolating magnification in log space.
    s=logMix(logMix(s,1.66,close),.252,end);
    const r=mix(mix(-.095,0,wide),.056,close)*(1-end);
    if(close>0) {
      const fx=mix(mix(bw/2,last.tx,close),bw/2,end);
      const fy=bh/2;
      x=mix(800,1093,end)-s*(Math.cos(r)*fx-Math.sin(r)*fy);
      y=400-s*(Math.cos(r)*fy+Math.sin(r)*fx);
    }
    const hit=(t,at)=>{const a=phase(t,at,at+.16);return Math.sin(a*TAU)*(1-a)**2;};
    y+=hit(t,2.32)*10+hit(t,7.86)*12;
    return {x,y,s,r,firstX:x+s*(first.tx*Math.cos(r)-first.ty*Math.sin(r)),
            firstY:y+s*(first.tx*Math.sin(r)+first.ty*Math.cos(r))};
  }
  function counter(t,s) {
    const k=go(t,3.06,3.62)*(1-go(t,5.16,5.61));
    if(k<=0)return;
    c.save();c.globalAlpha*=k;c.translate(bw/2,bh/2);
    const size=(.82+.18*k)/s;c.scale(size,size);
    const color='#881e23';
    type(String(placed),0,30,'bold 161px "Times New Roman"',color,-6);
    type('АВТОСБОРКА',0,89,'bold 27px Arial',color,5);
    const w=134;
    line(c,-w,122,w,122,'#bc946b',4);
    line(c,-w,122,-w+2*w*placed/1000,122,color,6);
    diamond(c,-w+2*w*placed/1000,122,9,color);
    c.restore();
  }
  function slot(n,t) {
    const {tx,ty}=layout[n];
    const w=pitch;
    c.save();c.translate(tx,ty);
    const k=n===0?go(t,1.86,2.12):go(t,6.75,7.32);
    c.globalAlpha*=k;
    const shape=silhouette(n,'#ffcf68');
    c.shadowBlur=10*ratio;c.shadowColor='#ffc757';
    for(let i=0;i<8;i++)
      c.drawImage(shape,-w/2+3*Math.cos(i*TAU/8),-w/2+3*Math.sin(i*TAU/8),w,w);
    c.shadowColor='transparent';
    c.drawImage(silhouette(n,'#541d19'),-w/2,-w/2,w,w);
    c.restore();
  }
  function inFlight(n,t,s) {
    const {tx,ty,angle:r}=layout[n];
    const {len,angle,span,time,spin,rapid}=trajectories[n];
    const a=phase(t,time-span,time);
    if(!a||a>=1)return;
    const d=(1-a)**2*(1+1.55*a);
    const x=tx+len*(Math.cos(angle)*d-Math.sin(angle)*.24*sine(a));
    const y=ty+len*(Math.sin(angle)*d+Math.cos(angle)*.24*sine(a));
    const size=1+(.8-.44*rapid)*d;
    const rot=(r+spin*1.5)*d;
    c.save();
    c.globalAlpha*=go(a,0,.23);
    if(n<15||n>990){
      cut(n,x,y,size,rot,d*62);
    } else {
      c.translate(x,y); c.rotate(rot);
      c.shadowColor='rgba(41,10,6,.54)';c.shadowBlur=(1+d*6)*ratio;
      c.shadowOffsetY=ratio*(1+d*16);
      imageOf(c,n,0,0,pitch*size);
    }
    c.restore();
  }
  function assembly(t,cam) {
    const {x,y,s,r}=cam;
    placeUntil(t);
    c.save();c.translate(x,y);c.rotate(r);c.scale(s,s);
    c.save();
    c.shadowColor='#200509cd';c.shadowBlur=40*ratio;c.shadowOffsetY=16*ratio;
    c.fillStyle='#c4a270';c.fillRect(-2,-2,bw+4,bh+6);
    c.restore();
    c.drawImage(cloth.canvas,0,0,bw,bh);
    c.save();c.setLineDash([12,10]);c.lineWidth=3;c.strokeStyle='#a37b4b96';
    c.strokeRect(28,28,bw-56,bh-56);c.restore();
    counter(t,s);
    if(placed)c.drawImage(acc.canvas,-pad,-pad);
    if(!placed)slot(0,t);
    if(placed===999)slot(999,t);
    for(let n=Math.min(998,placed+110);n>=Math.max(placed,1);n--){
      if(!featured.has(n))inFlight(n,t,s);
    }
    foreground(t);
    if(t>=2.32)snap(first.tx,first.ty,65,phase(t,2.32,2.76));
    if(t>7.22 && t<7.86) {
      const a=phase(t,7.22,7.86);
      const decay=(1-a)**2*(1+.8*a);
      const lift=1-go(a,.43,1);
      cut(999,last.tx+340*decay-42*sine(a),last.ty-365*decay-22*sine(a),
          1+1.05*lift,last.angle*decay,168*lift);
    }
    if(t>=7.86){
      snap(last.tx,last.ty,85,phase(t,7.86,8.23));
      const shine=phase(t,8.44,9.45);
      if(shine>0 && shine<1) {
        const x=mix(-1800,bw+2000,shine);
        const light=c.createLinearGradient(x,0,x+950,300);
        light.addColorStop(0,'#ffda9800');light.addColorStop(.47,'#ffde9e29');light.addColorStop(1,'#ffda9800');
        c.fillStyle=light;c.fillRect(0,0,bw,bh);
      }
    }
    c.restore();
  }
  function firstFlight(t,cam) {
    const a=phase(t,1.37,2.32);
    if(!a||a>=1)return;
    const v=go(a,.12,1),h=sine(a)**1.5;
    const landing=camera(2.32);
    const x=mix(lensX,landing.firstX,v)-119*h;
    const y=mix(lensY,landing.firstY,v)-60*h;
    const s=mix(1.53,cam.s,v)+1.48*h;
    const r=mix(first.angle,cam.r,v)+h*.69;
    c.save();c.globalAlpha*=go(a,0,.045);
    cut(0,x,y,s,r,170*h,.12*h);
    c.restore();
  }
  function twinkles(t){
    const spots=[[702,154],[1303,692],[1030,93],[1480,468],[791,610],[665,388],[1426,135],[990,650]];
    spots.forEach(([x,y],j)=>{
      const a=phase(t,8.74+j*.048,9.21+j*.048);
      if(!a||a>=1)return;
      c.save();c.translate(x,y);c.rotate(.25*(a-.5));
      c.scale(1,2.6);diamond(c,0,0,sine(a)*10,cream);
      c.scale(2.4,.14);diamond(c,0,0,sine(a)*10,cream);c.restore();
    });
  }
  function render(t){
    const cam=camera(t);
    c.setTransform(ratio,0,0,ratio,0,0);
    c.imageSmoothingQuality='high';
    c.drawImage(bg.canvas,0,0);
    const again=go(t,9.48,10);
    const card=go(t,8.52,8.84)*(1-go(t,9.48,9.74));
    if(t>1.45&&again<1) {
      c.save();
      if(again>0){
        c.translate(1093,400);
        const k=1-again;
        c.scale(k,k);c.rotate(-again*.35);c.translate(-1093,-400);
      }
      assembly(t,cam);c.restore();
    }
    if(t<2.25||again>0){
      const rel=t>9?t-10:t;
      const enter=t>9?again:1;
      floaters(rel,enter*(1-go(rel,1.45,2.16)));
      headline(rel,(t>9?go(t,9.73,10):1)*(1-go(rel,1.38,1.81)),false);
      lens(rel,enter*(1-go(rel,1.42,1.87)));
    }
    if(t>8){headline(t,card,true);twinkles(t);}
    firstFlight(t,cam);
    return c.canvas;
  }
  return render;
}
