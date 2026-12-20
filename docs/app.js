'use strict';

const $ = id => document.getElementById(id);
const {cols, rows, pitch, cell: [cw, ch], pieces} = window.PUZZLE;
const total = pieces.length;
const relief = matchMedia('(prefers-reduced-motion: reduce)');
const atlas = new Image(), tabletop = new Image(), mark = new Image();
const board = $('board'), map = $('map'), dialog = $('table');
const clamp = (n,min,max) => Math.max(min,Math.min(max,n));
const lerp = (a,b,t) => a+(b-a)*t;
const red = '#902c25';
let ready=false, placed=0, playing=false, motion=null, selected=0, locked=false;
let cache, miniCache, locations=[], box, messageTimer;
let frame=0, lastTime=0;
let option=0, focusPiece=0, quarterTurn=0, lastStep=-1;
const views = {};
function notify(text,ms=2600) {
  clearTimeout(messageTimer);
  $('notice').textContent=text;
  $('notice').hidden=false;
  messageTimer=setTimeout(()=>{ $('notice').hidden=true; },ms);
}
function canvas(w,h) {
  const c=document.createElement('canvas');
  c.width=w; c.height=h;
  return c;
}

// World coordinates are CSS pixels at the fitted scale. All hit tests use the
// inverse of the same transform, including after a touch gesture or resize.
class View {
  constructor(el,draw,hit) {
    this.el=el; this.draw=draw; this.hit=hit; this.z=1;
    this.ctx=el.getContext('2d');
    this.x=this.y=0;
    this.points=new Map();
    views[el.id]=this;
    el.addEventListener('wheel',e=>{
      e.preventDefault();
      this.zoom(Math.exp(-clamp(e.deltaY,-120,120)*.0027),...this.point(e));
    },{passive:false});
    el.addEventListener('pointerdown',e=>{
      if(e.button!==0)return;
      el.setPointerCapture(e.pointerId);
      const p=this.point(e);
      this.points.set(e.pointerId,p);
      this.tap=this.points.size===1?p:null;
    });
    el.addEventListener('pointermove',e=>{
      if(!this.points.has(e.pointerId))return;
      const p=this.point(e),old=this.points.get(e.pointerId);
      if(this.tap && Math.hypot(p[0]-this.tap[0],p[1]-this.tap[1])>5)this.tap=null;
      if(this.points.size===2){
        const q=[...this.points.values()].find(t=>t!==old);
        const dist=v=>Math.hypot(v[0]-q[0],v[1]-q[1]);
        this.zoom(dist(p)/Math.max(dist(old),1),...q);
      } else if(!this.tap) {
        this.x+=p[0]-old[0]; this.y+=p[1]-old[1]; this.paint();
      }
      this.points.set(e.pointerId,p);
    });
    const end=e=>{
      if(e.type==='pointerup' && this.tap && this.points.has(e.pointerId)){
        const [x,y]=this.point(e);
        this.hit?.((x-this.x)/this.z,(y-this.y)/this.z);
      }
      this.tap=null;this.points.delete(e.pointerId);
    };
    for(const t of ['pointerup','pointercancel','lostpointercapture'])el.addEventListener(t,end);
  }
  point(e) {
    const r=this.el.getBoundingClientRect();
    return [e.clientX-r.left,e.clientY-r.top];
  }
  size(){
    const {width:w,height:h}=this.el.getBoundingClientRect();
    if(!w||!h)return;
    this.w=w; this.h=h;
    this.r=Math.min(devicePixelRatio||1,2,5000/w,5000/h);
    this.el.width=Math.round(w*this.r); this.el.height=Math.round(h*this.r);
    this.reset();
  }
  reset(){this.x=this.y=0; this.z=1; this.paint();}
  zoom(factor,x=this.w/2,y=this.h/2){
    const z=clamp(this.z*factor,1,this.el===board?12:30);
    this.x=x-(x-this.x)*z/this.z;this.y=y-(y-this.y)*z/this.z;
    this.z=z;this.paint();
  }
  paint(){
    if(!this.w || !this.h)return;
    this.x=clamp(this.x,this.w*(1-this.z),0);
    this.y=clamp(this.y,this.h*(1-this.z),0);
    const c=this.ctx;
    c.setTransform(1,0,0,1,0,0);
    c.clearRect(0,0,this.el.width,this.el.height);
    c.setTransform(this.r*this.z,0,0,this.r*this.z,this.x*this.r,this.y*this.r);
    this.draw(c,this);
  }
}
function sprite(c,n,x,y,scale,angle=0) {
  const [,u,v]=pieces[n];
  const w=pitch*scale;
  c.save();
  c.translate(x,y); if(angle)c.rotate(angle);
  c.drawImage(atlas,u*pitch,v*pitch,pitch,pitch,-w/2,-w/2,w,w);
  c.restore();
}
function layout(w,h) {
  const s=Math.min(.72*w/(cols*cw),.81*h/(rows*ch));
  const bw=cols*cw*s,bh=rows*ch*s;
  box={s,w:bw,h:bh,x:(w-bw)/2,y:(h-bh)/2};
  // Distribute loose pieces without covering the working area. Keep the same
  // order on every restart, and leave clearance around the control cluster.
  let seed=832752;
  const random=()=>{seed=(1664525*seed+1013904223)>>>0;return seed/4294967296;};
  const slots=[];
  const area=w*h-bw*bh;
  const pitch=Math.sqrt(area/total)*.87;
  const dx=w/Math.ceil(w/pitch),dy=h/Math.ceil(h/pitch);
  for(let y=dy/2;y<h;y+=dy){
    for(let x=dx/2;x<w;x+=dx){
      if(x>box.x-pitch*.9 && x<box.x+bw+pitch*.9 &&
         y>box.y-pitch*.9 && y<box.y+bh+pitch*.9)continue;
      slots.push([x+dx*(random()-.5)*.54,y+dy*(random()-.5)*.54]);
    }
  }
  for(let i=slots.length-1;i>0;i--){
    const j=Math.floor(random()*(i+1));
    [slots[i],slots[j]]=[slots[j],slots[i]];
  }
  locations=pieces.map((p,i)=>{
    const [x,y]=slots[i%slots.length];
    const a=Math.atan2(Math.sin(p[5]),Math.cos(p[5]));
    return {x,y,a,s:pitch*(.65+random()*.26)/cw,
      tx:box.x+(p[1]+.5)*cw*s,ty:box.y+(p[2]+.5)*ch*s};
  });
}
function surface(c) {
  const {x,y,w,h}=box;
  c.save();
  c.translate(x,y);
  c.fillStyle='#faf7efaa';
  c.fillRect(0,0,w,h);
  c.strokeStyle='#af967767'; c.lineWidth=1;
  c.strokeRect(-1,-1,w+2,h+2);
  if(placed<total){
    c.strokeStyle='#96694448';
    c.setLineDash([3,5]);
    c.strokeRect(6,6,w-12,h-12);
    c.setLineDash([]);
    const r=clamp(w*.046,12,36);
    for(const side of [[0,0,1,1],[w,0,-1,1],[0,h,1,-1],[w,h,-1,-1]]){
      c.save(); c.translate(side[0],side[1]); c.scale(side[2],side[3]);
      c.strokeStyle='#a47d5099'; c.lineWidth=1.6;
      c.beginPath();c.moveTo(0,r);c.lineTo(0,0);c.lineTo(r,0);c.stroke();
      c.restore();
    }
    if(placed<125 && mark.naturalWidth){
      c.globalAlpha=.11*(1-placed/125);
      const d=h*.23;
      c.drawImage(mark,(w-d)/2,(h-d)/2,d,d);
    }
  }
  c.restore();
}
function staticLayer(v) {
  cache=cache || canvas(v.el.width,v.el.height);
  const c=cache.getContext('2d');
  // For adjacent steps only repaint the old and new footprints, including
  // overlapping neighbours. Pan, zoom and large seeks rebuild the full layer.
  const viewKey=[v.z,v.x,v.y].join();
  const dirty=[];
  const incremental=cache.viewKey===viewKey && Math.abs(cache.done-placed)<=1 &&
    placed!==total && cache.done!==total;
  if(incremental){
    const add=(x,y,r)=>dirty.push([x,y,r+3/v.z]);
    const changed=new Set([cache.active,motion?.n]);
    if(placed!==cache.done)changed.add(Math.min(placed,cache.done));
    for(const i of changed){
      if(i===undefined)continue;
      const p=locations[i];
      add(p.x,p.y,pitch*p.s*.78);
      add(p.tx,p.ty,pitch*box.s*.65);
    }
    if(Math.min(placed,cache.done)<125)add(v.w/2,v.h/2,box.h*.13);
  }
  c.save(); c.setTransform(1,0,0,1,0,0);
  if(incremental){
    c.beginPath();
    for(const [x,y,r] of dirty){
      const width=Math.ceil(2*r*v.z*v.r)+2;
      c.rect(Math.floor(((x-r)*v.z+v.x)*v.r),Math.floor(((y-r)*v.z+v.y)*v.r),width,width);
    }
    c.clip();
  }
  c.clearRect(0,0,cache.width,cache.height);
  c.setTransform(v.z*v.r,0,0,v.z*v.r,v.x*v.r,v.y*v.r);
  surface(c);
  for(let i=total-1;i>=0;i--){
    if(i===motion?.n)continue;
    const p=locations[i],done=i<placed;
    const x=done?p.tx:p.x,y=done?p.ty:p.y;
    const size=done?box.s:p.s;
    const margin=pitch*size*v.z;
    if(x*v.z+v.x < -margin || y*v.z+v.y < -margin ||
       x*v.z+v.x>v.w+margin || y*v.z+v.y>v.h+margin)continue;
    if(incremental&&!dirty.some(([cx,cy,r])=>
      Math.abs(cx-x)<r+pitch*size && Math.abs(cy-y)<r+pitch*size))continue;
    sprite(c,i,x,y,size,done?0:p.a);
  }
  c.restore();
  cache.viewKey=viewKey; cache.done=placed; cache.active=motion?.n;
  cache.key=[v.z,v.x,v.y,placed,motion?.n].join();
}
function paintBoard(c,v){
  if(!ready||!locations.length)return;
  const key=[v.z,v.x,v.y,placed,motion?.n].join();
  if(cache?.key!==key)staticLayer(v);
  c.save();c.setTransform(1,0,0,1,0,0);c.drawImage(cache,0,0);c.restore();
  if(motion){
    const {n,t,dir}=motion;
    const p=locations[n];
    const u=dir===1?t:1-t;
    const progress=clamp((u-.09)/.84,0,1);
    const f=progress*progress*(3-2*progress);
    const lift=Math.sin(Math.PI*u);
    const x=lerp(p.x,p.tx,f),y=lerp(p.y,p.ty,f)-lift*lift*Math.min(42,v.h*.06);
    const s=lerp(p.s,box.s,f)*(1+lift*.48);
    c.save();
    c.shadowColor='#3521127a';c.shadowBlur=lift*10*v.r;c.shadowOffsetY=lift*7*v.r;
    sprite(c,n,x,y,s,lerp(p.a,0,f));c.restore();
    c.save(); c.strokeStyle='#bf8333';c.globalAlpha=1-lift;
    c.lineWidth=1.6/v.z;c.beginPath();c.arc(x,y,cw*s*.94+3,0,2*Math.PI);c.stroke();c.restore();
  }
}
function boardHit(x,y){
  if(motion||!ready)return;
  let best=-1,d=1;
  locations.forEach((p,i)=>{
    const done=i<placed;
    const dx=(x-(done?p.tx:p.x))/(done?box.s:p.s);
    const dy=(y-(done?p.ty:p.y))/(done?box.s:p.s);
    const distance=Math.hypot(dx,dy)/69;
    if(distance<d){d=distance;best=i;}
  });
  if(best>=0)openTable(best,true);
}
const field=new View(board,paintBoard,boardHit);

// One state machine for manual stepping, autoplay and the physical guide.
// A paused piece stays in place until playback resumes or a manual step ends.
function ui(){
  $('count').textContent=placed===total?'1 000':String(placed);
  $('percent').textContent=(100*placed/total).toLocaleString('ru-RU',{maximumFractionDigits:1})+'%';
  $('seek').value=placed;
  $('seek').style.setProperty('--done',(100*placed/total)+'%');
  $('back').disabled=!ready||(!placed&&!motion);
  $('reset').disabled=!ready||(!placed&&!motion);
  $('step').disabled=!ready||placed===total;
  $('auto').disabled=!ready;
  $('photo').disabled=!ready;
  $('seek').disabled=!ready;
  $('auto').querySelector('use').setAttribute('href',playing?'#pause':'#play');
  $('auto').querySelector('span').textContent=playing?'Пауза':placed===total?'Собрать снова':motion?.paused?'Продолжить':'Автосборка';
  $('auto').setAttribute('aria-pressed',String(playing));
}
function display(){
  ui(); field.paint();
  if(dialog.open)showSelection();
}
function pause(){
  playing=false;
  if(motion?.auto){
    motion.paused=true;
    cancelAnimationFrame(frame);
    frame=0;
  }
  ui();
}
function seek(n) {
  cancelAnimationFrame(frame);frame=0;playing=false;motion=null;
  lastTime=0;locked=false;
  placed=clamp(n,0,total);
  $('notice').hidden=true;
  display();
}
function start(dir,auto) {
  if(dir>0?placed===total:placed===0)return;
  motion={n:dir>0?placed:placed-1,t:0,dir,auto,paused:false};
  // Prepare the static layer before starting the timer, even on slower phones.
  display();
  lastTime=performance.now();
  frame=requestAnimationFrame(tick);
}
function tick(now){
  if(!motion||motion.paused)return;
  const speed=motion.auto?parseInt($('speed').value,10):1;
  const dt=clamp(now-lastTime,0,120);
  lastTime=now;
  motion.t+=dt*speed/(motion.auto?800:600);
  if(relief.matches&&!motion.auto)motion.t=1;
  if(motion.t<1){
    if(!relief.matches)field.paint();
    frame=requestAnimationFrame(tick);return;
  }
  placed+=motion.dir;
  motion=null;frame=0;
  if(placed===total){
    playing=false;
    if(!dialog.open)notify('Все 1 000 деталей на поле');
  }
  if(playing)start(1,true);
  else display();
}
function step(dir){
  if(!ready)return;
  locked=false;
  pause();
  if(motion){
    if(motion.paused){
      if(dir!==motion.dir){motion.t=1-motion.t;motion.dir=dir;}
      motion.paused=false;motion.auto=false;lastTime=performance.now();
      frame=requestAnimationFrame(tick);
    }else if(dir!==motion.dir)seek(placed);
    return;
  }
  start(dir,false);
}
function auto(){
  if(!ready)return;
  if(playing){pause();return;}
  if(placed===total)seek(0);
  playing=true;
  if(motion){
    if(motion.paused){
      motion.paused=false;lastTime=performance.now();
      frame=requestAnimationFrame(tick);
    }
    motion.auto=true;ui();
  } else start(1,true);
}
$('auto').onclick=auto;
$('step').onclick=()=>step(1);
$('back').onclick=()=>step(-1);
$('reset').onclick=()=>{ seek(0);field.reset(); };
$('seek').oninput=e=>seek(Number(e.target.value));
document.addEventListener('visibilitychange',()=>{if(document.hidden)pause();});

// Table view. Coordinates and outlines refer to the same uncropped scale, so
// the outline stays attached to the photographed piece at any magnification.
function fitTable(v){
  const w=Math.min(v.w,v.h*4080/2160);
  const h=w*2160/4080;
  const x=(v.w-w)/2,y=(v.h-h)/2;
  const p=pieces[focusPiece];
  return {x,y,w,h,px:x+p[3]*w,py:y+p[4]*h};
}
function paintMap(c,v){
  const {x,y,w,h,px,py}=fitTable(v);
  if(!tabletop.naturalWidth){
    c.textAlign='center';c.fillStyle=red;c.font='16px system-ui';
    c.fillText(tabletop.complete?'Не удалось открыть фото':'Загружаю фото…',v.w/2,v.h/2);
    return;
  }
  c.drawImage(tabletop,x,y,w,h);
  const radius=Math.max(13/v.z,w*.012);
  c.save();
  c.fillStyle='#1c130d61';
  c.beginPath(); c.rect(x,y,w,h); c.arc(px,py,radius*1.5,0,2*Math.PI,true);
  c.fill('evenodd');
  if(window.OUTLINES){
    c.beginPath();
    window.OUTLINES[focusPiece].forEach(([u,r],i)=>{
      if(i===0)c.moveTo(x+u*w,y+r*h);
      else c.lineTo(x+u*w,y+r*h);
    });
    c.closePath();c.lineJoin='round';
    c.lineWidth=clamp(w*v.z*.00038,1.5,4)/v.z;
    c.strokeStyle='#ffda52';c.stroke();
  }
  c.lineWidth=4/v.z;
  c.strokeStyle='#34190ec9';
  c.beginPath();c.arc(px,py,radius*1.18,0,Math.PI*2);c.stroke();
  c.lineWidth=2.5/v.z;c.strokeStyle='#ffdf5c';c.stroke();
  c.beginPath();
  for(let i=0;i<4;i++){
    const a=i*Math.PI/2;
    c.moveTo(px+Math.cos(a)*radius*1.3,py+Math.sin(a)*radius*1.3);
    c.lineTo(px+Math.cos(a)*(radius*1.3+9/v.z),py+Math.sin(a)*(radius*1.3+9/v.z));
  }
  c.stroke();c.restore();
}
function findPiece(reset=false){
  const {px,py,w}=fitTable(photoView);
  const z=reset?clamp(5600/w,2.5,18):photoView.z;
  photoView.z=z;photoView.x=photoView.w/2-px*z;photoView.y=photoView.h/2-py*z;
  photoView.paint();
}
const photoView=new View(map,paintMap,(x,y)=>{
  const f=fitTable(photoView);
  let best=-1,d=.012;
  pieces.forEach((p,i)=>{
    const r=Math.hypot(p[3]-(x-f.x)/f.w,(p[4]-(y-f.y)/f.h)*f.h/f.w);
    if(r<d){d=r;best=i;}
  });
  if(best!==-1){selected=best;locked=true;showSelection();}
});
function paintMini(){
  const c=$('mini').getContext('2d'),p=pieces[selected];
  if(!miniCache){
    miniCache=canvas(320,200);
    const ctx=miniCache.getContext('2d');
    ctx.fillStyle='#e4dccd';ctx.fillRect(0,0,320,200);
    for(let i=0;i<total;i++){
      const [,x,y]=pieces[i];
      sprite(ctx,i,x*8+4,y*8+4,8.5/cw);
    }
  }
  c.drawImage(miniCache,0,0);
  c.fillStyle='#25191670';c.fillRect(0,0,320,200);
  const x=p[1]*8,y=p[2]*8;
  c.strokeStyle='#ffdb47';c.lineWidth=4;
  c.strokeRect(x-3,y-3,14,14);
  c.fillStyle='white';c.fillRect(x,y,8,8);
  const piece=$('piece').getContext('2d');
  piece.clearRect(0,0,168,168);
  sprite(piece,focusPiece,84,84,Math.min(1.05,166/pitch),quarterTurn*Math.PI/2);
}
function showSelection(){
  if(!locked)selected=Math.min(placed,total-1);
  const [,x,y,,,,quality]=pieces[selected];
  const variants=window.OPTIONS?.[selected]||[];
  if(lastStep!==selected){
    option=0;
    lastStep=selected;
    if(!relief.matches){
      $('piece').animate([{transform:'translateY(-6px) rotate(-12deg)',opacity:.2},{transform:'none',opacity:1}],{duration:270});
    }
  }
  [focusPiece,quarterTurn]=option?variants[option-1]:[selected,0];
  $('variant').hidden=!variants.length;
  $('variant').textContent=option===variants.length?'К основной детали':'Другой вариант '+(option+1)+'/'+variants.length;
  $('variant').disabled=!!motion&&!motion.paused;
  $('current').textContent='Шаг '+(selected+1)+' из 1 000';
  $('target').textContent='Ряд '+(y+1)+' сверху, '+(x+1)+' слева';
  const warning=window.PUZZLE.warnings?.[y*cols+x];
  $('check').textContent=option
    ? 'Альтернатива со шага '+(focusPiece+1)+'. Сверьте стык.'
    : warning ?? ['Место предположительное. Сверьте края.','Проверьте поворот и стык.','Хорошее совпадение по фото.'][quality];
  $('prior').disabled=!!motion&&!motion.paused||(locked?selected===0:!placed);
  $('place').disabled=!!motion&&!motion.paused;
  $('place').firstChild.textContent=locked?'К текущему шагу ':placed===total?'Сначала ':'Следующий шаг ';
  paintMini();
  if(photoView.z>1)findPiece();else photoView.paint();
}
function openTable(n=Math.min(placed,total-1),fix=false){
  if(!ready)return;
  pause();
  locked=fix;selected=n;option=0;lastStep=-1;
  if(!tabletop.src){
    tabletop.onload=tabletop.onerror=()=>photoView.paint();
    tabletop.src='./assets/table.jpg';
    const script=document.createElement('script');
    script.src='./assets/outlines.js';script.onload=()=>photoView.paint();
    document.head.append(script);
  }
  dialog.showModal();
  photoView.size();showSelection();
}
$('photo').onclick=()=>openTable();
$('closePhoto').onclick=()=>dialog.close();
$('variant').onclick=()=>{
  option=(option+1)%(window.OPTIONS[selected].length+1);
  showSelection();
};
$('prior').onclick=()=>{
  if(locked){selected=Math.max(0,selected-1);showSelection();}
  else step(-1);
};
$('place').onclick=()=>{
  if(locked){locked=false;showSelection();}
  else if(placed===total)seek(0);
  else step(1);
};
dialog.addEventListener('click',e=>{if(e.target===dialog)dialog.close();});
dialog.addEventListener('close',()=>{locked=false;field.paint();});
document.querySelectorAll('[data-zoom]').forEach(button=>{
  button.onclick=()=>{
    const v=views[button.parentElement.dataset.view];
    const action=button.dataset.zoom;
    if(action==='find')findPiece(true);
    else if(action==='0')v.reset();
    else if(v===photoView){
      v.z=clamp(v.z*Number(action),1,30);
      findPiece();
    } else v.zoom(Number(action));
  };
});
document.addEventListener('keydown',e=>{
  if(!ready||e.altKey||e.ctrlKey||e.metaKey||e.target.matches('input,select'))return;
  if(e.key==='ArrowRight'){
    e.preventDefault();if(dialog.open)$('place').click();else step(1);
  }else if(e.key==='ArrowLeft'){
    e.preventDefault();if(dialog.open)$('prior').click();else step(-1);
  }else if(e.code==='Space'&&!dialog.open&&!e.target.matches('button')){
    e.preventDefault();auto();
  }else if(e.code==='KeyA' || e.key.toLowerCase()==='ф'){
    if(dialog.open)dialog.close();else openTable();
  }
});
function resize(){
  cache=null;
  layout(board.clientWidth,board.clientHeight);
  field.size();
  if(dialog.open){
    const keepZoom=photoView.z;
    photoView.size();
    if(keepZoom>1){photoView.z=keepZoom;findPiece();}
  }
}
const observer=new ResizeObserver(resize);
observer.observe(board);
observer.observe(map);
mark.onload=()=>{cache=null;field.paint();};
mark.src='./ornament.svg';
atlas.onload=()=>{
  ready=true; $('loading').hidden=true;
  resize();ui();
};
atlas.onerror=()=>{$('loading').textContent='Не удалось загрузить детали. Проверьте папку assets.';};
ui();atlas.src='./assets/pieces.webp';
