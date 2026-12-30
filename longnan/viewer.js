// Camera presets, movement and navigation for the web edition.
import {
  Vector3, MathUtils, Euler, OrbitControls, createExplorer, makeScene, prepare, atCourt,
  courtLip, laneStart, laneEnd, walkEdge, walk, inside, schoolView, schoolPortrait,
  overhead, family, front, table, loft, yard, passage, junction, pondView, bankLevel,
  bankView, hillsideView
} from './scene.js?v=12';

const $ = selector => document.querySelector(selector);
const canvas = $('#world');
const english = !navigator.language.startsWith('zh');
const pts=[
  [[0,104,243],[0,0,-5.24593128],52.08363319],
  [[55,31,78],[-10,4,5],44],
  [[-1.656,1.72,18.022],[6.027,1.21,25.912],57],
  [[-67,3.6,32.5],[-36,3.4,3],53],
  [[119,11,-2],[73,5,-73],51],front,schoolView,inside,table,loft,yard,passage,junction,
  [[60.94,3.6,-9.1],[55.3,1.64,-32.5],54],pondView,bankView,hillsideView
];
const groveId=-1;
const atHome=id=>id===5||id===14||(id>=7&&id<=12);
const V=a=>new Vector3(...a),clamp=MathUtils.clamp;
const smooth=t=>t*t*(3-2*t);
const reduce=matchMedia('(prefers-reduced-motion:reduce)');
function main(){
  const w=makeScene(canvas),{camera,renderer,ctx}=w;
  const outside=createExplorer(ctx,w.vegetation);
  const controls=new OrbitControls(camera,canvas);
  controls.enableDamping=false;
  controls.maxDistance=440;controls.minDistance=5;
  controls.maxPolarAngle=Math.PI*.499;
  controls.minPolarAngle=.015;
  controls.rotateSpeed=.55;controls.zoomSpeed=.92;
  controls.screenSpacePanning=false;
  const buttons=[...document.querySelectorAll('#nav button')].sort((a,b)=>+a.dataset.id-+b.dataset.id);
  let mode=0,walking=false,rotation=false,drag=null,moving=null,dirty=true,modeFov=pts[0][2];
  let lastWater=0,hidden=false,prev=performance.now(),orbit=0;
  const keys=new Set(),facing=new Euler(0,0,0,'YXZ');
  const coarse=matchMedia('(pointer:coarse)').matches;
  function mark(){dirty=true}
  canvas.addEventListener('refine',mark);
  canvas.addEventListener('lightready',mark);
  function lens(fov){
    modeFov=fov;
    const homeLane=(moving?.id??mode)===11;
    const portrait=homeLane?.655:.34;
    camera.fov=Math.min(86,fov*Math.pow(Math.max(1,1.18/camera.aspect),portrait));
    camera.updateProjectionMatrix();
  }
  function size(){
    let W=canvas.clientWidth,H=canvas.clientHeight;
    w.resize(W,H,Math.min(2,devicePixelRatio,Math.sqrt((coarse ? 1500000 : 4500000) / (W*H))));
    lens(modeFov);mark();
  }

  function hint() {
    const hint = $('#hint');
    const text = english
      ? walking
        ? coarse ? 'Drag to look · Swipe with two fingers to walk' : 'Drag to look · Scroll or use WASD to walk'
        : coarse ? 'Drag to orbit · Pinch to zoom · Tap twice to walk' : 'Drag to orbit · Scroll to zoom · Double-click to walk'
      : walking
        ? coarse ? '拖动环顾 · 双指滑动行走' : '拖动环顾 · 滚轮或 WASD 行走'
        : coarse ? '拖动旋转 · 双指缩放 · 双击地面行走' : '拖动旋转 · 滚轮缩放 · 双击地面行走';
    if (text !== hint.textContent) {
      hint.lang = english ? 'en' : 'zh-CN';
      hint.textContent = text;
      hint.getAnimations().forEach(animation => animation.currentTime = 0);
    }
  }
  function rotating(toggle) { rotation = toggle; }
  function lightNav(id) {
    const destination = atHome(id) || id === 15 ? 5 : outside.walking(id) ? id : 0;
    buttons.forEach(b => b.setAttribute('aria-pressed', +b.dataset.id === destination));
  }
  function activate(id){
    lightNav(id);
    mode=id;walking=outside.walking(id)||atHome(id);controls.enabled=!walking;
    if(walking)facing.setFromQuaternion(camera.quaternion,'YXZ');
    hint();
  }
  function setView(id,animate=true,spin=false,landing=false,entry=null){
    rotating(spin);drag=null;keys.clear();
    const [from,to,baseFov]=entry??(id===groveId?ctx.groveView():pts[id]),eye=V(from),look=V(to);
    // Pull back on narrow screens so both end columns remain in view.
    const narrow=id===6?clamp((1.35-camera.aspect)/.89,0,1):0;
    if(narrow)eye.lerp(V(schoolPortrait),narrow);
    outside.place(id,eye,look);
    const fov=baseFov+13*narrow;
    canvas.focus({preventScroll:true});
    if(!animate||reduce.matches||camera.position.distanceTo(eye)<.5||(!landing&&atHome(id)&&atHome(mode)&&camera.position.distanceTo(eye)<62)){
      if(animate&&!reduce.matches&&atHome(id)&&atHome(mode))canvas.animate([{opacity:.58},{opacity:1}],{duration:340});
      camera.position.copy(eye);controls.target.copy(look);camera.lookAt(look);
      moving=null;activate(id);lens(fov);mark();
    }else{
      let dist=camera.position.distanceTo(eye);
      if(id===5&&!landing&&dist>46){
        eye.fromArray(overhead[0]);look.fromArray(overhead[1]);
      }
      moving={id,eye,look,landing,fov:id===5&&!landing&&dist>46?overhead[2]:fov,next:id===5&&!landing&&dist>46,
        t0:performance.now(),duration:landing?1990:clamp(950+dist*5,1300,2480),
        from:camera.position.clone(),target:controls.target.clone(),startFov:modeFov,
        lift:landing?2.8:clamp(dist*.18,21,43)};
      lightNav(id);controls.enabled=false;
      walking=false;
    }
    if(spin)orbit=0;
  }

  function reveal(show) {
    hidden = !show;
    $('footer').hidden = hidden;
  }
  async function full(){
    try{
      if(document.fullscreenElement)await document.exitFullscreen();
      else if(document.documentElement.requestFullscreen)await document.documentElement.requestFullscreen();
      else reveal(hidden);
    }catch{reveal(hidden)}
  }
  function spin(){if(rotation){rotating(false);return}setView(0,true,true)}
  function safeOrbit(){
    const t=controls.target,p=camera.position;
    t.x=clamp(t.x,-300,300);t.z=clamp(t.z,-330,260);
    if(t.y<1)t.y=Math.max(t.y,ctx.ground(t.x,t.z));
    p.y=Math.max(ctx.ground(p.x,p.z)+1.6,p.y);
    for(const h of ctx.houses){
      const u=p.x-h.x,v=p.z-h.z;
      if(Math.abs(u*h.c-v*h.s)<h.w/2+.75 && Math.abs(v*h.c+u*h.s)<h.d/2+.8)
        p.y=Math.max(h.h+h.floor+1.1,p.y);
    }
    camera.lookAt(t);lens(modeFov);
  }
  function walkLook(){
    camera.quaternion.setFromEuler(facing);
    if(mode===14||!atHome(mode)){
      // Glance down as the water comes into view, leaving drag control intact.
      const [u,v]=family.local(camera.position);
      const weight=mode===14?1:outside.pondGlance(u,v);
      const ahead=camera.getWorldDirection(new Vector3());
      const alignment=family.s*ahead.z-family.c*ahead.x;
      camera.rotateX(-.23*weight*MathUtils.smoothstep(-u,6,14)*MathUtils.smoothstep(alignment,.35,.94));
    }
    const dir=camera.getWorldDirection(new Vector3());
    controls.target.copy(camera.position).addScaledVector(dir,9);mark();
  }
  function translate(x,z){
    const dir=camera.getWorldDirection(new Vector3());dir.y=0;dir.normalize();
    const side=new Vector3(-dir.z,0,dir.x),d=dir.multiplyScalar(z).addScaledVector(side,x);
    if(walking){
      const p=camera.position.clone().add(d);
      if(atHome(mode)){
        const [ox,oz]=family.local(camera.position);
        let [u,v]=family.local(p);
        if(mode===9){
          u=clamp(u,1.47,1.82);v=clamp(v,-8.94,-3.42);
          camera.position.fromArray(family.pos([u,4.16,v]));walkLook();return;
        }
        const [a,b]=walk([ox,oz],[u,v]);
        const [i,j]=atCourt(a,b), inCourt=b< -17.20&&j<9.36, onLane=b < -17.20&&!inCourt;
        let y=onLane?1.72:1.78;
        if(inCourt||(onLane&&j<11.69)){
          const courtY=1.86+.032*(1-MathUtils.smoothstep(i,-1.07,-.76));
          const laneY=1.78+.064*(1-MathUtils.smoothstep(j,courtLip-.12,courtLip+.12));
          // Keep the eye level steady over the continuous walk and blend
          // back to the court height away from both the walk and its turn.
          const away=MathUtils.smoothstep(laneStart-b,0,1.25)*MathUtils.smoothstep(j,courtLip,courtLip+1);
          y=MathUtils.lerp(courtY,laneY,MathUtils.smoothstep(a,6.8,7.55)*(1-away));
        }
        else if(a< -1.13&&!onLane){
          y+=.076*MathUtils.smoothstep(-a,1.13,1.82)-.136*MathUtils.smoothstep(-a,7.54,8.46);
        }else if(a>10.27&&b>0)y+=.108*MathUtils.smoothstep(a,10.3,10.79);
        else if(a>7.55&&b<0){
          const right=MathUtils.smoothstep(a,walkEdge-.14,walkEdge+.14);
          const left=(1-MathUtils.smoothstep(a,8.36,8.64))*MathUtils.smoothstep(b,laneEnd,laneEnd+.32);
          y+=.064*(left+right);
        }
        else if(!onLane&&b<0)y+=.072*MathUtils.smoothstep(Math.abs(a),.95,1.33);
        if(a< -9.36&&!onLane){
          const [x,,z]=family.pos([a,0,b]);
          y+=Math.max(ctx.surface(x,z)-family.floor,bankLevel(a));
        }
        const next=outside.leave(a,b)?groveId:inCourt?7:onLane?11:a< -8.12?14:mode===14&&a> -1.55?12:mode===7||mode===11?5:mode;
        if(mode!==next){mode=next;lightNav(mode)}
        camera.position.fromArray(family.pos([a,MathUtils.lerp(camera.position.y-family.floor,y,.30),b]));
        walkLook();return;
      }
      camera.position.fromArray(outside.move(camera.position,p));
      if(outside.enter(camera.position.x,camera.position.z)){mode=14;lightNav(mode)}
      walkLook();
    }else{
      controls.target.add(d);camera.position.add(d);controls.update();safeOrbit();mark();
    }
  }
  outside.bind(canvas,camera,()=>!walking&&!moving,
    stop=>setView(groveId,true,false,false,stop));
  controls.addEventListener('change',mark);
  controls.addEventListener('start',()=>rotating(false));
  canvas.addEventListener('pointerdown',e=>{
    if(hidden) reveal(true);
    rotating(false);
    if(!walking||moving)return;
    canvas.setPointerCapture(e.pointerId);
    if(!drag)drag={positions:new Map()};
    drag.positions.set(e.pointerId,[e.clientX,e.clientY]);
  });
  canvas.addEventListener('pointermove',e=>{
    if(!drag?.positions.has(e.pointerId))return;
    const old=drag.positions.get(e.pointerId),dx=e.clientX-old[0],dy=e.clientY-old[1];
    drag.positions.set(e.pointerId,[e.clientX,e.clientY]);
    if(drag.positions.size>1){translate(0,-dy*.017);return}
    facing.y+=dx*.004;
    facing.x=clamp(facing.x+dy*.004,-1.32,1.32);walkLook();
  });
  function release(e){
    if(!drag)return;
    drag.positions.delete(e.pointerId);
    if(!drag.positions.size)drag=null;
  }
  canvas.addEventListener('pointerup',release);canvas.addEventListener('pointercancel',release);
  canvas.addEventListener('wheel',e=>{
    if(walking){e.preventDefault();translate(0,clamp(-e.deltaY*.009,-1.25,1.25))}
  },{passive:false});
  canvas.addEventListener('contextmenu',e=>e.preventDefault());
  buttons.forEach(el=>el.addEventListener('click',()=>setView(+el.dataset.id)));
  window.addEventListener('keydown',e=>{
    if(e.altKey||e.ctrlKey||e.metaKey)return;
    if(e.code==='Space'&&e.target.tagName==='BUTTON'&&e.target.matches(':focus-visible'))return;
    if(e.key.startsWith('Arrow')||e.code==='Space')e.preventDefault();
    if(e.repeat)return;
    if(e.code==='KeyF')full();
    if(e.code==='KeyH')reveal(hidden);
    if(e.key==='Escape'){
      if(hidden)reveal(true);
      else if(rotation)rotating(false);
      else setView(0);
    }
    if(e.code==='KeyT')setView(groveId);
    if(e.code==='KeyG')setView(11);
    if(e.code==='KeyR')setView(13);
    if(e.code==='KeyJ')setView(12);
    if(e.code==='KeyP')setView(14);
    if(e.code==='KeyB')setView(15);
    if(e.code==='KeyM')setView(16);
    if(/^[0-9]$/.test(e.key))setView(e.key==='0'?9:+e.key-1);
    if(e.code==='Space')spin();
    if(/^(Arrow|Key[WASD])/.test(e.code))rotating(false);
    keys.add(e.code);
  });
  window.addEventListener('keyup',e=>keys.delete(e.code));
  window.addEventListener('blur',()=>{keys.clear();drag=null});
  window.addEventListener('resize',size);
  canvas.addEventListener('webglcontextrestored',()=>{renderer.shadowMap.needsUpdate=true;mark()});
  function frame(now){
    let dt=clamp((now-prev)/1000,0,.055);prev=now;
    if(moving){
      const m=moving,t=clamp((now-m.t0)/m.duration,0,1),f=smooth(t),flight=smooth(clamp(m.landing?(t-.061)/.585:(t-.17)/.66,0,1));
      camera.position.lerpVectors(m.from,m.eye,flight);
      camera.position.y=MathUtils.lerp(m.from.y,m.eye.y,f)+Math.sin(t*Math.PI)**2*m.lift;
      controls.target.lerpVectors(m.target,m.look,f);
      camera.lookAt(controls.target);lens(MathUtils.lerp(m.startFov,m.fov,f));
      if(t>=1){moving=null;if(m.next)setView(5,true,false,true);else {activate(m.id);lens(m.fov)}}
      mark();
    }else if(rotation){
      orbit+=dt*.070;
      const d=243-40*Math.sin(orbit*.5)**2;
      camera.position.set(Math.sin(orbit)*d,104+13*Math.sin(orbit*2),Math.cos(orbit)*d);
      controls.target.set(0,0,-5.246);camera.lookAt(controls.target);mark();
    }else if(keys.size){
      const pressed=(...list)=>Number(list.some(k=>keys.has(k)));
      const x=pressed('KeyD','ArrowRight')-pressed('KeyA','ArrowLeft');
      const z=pressed('KeyW','ArrowUp')-pressed('KeyS','ArrowDown');
      let speed=dt*(walking?2.4:clamp(camera.position.distanceTo(controls.target)*.31,3,63));
      if(pressed('ShiftLeft','ShiftRight'))speed*=2.4;
      if(x||z)translate(x*speed,z*speed);
    }
    if(walking&&outside.nearWater(camera.position)&&!moving&&!reduce.matches&&!document.hidden&&now-lastWater>62){
      dirty=true;lastWater=now;
    }
    if(dirty){if(!moving&&!walking&&!rotation)safeOrbit();w.render(undefined,true);dirty=false}
    requestAnimationFrame(frame);
  }

  const views = {
    '#home':5, '#school':6, '#porch':6, '#court':7, '#front':5, '#passage':11, '#junction':12,
    '#pond':14, '#bank':15, '#hillside':16, '#river':13, '#table':8, '#loft':9, '#yard':10, '#low':1,'#grove':groveId,'#lane':2,'#ponds':3
  };
  size();
  const openLocation = () => setView(views[location.hash] ?? 0, false);
  window.addEventListener('hashchange', openLocation);
  openLocation();
  w.render();
  if (english) {
    canvas.setAttribute('aria-label', 'Shuangluo Village, Longnan, in 3D');
    $('#nav').setAttribute('aria-label', 'View');
    buttons[0].title = 'Aerial view (1)';
    buttons[1].title = 'Go home (6)';
    buttons[0].setAttribute('aria-label', '鸟瞰 · Aerial view');
    buttons[1].setAttribute('aria-label', '回家 · Go home');
  }
  $('#controls').hidden = false;
  document.body.dataset.ready = 'true';
  setTimeout(() => $('#loading').remove(), 600);
  requestAnimationFrame(frame);
}

async function start() {
  if (!canvas.getContext('webgl2', {alpha:false, antialias:false, powerPreference:'high-performance'})) {
    showFallback(english ? 'The 3D view requires WebGL 2. Try a different browser.' : '请使用支持 WebGL 2 的浏览器打开三维场景。');
    return;
  }
  await prepare();
  main();
}
start().catch(error => {
  showFallback(english ? 'Could not load the 3D view. Please reload.' : '三维场景加载失败，请刷新页面。');
  console.error(error);
});
