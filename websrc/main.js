import * as client from './browser-client.js'
import {browserPredict} from './browser-predict.js'
const browser=document.body.dataset.mode==='browser'
import {World} from './scene.js'
import {robotPreview} from './upload.js'
import {createIcons,Box,GalleryHorizontalEnd,Bot,ScanLine,Download,ChevronDown,RotateCcw,House,ChevronRight,MoveHorizontal,Dices,SlidersHorizontal,Minus,Plus,Play,Scan,Route,Maximize,SkipBack,SkipForward,Repeat,X,Pause,CircleCheck,CircleX,ArrowRight,Hand,FileArchive,Images,Layers,ArrowUpRight,Upload,Eye,ChevronLeft,Camera,Package,FlaskConical,Warehouse,ClipboardCheck,ArrowDownToLine,Square,Info,ArrowLeftRight,ChartLine,Image,Activity,LoaderCircle} from 'lucide'
const icons={Box,GalleryHorizontalEnd,Bot,ScanLine,Download,ChevronDown,RotateCcw,House,ChevronRight,MoveHorizontal,Dices,SlidersHorizontal,Minus,Plus,Play,Scan,Route,Maximize,SkipBack,SkipForward,Repeat,X,Pause,CircleCheck,CircleX,ArrowRight,Hand,FileArchive,Images,Layers,ArrowUpRight,Upload,Eye,ChevronLeft,Camera,Package,FlaskConical,Warehouse,ClipboardCheck,ArrowDownToLine,Square,Info,ArrowLeftRight,ChartLine,Image,Activity,LoaderCircle}
const hosted=document.body.dataset.hosted==='true'
const paintIcons=()=>createIcons({icons})
const $=id=>document.getElementById(id)
const escape=s=>String(s??'').replace(/[<>"'&]/g,x=>({'<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;','&':'&amp;'}[x]))
const icon=s=>`<i data-lucide="${s}"></i>`
const cap=s=>s?String(s)[0].toUpperCase()+String(s).slice(1).replaceAll('_',' '):'—'
const ready=(b,txt=b?'Passed':'Failed')=>`<span class="${b?'pass':'fail'}">${icon(b?'circle-check':'circle-x')}${txt}</span>`
const act=(id,i,a,b)=>`<button class="action" id="${id}">${icon(i)}<span><strong>${a}</strong><small>${b}</small></span>${icon('chevron-right')}</button>`
const row=(l,r)=>`<div class="row"><span>${l}</span><code>${r}</code></div>`
const unit=(s)=>`<section class="unit">${s}</section>`
const nums=(a,x,u,b,y,v)=>`<div class="numbers"><div><span class="small">${a}</span><strong>${x} <small>${u}</small></strong></div><div><span class="small">${b}</span><strong>${y} <small>${v}</small></strong></div></div>`
const colors={red:'#dd4935',green:'#319970',blue:'#3479ca',yellow:'#f2be3d',orange:'#f38436',purple:'#8354cd',white:'#ffffff',black:'#333942',pink:'#e16c95',teal:'#189fa9',gray:'#a8aea9',brown:'#94603e'}
const examples=[
 ['Kitchen','A kitchen where a robot arm puts the red mug in the white bowl.'],
 ['Warehouse','Transfer the blue cylinder into the orange bin from right to left in a warehouse.'],
 ['Laboratory','In a lab, set a yellow block on a black pedestal.'],
 ['Warehouse','Place the green cube in a gray tray with four extra props in the warehouse.'],
 ['Kitchen','Move a teal mug weighing 450 g into a white bowl in the kitchen with friction 0.15.']]
const initial=examples[0][1]
let ep,active='example',all=[],index=0,playing=false,last=0,playStart=0,loop=true,tab='inspect',toastId,timer,busy=false,lastBatch=[],onClose,photoURL,viewToken=0,scaleMax,roomChanged=false
let world=new World(),has3D=true,pressure=false
const photos=document.createElement('canvas');$('viewport').append(photos)
let sheet=null
let access3d
async function request(url,body){
 if(browser)return client.request(url,body)
 const r=await fetch(url,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{})
 const d=await r.json();if(!r.ok)throw new Error(d.error||'Request failed')
 return d
}
function toast(msg,delay=3700){
 clearTimeout(toastId);$('toast').textContent=msg;$('toast').hidden=false;toastId=setTimeout(()=>$('toast').hidden=true,delay)
}
function show(title,body,width=500){
 if(onClose){onClose();onClose=null}
 stop();$('modal').style.width=width+'px';$('title').textContent=title;$('body').innerHTML=body
 if(!$('modal').open)$('modal').showModal()
 $('modal').scrollTop=0;paintIcons()
}
function close(){ $('modal').close() }
$('close').onclick=close
$('modal').onclose=()=>{if(onClose)onClose();onClose=null}
$('modal').onclick=e=>{if(e.target===$('modal')){let r=$('modal').getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)close()}}
function status(msg,error=false){$('jobText').textContent=msg;$('jobText').classList.toggle('bad',error)}
const panda=()=>!!ep?.links
const nameFor=r=>r.summary.kind?r.summary.robot:r.summary.mode==='keep_open'?'Open gripper':cap(r.config.color)+' '+r.config.object+' → '+r.config.goal
const titleFor=r=>r.summary.kind?r.summary.task:cap(r.config.room||'kitchen')+'  /  '+nameFor(r)
function config(){
 let c={grip:$('grip').value,prompt:$('prompt').value.trim(),room:$('room').value,direction:$('direction').value,seed:+$('seed').value,count:+$('count').value,distractors:+$('distractors').value,mass:+$('mass').value/1000,friction:+$('friction').value,variation:+$('variation').value/100}
 return c
}
function fill(c){
 $('prompt').value=c.prompt||initial
 $('grip').value=c.grip||'standard'
 $('room').value=c.room||'kitchen';$('direction').value=c.direction||'left_to_right'
 $('mass').value=Math.round((c.mass??.08)*10000)/10
 $('friction').value=c.friction??1.5;$('seed').value=c.seed??0;$('distractors').value=c.distractors??2
 $('variation').value=(c.variation??.6)*100;level();chips()
}
function level(){
 $('varLabel').value=$('variation').value+'%';$('variation').style.setProperty('--v',$('variation').value+'%')
}
let revise=0
async function chips(){
 const id=++revise, cfg=config()
 try{
  const c=await request('/api/parse',cfg)
  if(id!==revise)return
  const badge=(kind,clr)=>`<span><b style="background:${colors[clr]}"></b>${cap(clr)} ${kind}</span>`
  $('chips').innerHTML=badge(c.object,c.color)+icon('arrow-right')+badge(c.goal,c.goal_color)
  $('hint').className='small'
  if(c.room)$('room').value=c.room
  $('direction').value=c.direction
  $('distractors').value=c.distractors;$('mass').value=Math.round(1000*c.mass);$('friction').value=c.friction
  paintIcons()
 }catch(e){if(id!==revise)return;$('hint').className='small bad';$('hint').textContent=e.message;$('chips').textContent=''}
}
$('prompt').oninput=()=>{clearTimeout(timer);timer=setTimeout(chips,300)}
$('room').onchange=()=>{
 const r=$('room').value,t=$('prompt')
 if(/\b(?:kitchen|lab|laboratory|warehouse)\b/i.test(t.value))t.value=t.value.replace(/\b(?:kitchen|lab|laboratory|warehouse)\b/ig,r)
 else t.value=t.value.replace(/[. ]+$/,'')+' in a '+r+'.'
 chips()
}
$('direction').onchange=()=>{
 $('prompt').value=$('prompt').value.replace(/(?:from )?(?:right to (?:the )?left|left to (?:the )?right)/gi,$('direction').value.replaceAll('_',' '))
 chips()
}
$('mass').onchange=()=>{$('prompt').value=$('prompt').value.replace(/\d+(?:\.\d+)?\s*(grams?|g|kg)\b/i,$('mass').value+' g')}
$('friction').onchange=()=>{$('prompt').value=$('prompt').value.replace(/friction(?: of| is)? \d+(?:\.\d+)?/i,'friction '+$('friction').value)}
$('distractors').onchange=()=>{$('prompt').value=$('prompt').value.replace(/\b(no|zero|one|two|three|four|\d+) (?:extra |other )?(?:distractors?|objects?|props?)\b/i,$('distractors').value+' extra props')}
$('variation').oninput=level
$('dice').onclick=()=>$('seed').value=Math.floor(Math.random()*(browser?1000:100000))
$('reset').onclick=()=>{fill({});quantity(1);status('')}
function quantity(n){$('count').value=Math.max(1,Math.min(Math.trunc(n)||1,hosted||browser?3:12));$('generate').innerHTML=icon('play')+'Generate '+(+$('count').value===1?'episode':$('count').value+' episodes');paintIcons()}
$('dec').onclick=()=>quantity(Math.max(1,+$('count').value-1))
$('inc').onclick=()=>quantity(+$('count').value+1)
$('count').onchange=()=>quantity(+$('count').value)
$('examples').onclick=()=>{
 show('Task examples','<p>Pick a mug, block or cylinder and a bowl, tray, bin or pedestal. The parser recognizes these objects, colors, rooms and a single transfer.</p>'+examples.map(([where,task],i)=>act('sample'+i,['house','warehouse','flask-conical','warehouse','activity'][i],where+(i===4?' · Slip test':''),task)).join(''))
 examples.forEach(([room,prompt],i)=>$('sample'+i).onclick=()=>{fill({prompt});$('physics').open=i===4;close()})
}
async function refresh(){
 all=await request('/api/list');$('episodeCount').textContent=all.length
}
async function start(spec){
 if(busy){toast('An episode is still running.');return}
 busy=true;$('generate').disabled=true;stop()
 const photo=spec.kind==='photo',total=spec.count||1
 try{
  status('Preparing the scene…')
  let job
  if(browser){
   if(photo){
    const panel=$('photoResult')
    $('photoMessage').textContent='Projecting 81 frames…'
    job=await browserPredict(spec)
    const dispose=()=>{URL.revokeObjectURL(job.preview);URL.revokeObjectURL(job.download)}
    if(!$('modal').open||panel!==$('photoResult')){dispose();status('');return}
    onClose?.()
    onClose=dispose
   }else{
    const recording=['arm','mobile','humanoid'].includes(spec.kind)
    if(!recording&&!has3D)throw Error('New rollouts need WebGL 2. Recorded episodes include camera playback.')
    status(recording?'Loading recording…':'Running MuJoCo in this tab…')
    job=await client.run(spec)
   }
  }else{
  const {id}=await request('/api/start',spec)
  const begin=Date.now()
  do{
   await new Promise(r=>setTimeout(r,450))
   job=await request('/api/job/'+id)
   let text='Running '+Math.min(job.done+1,total)+' of '+total+' · '+Math.round((Date.now()-begin)/1000)+' s'
   status(text)
   if(photo&&$('photoMessage'))$('photoMessage').textContent='Projecting 81 frames…'
  }while(!['done','error'].includes(job.status))
  if(job.error)throw Error(job.error)
  }
  if(photo){
   status('')
   if($('photoResult')){$('photoMessage').textContent='81 frames · 128 × 128 · Virtual camera';$('photoResult').innerHTML=`<img alt="Projected animation" src="${job.preview}"><a class="btn wide" href="${job.download}" download="kinetic-frames.zip">Download PNGs and camera path</a>`}
  }else{
   lastBatch=job.ids;await refresh();await openEpisode(job.ids[0],false)
   status(browser ? ep.file?'Recording · '+ep.summary.fps+' Hz':`${job.passed} of ${total} passed · Last 12 runs kept in this tab` : `${job.passed} of ${total} passed · Saved in Episodes${hosted?' for 30 min':''}`)
   if(job.metrics?.forecast){let f=job.metrics.forecast;toast(`${f.rgb_exact?'Identical RGB replay':f.rgb_psnr_db.toFixed(2)+' dB vs original'} · ${(f.object_final_error_m*1000).toFixed(1)} mm final displacement`,6400)}
   else toast(job.passed===total?'Episode'+(total===1?'':'s')+' ready':'Completed with failed checks. Inspect Checks for details.')
   if(innerWidth<831)$('scene').scrollIntoView({block:'center'})
   play()
  }
 }catch(err){status(err.message,true);toast(err.message);if(photo&&$('photoMessage'))$('photoMessage').textContent=err.message}
 finally{busy=false;$('generate').disabled=false;if($('sendPhoto'))$('sendPhoto').disabled=false}
}
$('form').onsubmit=e=>{e.preventDefault();start({kind:'panda',...config()})}
function phaseName(i){const n=ep.scene?.phases?.[ep.phase?.[i]];return cap(n||'Run')}
function displayPanel(){
 let s=ep.summary,c=ep.config,p=panda(),html=''
 if(tab==='review'){
  let checks=Object.entries(s.checks||{}),passed=checks.filter(x=>x[1]).length
  html=unit(`<div class="line"><h3>Task outcome</h3>${ready(s.success)}</div><p>${escape(s.criterion||c.prompt)}</p><div class="small">${passed} of ${checks.length} checks passed</div>`)
  html+=unit('<h3>Acceptance checks</h3>'+checks.map(([key,b])=>`<div class="row"><span>${cap(key)}</span><span class="${b?'good':'bad'}">${icon(b?'circle-check':'circle-x')}</span></div>`).join(''))
  if(p)html+=unit(`<h3>Change the plan</h3><p>Replay the commands from the known initial physics state, or hold both fingers open. A new simulation is saved for each run.</p><button class="outline wide" id="replay">${icon('repeat')}Replay commands</button><button class="outline wide" id="keepOpen">${icon('hand')}Hold gripper open</button>`)
  if(p)html+=unit(`<h3>Controller comparison</h3><p>Run all three grips from this episode’s initial scene.</p><button class="outline wide" id="compareGrips">${icon('sliders-horizontal')}Compare grips</button>`)
  html+=unit(`<h3>Validation results</h3><button class="outline wide" id="testResults">${icon('chart-line')}View test runs</button>`)
 }else if(tab==='streams'){
  html=unit(`<h3>Episode data</h3>${row('Recording',(ep.size/1e6).toFixed(1)+' MB')}${row('Duration',s.duration.toFixed(2)+' s')}${row('Sample rate',s.fps+' Hz')}${p?row('Grip plan',cap(c.grip||'standard')):''}${row('Seed',c.seed)}<button class="outline wide" id="downloadData">${icon('download')}Export data</button>`)+unit('<h3>Channels</h3>'+Object.entries(ep.channels).map(([k,d])=>row(k,d.join('×'))).join(''))
 }else if(p){
  html=unit(`<div class="line"><h3>Task outcome</h3>${ready(s.success)}</div>${nums('Peak lift',(s.max_lift*1000).toFixed(1),'mm','Goal error',(s.goal_error*1000).toFixed(2),'mm')}`)
  html+=unit(`<div class="line"><h3>Grip force</h3><span class="small">Newtons</span></div><div class="keys"><span><i></i>Left<b id="fl"></b></span><span><i></i>Right<b id="fr"></b></span></div><canvas id="graph"></canvas>`)
  html+=unit(`<div class="line"><h3>Fingertip contact</h3><button id="units" class="chip" title="Toggle force or mean pressure per simulated pad cell"></button></div><div class="maps"><div><canvas id="leftMap" width="240" height="240"></canvas><span>Left pad</span></div><div><canvas id="rightMap" width="240" height="240"></canvas><span>Right pad</span></div></div><div class="scale"></div><div class="small spread"><span id="cellMin"></span><span>16 × 16</span><span id="cellMax"></span></div>`)
  html+=unit(`<div class="line"><h3>End effector</h3><span class="small">World</span></div>${row('Position (mm)','<span id="xyz"></span>')}${row('Jaw gap','<span id="gap"></span>')}${row('Object height','<span id="height"></span>')}`)
  html+=unit('<h3>Arm joints</h3>'+Array.from({length:7},(_,i)=>`<div class="row"><span>J${i+1}</span><div class="bar"><i id="bar${i}"></i></div><code id="j${i}"></code></div>`).join(''))
 }else{
  html=unit(`<div class="line"><h3>${escape(s.robot)}</h3>${ready(s.success)}</div><p>${escape(s.task)}</p>${row('Sample rate',s.fps+' Hz')}${row('Seed',s.seed)}`)+unit('<h3>Run metrics</h3>'+Object.entries(s.metrics||{}).map(([k,v])=>row(cap(k),typeof v==='number'?Number(v.toFixed(4)):escape(v))).join(''))+unit('<h3>Joint configuration</h3><div id="joints"></div>')
 }
 $('readouts').innerHTML=html
 for(const id of ['inspect','review','streams'])$(id).classList.toggle('active',id===tab)
 if($('cellMax')){
   function setUnits(){
    $('units').textContent=pressure?'kPa ⇄':'N / cell ⇄'
    $('cellMin').textContent=pressure?'0 kPa':'0 N'
    $('cellMax').textContent=pressure?(scaleMax*256000/306).toFixed(1)+' kPa':scaleMax.toFixed(2)+' N / cell'
   }
   setUnits()
   $('units').onclick=()=>{pressure=!pressure;setUnits();toast(pressure?'Estimated mean pressure over each 1.20 mm² cell.':'Simulated fingertip force in newtons per cell.')}
 }
 if($('downloadData'))$('downloadData').onclick=exports
 if($('compareGrips'))$('compareGrips').onclick=async function(){
  this.disabled=true
  try{
   const settings=Object.fromEntries(['prompt','seed','mass','friction','distractors','variation','direction','room'].map(k=>[k,c[k]]))
   const {plans}=await request('/api/v1/compare', settings)
   const results=Object.entries(plans).map(([name,plan])=>`
    <section class="grip"><div class="spread"><h3>${cap(name)}</h3>${ready(plan.success)}</div>
    <div class="track"><span style="width:${Math.min(100,plan.max_lift*600)}%"></span></div>
    ${row('Peak lift',(1000*plan.max_lift).toFixed(1)+' mm')}${row('Goal error',(1000*plan.goal_error).toFixed(2)+' mm')}
    ${row('Peak pad force',plan.peak_force.toFixed(2)+' N')}${row('Duration',plan.duration.toFixed(1)+' s')}
    ${plan.success?'':'<p>'+escape(cap(plan.reason))+'</p>'}</section>`).join('')
   show('Grip comparison',`<p>${escape(c.prompt)} · Seed ${c.seed} · ${(1000*c.mass).toFixed(1)} g · μ ${c.friction}</p><div class="matrix">${results}</div><p>Bars show peak lift on the same scale. All three simulations use the same layout and object. Precision slows the transfer and changes the finger servo gains. No episodes were saved.</p>`,676)
  }catch(e){toast(e.message)}finally{this.disabled=false}
 }
 if($('testResults'))$('testResults').onclick=evidence
 if($('replay'))$('replay').onclick=()=>start({kind:'replay',source:active})
 if($('keepOpen'))$('keepOpen').onclick=()=>start({kind:'keep_open',source:active})
 paintIcons();sensors()
}
for(const id of ['inspect','review','streams'])$(id).onclick=()=>{tab=id;displayPanel()}
function graph(){
 let canvas=$('graph'),w=canvas.clientWidth,h=canvas.clientHeight
 if(!w||!h)return
 canvas.width=w*2;canvas.height=h*2;const c=canvas.getContext('2d');c.scale(2,2)
 let max=Math.max(2,Math.ceil(ep.summary.peak_force/2)*2)
 const y=v=>h-9-(h-19)*v/max,x=i=>24+(w-29)*i/(ep.force.length-1)
 c.font='10px Mono';c.textAlign='right';c.lineWidth=1
 for(let i=0;i<3;i++){
   let val=max*i/2;c.fillStyle='#92909d';c.fillText(val,17,y(val)+3)
   c.strokeStyle='#eae9ee';c.beginPath();c.moveTo(24,y(val));c.lineTo(w,y(val));c.stroke()
 }
 for(let j=0;j<2;j++){
   let color=j?'#e99142':'#2559ed'
   c.beginPath();c.strokeStyle=color;c.lineWidth=j?1.6:2.3;c.setLineDash(j?[3,3]:[])
   ep.force.forEach((f,i)=>c.lineTo(x(i),y(f[j])))
   c.stroke();c.lineTo(x(ep.force.length-1),h-9);c.lineTo(24,h-9);c.fillStyle=color+'13';c.fill()
 }
 c.setLineDash([2,2]);c.strokeStyle='#777183';c.lineWidth=1;c.beginPath();c.moveTo(x(index),1);c.lineTo(x(index),h-5);c.stroke()
 for(let j=0;j<2;j++){c.fillStyle=j?'#e99142':'#2559ed';c.beginPath();c.arc(x(index),y(ep.force[index][j]),j?2:3.5,0,Math.PI*2);c.fill()}
}
const palette=[[49,44,73],[96,57,175],[154,99,240],[246,115,160],[255,201,111],[255,248,201]]
function map(id,m){
 const c=$(id).getContext('2d')
 c.fillStyle='#1c192b';c.fillRect(0,0,240,240)
 for(let i=0;i<16;i++)for(let j=0;j<16;j++){
   const t=Math.min(4.9999,m[i][j]*5/scaleMax),k=Math.floor(t),a=palette[k],b=palette[k+1]
   c.fillStyle='rgb('+a.map((v,l)=>v+(b[l]-v)*(t-k)).join(',')+')'
   c.fillRect(9+j*14,9+i*14,12,12)
 }
}
function sensors(){
 if(tab!=='inspect'||!ep)return
 const joints=ep.qpos[index]
 if(!panda()){$('joints').innerHTML=joints.map((v,j)=>row('q'+j,v.toFixed(4))).join('');return}
 const f=ep.force[index]
 $('fl').textContent=f[0].toFixed(2);$('fr').textContent=f[1].toFixed(2)
 graph();map('leftMap',ep.tactile[index][0]);map('rightMap',ep.tactile[index][1])
 $('xyz').textContent=ep.tcp[index].slice(0,3).map(v=>Math.round(v*1000)).join(' / ')
 $('gap').textContent=((joints[7]+joints[8])*1000).toFixed(1)+' mm'
 $('height').textContent=(ep.objects[index][0][2]*1000).toFixed(1)+' mm'
 const ranges=[[-2.897,2.897],[-1.763,1.763],[-2.897,2.897],[-3.072,-.07],[-2.897,2.897],[-.018,3.752],[-2.897,2.897]]
 for(let j=0;j<7;j++){const [lo,hi]=ranges[j];$('bar'+j).style.width=(100*(joints[j]-lo)/(hi-lo))+'%';$('j'+j).textContent=(joints[j]*180/Math.PI).toFixed(1)+'°'}
}
function paintPhoto(){
 if(!sheet)return
 const [n,h,w]=ep.channels[$('view').value],cols=Math.ceil(Math.sqrt(n))
 const W=$('viewport').clientWidth,H=$('viewport').clientHeight,r=Math.min(W/w,H/h),f=Math.min(2,devicePixelRatio)
 photos.width=W*f;photos.height=H*f
 const ctx=photos.getContext('2d');ctx.scale(f,f)
 ctx.fillStyle='#211f29';ctx.fillRect(0,0,W,H);ctx.imageSmoothingQuality='high'
 ctx.drawImage(sheet,index%cols*w,Math.floor(index/cols)*h,w,h,(W-r*w)/2,(H-r*h)/2,w*r,h*r)
}
async function view(){
 let id=++viewToken,v=$('view').value,three=v==='orbit'
 sheet=null
 photos.style.display=three?'none':'block'
 if(world.canvas)world.canvas.style.display=three?'block':'none'
 $('trace').hidden=$('fit').hidden=!three
 $('sceneNote').textContent=three?'Drag to orbit · Scroll to zoom':v==='depth'?'Depth · yellow is near':v==='segmentation'?'Instance labels':`Simulator RGB · ${ep.channels[v][2]} × ${ep.channels[v][1]}`
 if(three){$('loading').hidden=true;world.update(index);return}
 $('loading').hidden=false;$('loading').textContent='Loading camera…'
 let img=new window.Image()
 img.src=browser?'/episodes/'+active+'-'+v+'.jpg':'/api/stream/'+active+'?view='+v
 try{await img.decode();if(id!==viewToken)return;sheet=img;$('loading').hidden=true;paintPhoto()}
 catch(e){if(id===viewToken)$('loading').textContent='Camera unavailable'}
}
$('view').onchange=view
async function openEpisode(key,apply=true){
 stop();$('loading').hidden=false;$('loading').textContent='Loading episode…'
 let d=await request('/api/episode/'+key)
 await access3d;active=key;ep=d
 if(panda()&&apply){fill(ep.config);quantity(1)}
 if(panda()&&has3D)world.load(ep)
 index=key==='example'?74:0
 $('trace').classList.remove('on')
 const options={orbit:'3D view',rgb:'Front RGB',wrist_rgb:'Wrist RGB',robot_rgb:'Onboard RGB',depth:'Depth',segmentation:'Masks'}
 $('view').innerHTML=Object.entries(options).filter(([k])=>k==='orbit'?panda()&&has3D:ep.channels[k]).map(([k,v])=>`<option value="${k}">${v}</option>`).join('')
 $('episodeName').textContent=titleFor(ep)
 $('time').max=ep.summary.frames-1
 $('totalTime').textContent=' / '+ep.summary.duration.toFixed(2)+'s'
 scaleMax=.01
 if(panda())for(let a of ep.tactile)for(let b of a)for(let r of b)scaleMax=Math.max(scaleMax,...r)
 let phases=[]
 for(let i=0;i<ep.summary.frames;i++){
   let l=phaseName(i)
   if(phases.at(-1)?.name!==l)phases.push({name:l,n:0})
   phases.at(-1).n++
 }
 $('segments').innerHTML=phases.map(p=>`<i style="flex:${p.n}" title="${escape(p.name)}"></i>`).join('')
 tab='inspect';displayPanel();await view();seek(index)
}
function seek(n){
 if(!ep)return
 index=Math.max(0,Math.min(Math.round(n),ep.summary.frames-1))
 $('time').value=index
 const pct=100*index/(ep.summary.frames-1)+'%'
 $('head').style.left=pct;$('shade').style.width=pct
 $('currentTime').textContent=Number(ep.time[index]).toFixed(2)+'s'
 $('frameLabel').textContent=`Frame ${String(index+1).padStart(3,'0')} / ${ep.summary.frames}`
 $('phase').textContent=phaseName(index)
 if($('view').value==='orbit'&&has3D)world.update(index);else paintPhoto()
 sensors()
}
function stop(){
 if(!playing)return
 cancelAnimationFrame(last);playing=false;$('play').innerHTML=icon('play');paintIcons()
}
function play(){
 if(!ep)return
 if(playing)return stop()
 if(index===ep.summary.frames-1)seek(0)
 playing=true;$('play').innerHTML=icon('pause');paintIcons()
 let fps=ep.summary.fps*Number($('speed').value)
 playStart=performance.now()-index*1000/fps
 function tick(t){
   if(!playing)return
   let i=Math.floor((t-playStart)*fps/1000)
   if(i>=ep.summary.frames){if(!loop){seek(ep.summary.frames-1);return stop()}i=0;playStart=t}
   if(i!==index)seek(i)
   last=requestAnimationFrame(tick)
 }
 last=requestAnimationFrame(tick)
}
$('time').oninput=()=>{stop();seek(+$('time').value)}
$('prev').onclick=()=>{stop();seek(index-1)}
$('next').onclick=()=>{stop();seek(index+1)}
$('play').onclick=play
$('speed').onchange=()=>{if(playing){stop();play()}}
$('loop').onclick=()=>{loop=!loop;$('loop').classList.toggle('on',loop)}
$('trace').onclick=()=>{world.path.visible=!world.path.visible;$('trace').classList.toggle('on',world.path.visible);world.paint()}
$('fit').onclick=()=>world.fit()
$('fullscreen').onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await document.querySelector('.viewer').requestFullscreen()}catch{toast('Full screen is unavailable in this browser.')}}
window.addEventListener('resize',()=>{if(!ep)return;sensors();paintPhoto()})
document.addEventListener('keydown',e=>{
 if($('modal').open||e.target.matches('input,textarea,select')||e.altKey||e.ctrlKey||e.metaKey)return
 if(e.key===' '){e.preventDefault();play()}
 if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();stop();seek(index+(e.key==='ArrowLeft'?-1:1))}
})
function library(){
 let html=all.map((r,i)=>act('entry'+i,r.summary.kind?'bot':'box',escape(titleFor(r))+(active===r.id?' · Active':''),`${r.id==='example'||r.id==='open'?'Demo · ':''}Seed ${r.config.seed} · ${r.summary.frames} frames · ${r.summary.success?'Passed':'Failed'} · ${(r.size/1e6).toFixed(1)} MB`)).join('')
 show('Episodes',html||'<p>No episodes yet.</p>',560)
 all.forEach((r,i)=>$('entry'+i).onclick=async()=>{close();await openEpisode(r.id);if(r.summary.kind)play()})
}
$('library').onclick=library
$('workspace').onclick=async()=>{if(!panda())await openEpisode('example');else $('scene').scrollIntoView({block:'center',behavior:'smooth'})}
async function exports(){
 if(browser){
  const link=URL.createObjectURL(new Blob([JSON.stringify(ep)],{type:'application/json'}))
  const file=ep.file?`<a class="action" href="https://huggingface.co/datasets/rizamohamed/kinetic-episodes/resolve/main/data/${encodeURIComponent(ep.file)}?download=true" target="_blank" rel="noopener">${icon('file-archive')}<span><strong>Original HDF5 recording</strong><small>Full resolution sensors · ${(ep.size/1e6).toFixed(1)} MB</small></span>${icon('download')}</a>`:''
  show('Export data',`<p>${escape(titleFor(ep))} · ${ep.summary.frames} frames · ${ep.summary.fps} Hz</p>
   <a class="action" href="${link}" download="kinetic-${active}.json">${icon('download')}<span><strong>Trajectory JSON</strong><small>Configuration, state and metrics · No camera pixels</small></span>${icon('download')}</a>
   ${file}<a class="action" href="https://huggingface.co/datasets/rizamohamed/kinetic-episodes" target="_blank" rel="noopener">${icon('layers')}<span><strong>Browse 12 recordings</strong><small>Hugging Face · RGB-D and robot state</small></span>${icon('arrow-up-right')}</a>`)
  onClose=()=>URL.revokeObjectURL(link)
  return
 }
 const ids=lastBatch.includes(active)?lastBatch:[active]
 const select=ids.filter(k=>all.find(r=>r.id===k)?.summary.success)
 const choices=ids.length>1?`<div class="labelRow"><label for="which">Selection</label></div><div class="select">${icon('layers')}<select id="which"><option value="current">Current episode</option><option value="all">Last batch (${ids.length})</option>${select.length?'<option value="passed">Passing only ('+select.length+')</option>':''}</select>${icon('chevron-down')}</div><hr>`:''
 show('Export data',`<p>${escape(titleFor(ep))} · ${ep.summary.frames} frames · ${ep.summary.fps} Hz</p>${choices}<a class="action" id="h5" href="/api/file/${active}">${icon('file-archive')}<span><strong>HDF5 recording</strong><small>Full camera streams, state and action channels with the recorded test results.</small></span>${icon('download')}</a>${panda()?`<a class="action" id="lr" href="/api/lerobot?ids=${active}">${icon('layers')}<span><strong>LeRobot v3</strong><small>Local Parquet dataset with lossless RGB, wrist images, depth, actions and touch.</small></span>${icon('download')}</a>`:''}<p id="exportNote">${ep.summary.success?'':'The current episode failed one or more checks. Its outcome is included in the data.'}</p>`)
 if($('which'))$('which').onchange=()=>{
   const ids2={current:[active],passed:select,all:ids}[$('which').value]
   $('h5').href=ids2.length===1?'/api/file/'+ids2[0]:'/api/archive?ids='+ids2.join(',')
   $('lr').href='/api/lerobot?ids='+ids2.join(',')
   $('exportNote').textContent=ids2.length+' episodes selected. '+ids2.filter(id=>!all.find(r=>r.id===id)?.summary.success).length+' failed.'
 }
 if($('lr'))$('lr').onclick=()=>$('exportNote').textContent='Preparing the dataset. Your browser will start the download when it is ready.'
}
$('export').onclick=exports
function robots(){
 show('Robot library',(browser?'<p>The Panda simulates your prompt in this tab. Select any other robot to play a recorded physics test.</p>':'<p>The Panda follows the workspace prompt. Each additional robot runs its own physics test using the chosen seed.</p>')+
 act('panda','hand','Franka Panda','Pick and place · 7 arm joints and 2 gripper slides')+
 act('arm','bot','SO-101','Press two spring-loaded buttons in order')+
 act('mobile','route','Differential-drive rover','Navigate around a central obstacle')+
 act('humanoid','activity','Simplified biped','Reach the target while maintaining balance')+
 act('upload','upload','Preview your robot','Embedded GLB or primitive URDF · Visualization only')+
 '<p class="small">Use Episodes to return to a previous run.</p>',530)
 $('panda').onclick=()=>{close();if(!panda())openEpisode('example')}
 for(const kind of ['arm','mobile','humanoid'])$(kind).onclick=()=>{close();start({kind,seed:+$('seed').value})}
 $('upload').onclick=()=>{
  show('Preview a robot','<p>Choose a self-contained GLB or a URDF with primitive geometry. This viewer shows the default pose. It does not simulate uploaded robots or fetch linked meshes.</p><input type="file" id="file" accept=".urdf,.glb"><div id="custom"></div><p id="fileInfo">Files stay in this browser.</p>')
  let destroy
  $('file').onchange=async()=>{
   if(destroy)destroy()
   try{destroy=await robotPreview($('file').files[0],$('custom'),$('fileInfo'))}catch(e){$('fileInfo').textContent=e.message}
  }
  onClose=()=>destroy?.()
 }
}
$('robotLab').onclick=$('robotPick').onclick=robots
function predictor(){
 show('Predict a camera move',`<p>Start from one photo. The renderer uses assumed camera calibration and a static scene. It can warp visible surfaces and approximate newly exposed regions.</p><input type="file" accept="image/jpeg,image/png,image/webp" id="fromPhoto">
 <div class="pair"><label>Camera path<div class="select">${icon('route')}<select id="route"><option value="pan">Pan</option><option value="orbit">Arc</option><option value="push">Push in</option><option value="tilt">Tilt</option></select>${icon('chevron-down')}</div></label><label>Renderer<div class="select">${icon('scan')}<select id="engine"><option value="parallax">Parallax</option><option value="geometry">Five planes</option><option value="sprint">Sprint CPU</option><option value="rapid">Rapid CPU</option></select>${icon('chevron-down')}</div></label></div>
 <div class="pair"><label for="amount">Motion</label><input type="range" id="amount" min="5" max="100" value="55"></div>
 <button id="sendPhoto" class="primary wide">${icon('play')}Project camera path</button><p id="photoMessage">A 128 × 128 preview with 81 output frames. ${hosted?'Processed on a shared server. Use a non-sensitive image only.':'Choose a local image up to 11 MB.'}</p><div id="photoResult"></div>`)
 if(browser){
  $('engine').innerHTML='<option value="layers">Depth layers</option><option value="plane">Single plane</option>'
  $('photoMessage').textContent='Local projection · 81 frames at 128 × 128. Your photo stays in this tab.'
 }
 $('sendPhoto').onclick=async()=>{
  const file=$('fromPhoto').files[0]
  if(busy||!file||file.size>11000000){$('photoMessage').textContent=busy?'Wait for the current simulation to finish.':'Choose a photo up to 11 MB.';return}
  $('sendPhoto').disabled=true
  const reader=new FileReader()
  const button=$('sendPhoto')
  reader.onerror=()=>{button.disabled=false;toast('Unable to read this file.')}
  reader.onload=()=>{if($('modal').open&&button===$('sendPhoto'))start({kind:'photo',image:reader.result.split(',')[1],route:$('route').value,amount:+$('amount').value/100,mode:$('engine').value})}
  reader.readAsDataURL(file)
 }
}
$('predict').onclick=predictor
async function evidence(){
 const stats=await request('/api/evidence'),e=stats.example.open_metrics
 show('Validation results',`<a class="action" target="_blank" rel="noopener" href="/guide.html">${icon('box')}<span><strong>kinetic · technical guide</strong><small>Methods, evidence and API</small></span>${icon('arrow-right')}</a><a class="action" target="_blank" rel="noopener" href="/results.html">${icon('chart-line')}<span><strong>Parallax · clip explorer</strong><small>Inspect every score against its own baseline</small></span>${icon('arrow-right')}</a><a class="action" target="_blank" rel="noopener" href="/benchmark.html">${icon('scan-line')}<span><strong>MemoBench · 360 clips</strong><small>Sprint · 128 × 128 results</small></span>${icon('arrow-right')}</a><hr><h3>Franka Panda · Standard grip</h3>
 <p>Physics-only trials used 1,000 seeds twice with the same layout and motion plan. Each run had to grasp, lift, release and settle the object upright inside its goal.</p>
 <a class="action" href="/api/standard.csv">${icon('clipboard-check')}<span><strong>${stats.standard.successes} / 1,000 standard trials passed</strong><small>40–140 g · Friction 0.8–1.8 · Download CSV</small></span>${icon('download')}</a>
 <a class="action" href="/api/stress.csv">${icon('activity')}<span><strong>${stats.stress.successes} / 1,000 stress trials passed</strong><small>180–450 g · Friction 0.1–0.65 · Download CSV</small></span>${icon('download')}</a>
 <hr><h3>Precision · Fresh stress test</h3>
 <a class="action" href="/api/v1/fresh.csv">${icon('hand')}<span><strong>1,000 / 1,000 placements</strong><small>14.3 s · Firm 998 · Standard 793 · Paired CSV</small></span>${icon('download')}</a>
 <hr><h3>Firm grip · Same layouts</h3>
 <p>Firm moves more slowly with stronger jaw preload. Switching to this plan recovered 210 of the 211 failed stress attempts. One cylinder still slipped. On 1,000 fresh stress layouts, Standard passed 775 and Firm passed 998. Simulated contact can produce high speeds. These results apply to simulation only.</p>
 <a class="action" href="/api/firm-stress.csv">${icon('hand')}<span><strong>999 / 1,000 stress trials passed</strong><small>11.2 s per episode · Download paired CSV</small></span>${icon('download')}</a>
 <hr><h3>When a high image score hides a failed grasp</h3>
 <p>The open gripper misses the mug by ${(100*e.forecast.object_final_error_m).toFixed(1)} cm. Its video still scores ${e.forecast.rgb_psnr_db.toFixed(2)} dB against the successful run, compared with ${e.frozen.rgb_psnr_db.toFixed(2)} dB for a static image. Both tests use the same simulator and exclude the starting frame.</p>
 <div class="modalButtons"><button class="outline" id="success">Play successful grasp</button><button class="outline" id="miss">Play open gripper</button></div>
 <hr><h3>3D memory on return</h3>
 <p>24 simulated scenes with calibrated color and depth. Remembering the earlier views reduced overall pixel error, but the old location of a moved object sometimes remained visible. These are local tests with known physics.</p>
 <img src="${browser?'/doc-revisit.png':'/api/memory'}" alt="Revisit test with and without memory" style="width:100%;border-radius:8px"><a class="btn wide" href="/api/memory.csv">Download 96 comparisons</a>`,640)
 if(browser){
  const m=$('body')
  for(const el of m.querySelectorAll('[href^="/api/"]'))el.href='/'+el.getAttribute('href').split('/').at(-1)
  const research=m.querySelector('a[href="/benchmark.html"]')
  research.href='https://rizamohamed.com/kinetic/'
  research.querySelector('strong').textContent='Kinetic research'
  research.querySelector('small').textContent='Methods, paired tests and limitations'
 }
 for(let [id,key] of [['success','example'],['miss','open']])$(id).onclick=async()=>{close();await openEpisode(key);seek(0);play()}
}
$('evidence').onclick=evidence
async function init(){
 if(browser){
  $('hint').textContent='Simulate in this tab. Open Episodes for RGB-D recordings.'
  $('seed').max=999;$('count').max=3
 }
 paintIcons()
 access3d=world.init($('viewport')).catch(e=>{has3D=false;console.warn('Orbit view unavailable',e);toast('Showing recorded RGB. Orbit mode needs WebGL 2.')})
 try{await Promise.all([refresh(),openEpisode('example')])}catch(e){console.error(e);$('loading').hidden=false;$('loading').textContent=e.message}
}
init()
