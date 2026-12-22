import * as T from 'three'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js'
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js'
import {mergeGeometries} from 'three/addons/utils/BufferGeometryUtils.js'
const V=(...a)=>new T.Vector3(...a),PI=Math.PI
const surface=(color,roughness=.58,metalness=.04)=>new T.MeshStandardMaterial({color,roughness,metalness})
function mesh(p,g,m,x=0,y=0,z=0){
 const a=new T.Mesh(g,m.isMaterial?m:surface(m))
 a.position.set(x,y,z);a.receiveShadow=true;a.castShadow=true;p.add(a);return a
}
function group(parent,...pos){const a=new T.Group();parent.add(a);if(pos.length)a.position.set(...pos);return a}
function box(p,s,d,c,r=0){return mesh(p,r?new RoundedBoxGeometry(...s,2,r):new T.BoxGeometry(...s),c,...d)}
function cyl(p,r,h,d,c,t=r){const o=mesh(p,new T.CylinderGeometry(t,r,h,40),c,...d);o.rotation.x=PI/2;return o}
function sphere(p,s,d,c){const a=mesh(p,new T.SphereGeometry(1,18,14),c,...d);a.scale.set(...s);return a}
function random(seed){return ()=>((seed=(1664525*seed+1013904223)>>>0)/4294967296)}
function topSurface(room){
 const canvas=document.createElement('canvas');canvas.width=canvas.height=1024
 const ctx=canvas.getContext('2d'),rng=random(124)
 ctx.fillStyle=room==='lab'?'#245851':room==='warehouse'?'#858e95':'#d7b28b'
 ctx.fillRect(0,0,1024,1024)
 if(room==='kitchen'){
  for(let y=0;y<1024;y+=64){
   ctx.fillStyle='rgba(94,48,17,'+(rng()*.085)+')';ctx.fillRect(0,y,1024,64)
   ctx.fillStyle='#6e4e3022';ctx.fillRect(0,y,1024,1)
   for(let i=0;i<205;i++){
    let v=y+rng()*64;if(v<y+1||v>y+63)continue
    let x=rng()*1200-300,l=30+rng()*500,j=rng()*3
    ctx.strokeStyle=rng()<.48?'#5f301215':'#ffebcc32';ctx.lineWidth=.25+rng()*.8;ctx.beginPath();ctx.moveTo(x,v)
    ctx.bezierCurveTo(x+l*.33,v-j,x+l*.66,v+j,x+l,v);ctx.stroke()
   }
  }
 }else if(room==='lab'){
  ctx.fillStyle='#c9fae35a'
  for(let k=0;k<=40;k++){const at=k*25.6;ctx.fillRect(at,0,1,1024);ctx.fillRect(0,at,1024,1)}
 }else{
  for(let i=0;i<1024;i++){ctx.fillStyle='rgba(26,35,42,'+rng()*.075+')';ctx.fillRect(0,i,1024,.7)}
  for(let edge of [18,983]){ctx.fillStyle='#f1ae40';ctx.fillRect(0,edge,1024,22);ctx.fillStyle='#313943'
   for(let i=-30;i<1024;i+=50){ctx.beginPath();ctx.moveTo(i,edge);ctx.lineTo(i+25,edge);ctx.lineTo(i+45,edge+22);ctx.lineTo(i+20,edge+22);ctx.fill()}}
 }
 const texture=new T.CanvasTexture(canvas);texture.colorSpace=T.SRGBColorSpace;texture.anisotropy=8
 const mat=surface(0xffffff,.68);mat.map=texture;return mat
}
function shade(p,w,x,y,z,alpha=.45){
 let c=document.createElement('canvas');c.width=c.height=128
 let ctx=c.getContext('2d'),gradient=ctx.createRadialGradient(64,64,1,64,64,64)
 gradient.addColorStop(0,'#261812');gradient.addColorStop(.48,'#261812ab');gradient.addColorStop(1,'#26181200')
 ctx.fillStyle=gradient;ctx.fillRect(0,0,128,128)
 let s=mesh(p,new T.PlaneGeometry(w,w),new T.MeshBasicMaterial({map:new T.CanvasTexture(c),transparent:true,opacity:alpha,depthWrite:false}),x,y,z)
 s.castShadow=s.receiveShadow=false;return s
}
function prop(p,obj){
 let g=group(p),[w,d,h]=obj.size,r=w/2
 let mat=surface(obj.hex,.29,.035)
 if(['mug','bowl'].includes(obj.kind)){
  const b=obj.kind==='bowl',t=b?.006:.003
  let profile=[[0,-h/2],[r-.006,-h/2],[r-.002,-h/2+.0015],[r,-h/2+.005],[r,h/2-.0012],[r-.001,h/2],[r-t+.0007,h/2],[r-t,h/2-.001],[r-t,-h/2+t+.003],[r-t-.002,-h/2+t],[0,-h/2+t]]
  const body=mesh(g,new T.LatheGeometry(profile.map(([x,y])=>new T.Vector2(x,y)),64),mat);body.rotation.x=PI/2
  if(!b){
   let curve=new T.CatmullRomCurve3([[.024,0,.018],[.042,0,.018],[.049,0,.01],[.049,0,-.008],[.042,0,-.016],[.024,0,-.017]].map(v=>V(...v)))
   mesh(g,new T.TubeGeometry(curve,28,.0035,10,false),mat)
  }
  shade(g,w*1.1,0,0,-h/2+t+.00025,.2)
 }else if(obj.kind==='tray'||obj.kind==='bin'){
  box(g,[w,d,.006],[0,0,.003-h/2],mat,.002)
  for(let s of [-1,1]){
   box(g,[w,.006,h],[0,s*(d-.006)/2,0],mat,.0018)
   box(g,[.006,d-.012,h],[s*(w-.006)/2,0,0],mat,.0018)
  }
 }else if(obj.kind==='cylinder'){cyl(g,r,h,[0,0,0],mat)}
 else box(g,obj.size,[0,0,0],mat,.002)
 const shadow=shade(p,w*1.7,0,0,.0006,.3)
 return {g,shadow,h}
}
function plant(p,x,y,z,k=1){
 let s=group(p,x,y,z);s.scale.setScalar(k)
 cyl(s,.044,.092,[0,0,.046],surface(0xdca178,.7),.058)
 cyl(s,.059,.009,[0,0,.09],0xd5916b)
 cyl(s,.054,.004,[0,0,.095],0x584032)
 let rng=random(5)
 for(let i=0;i<28;i++){
   let a=rng()*PI*2,l=.025+rng()*.081,h=.094+rng()*.084
   let stem=new T.CatmullRomCurve3([V(0,0,.094),V(l*.3*Math.cos(a),l*.3*Math.sin(a),h+.012),V(l*Math.cos(a),l*Math.sin(a),h)])
   mesh(s,new T.TubeGeometry(stem,8,.0017,4,false),0x45613a)
   let leaf=sphere(s,[.015,.039,.006],[l*Math.cos(a),l*Math.sin(a),h],[0x578045,0x426739,0x51753c,0x709057][i%4]);leaf.rotation.order='ZXY';leaf.rotation.z=a-PI/2;leaf.rotation.x=rng()- .6
 }
}
function kitchen(p){
 const c=0xe3dfd1,iron=surface(0x343639,.44,.41),oak=surface(0xc89b68,.6),ceramic=surface(0xfaf5e7,.34),sage=surface(0x829282,.62)
 box(p,[.04,4.2,3],[-.512,0,.38],0xbcbcb2)
 for(let row=0;row<7;row++) for(let i=-9;i<=9;i++){
   box(p,[.014,.218,.106],[-.493,i*.222+.11*(row%2),.055+.110*row],row%3===0?0xe8e6dd:0xf2efe7,.002)
 }
 box(p,[.36,4,.054],[-.335,0,-.027],0xe0ddd2,.005)
 for(let i=-4;i<=4;i++){
  box(p,[.5,.438,.73],[-.411,i*.44,-.42],sage,.004)
  box(p,[.03,.18,.012],[-.147,i*.44,-.102],iron,.004)
 }
 for(let i=-5;i<=5;i++){
  box(p,[.23,.356,.59],[-.362,i*.36,1.02],c,.006)
  box(p,[.024,.012,.108],[-.236,i*.36-.14,.817],iron,.004)
 }
 // Strip shelf, stoneware, pantry jars and books.
 box(p,[.176,3.3,.028],[-.399,0,.438],oak,.004)
 for(let y of [-1.25,-.57,.29,1.14])box(p,[.12,.019,.042],[-.425,y,.405],iron)
 for(let i=0;i<6;i++){
  let y=.20+i*.116,h=.098+(i%3)*.034
  cyl(p,.043,h,[-.385,y,.451+h*.5],i%3===0?0x526d67:ceramic)
  cyl(p,.044,.013,[-.385,y,.453+h],oak)
 }
 for(let i=0;i<4;i++){
  let y=-.53+i*.055
  box(p,[.117,.046,.155+i*.011],[-.39,y,.53+.0055*i],[0xb26037,0x698687,0x9c9f72,0xe2be90][i],.004)
 }
 for(let y of [-.68,.75,1.14]){
   let a=box(p,[.026,.184,.26],[-.441,y,.134],oak,.012)
   a.rotation.y=-.12
 }
 plant(p,-.288,.468,.002,1.28);plant(p,-.333,-.12,.451,.89)
 for(let y of [-.325,-.23]){
   cyl(p,.036,.16,[-.345,y,.08],y<-.3?0x526059:ceramic)
   cyl(p,.02,.05,[-.345,y,.18],oak)
 }
 // Sideboard, bright window and a recessed range.
 const y=1.46
 box(p,[3,.06,2.6],[.67,y,.22],0xeee9dd)
 box(p,[1.63,.045,1.28],[.585,y-.06,.657],new T.MeshBasicMaterial({color:0xeef9ff}))
 for(let z of [0,.65,1.3])box(p,[1.72,.068,.034],[.58,y-.095,z],0xfffbf5)
 for(let x of [-.27,.29,.86,1.42])box(p,[.037,.07,1.32],[x,y-.097,.65],0xfffbf5)
 box(p,[2.1,.39,.046],[.7,1.24,-.024],0xecebe4,.005)
 for(let i=0;i<6;i++)for(let j=0;j<3;j++){
   box(p,[.376,.35,.221],[-.19+i*.38,1.252,-.165-j*.229],sage,.004)
   box(p,[.174,.02,.01],[-.19+i*.38,1.065,-.116-j*.229],iron,.003)
 }
 plant(p,.27,1.23,0,1.85)
 for(let i=0;i<2;i++){
   let z=i*.074
   cyl(p,.086,.071,[.63,1.22,z+.036],i===1?ceramic:0x4a5558,.098)
   cyl(p,.1,.008,[.63,1.22,z+.071],iron)
 }
}
function otherRoom(p,room){
 if(room==='lab'){
  box(p,[.03,4,2.9],[-.48,0,.22],0xc7d3d4)
  box(p,[.35,3.6,.055],[-.32,0,-.025],0x5b636b)
  for(let i=-4;i<=4;i++){
   let y=i*.42
   box(p,[.22,.41,.62],[-.348,y,.98],0xeef1f1,.006)
   box(p,[.02,.18,.014],[-.23,y,.731],0x4d555f)
   box(p,[.38,.41,.70],[-.34,y,-.408],0xa7b9bf,.006)
   if(i%2===0){
    box(p,[.13,.322,.198],[-.389,y,.17],0x313945,.007)
    box(p,[.007,.284,.154],[-.322,y,.173],0x19404e)
    for(let j=0;j<6;j++)box(p,[.004,.038+.032*(j%5),.004],[-.316,y-.043,.218-j*.014],j%3?0x57e5cd:0xffcf88)
    box(p,[.123,.058,.076],[-.389,y,.038],0x353f49)
   }else for(let j=0;j<4;j++){
    cyl(p,.026,.109,[-.314,y-.11+.075*j,.055],0xf2f3e9)
    cyl(p,.02,.025,[-.314,y-.11+.075*j,.116],j%2?0x1771a0:0xf8a752)
   }
  }
 }else{
  box(p,[.04,5,3],[-1.11,0,.4],0x9dabb2)
  for(let row=0;row<5;row++){
   let z=-.72+row*.442
   box(p,[.43,3.58,.039],[-.67,0,z],0xeb7625)
   for(let i=-4;i<=4;i++){
    let y=i*.386,h=.25+.043*(Math.abs(i+row)%4)
    if((i+row)%5===0)continue
    box(p,[.31,.34,h],[-.65,y,z+.023+h/2],0xc39768,.003)
    box(p,[.314,.048,h+.002],[-.65,y,z+.023+h/2],0x997455)
    box(p,[.003,.1,.078],[-.491,y-.085,z+.127],0xf8f0df)
   }
  }
  for(let i=-2;i<=2;i++)box(p,[.052,.048,2.47],[-.444,i*.772-.177,.37],0x23425d)
 }
}
function interior(root,scene){
 const room=scene.room||'kitchen',p=group(root)
 box(p,[5,5,.03],[.69,0,-.812],0xbcbab1)
 if(room==='kitchen')kitchen(p);else otherRoom(p,room)
 box(p,scene.table.size,scene.table.pos,topSurface(room),.005)
 for(let x of [-.096,.787])for(let y of [-.419,.419]){
  box(p,[.072,.072,.74],[x,y,-.421],0x4c5051,.005)
 }
 // Anchors and penumbra around the robot base
 cyl(p,.114,.005,[0,0,.001],surface(0x4b4b4f,.34,.5))
 for(let i=0;i<6;i++)cyl(p,.005,.007,[.104*Math.cos(i*PI/3),.104*Math.sin(i*PI/3),.002],surface(0xb7b9b9,.3,.7))
 shade(p,.38,0,0,.0006,.48)
 return p
}
function dispose(g){
 if(!g)return
 g.removeFromParent()
 g.traverse(o=>{if(o.geometry)o.geometry.dispose();if(o.material){o.material.map?.dispose();o.material.dispose()}})
}
function setTransform(o,a){o.position.fromArray(a);o.quaternion.fromArray(a,3).normalize()}
export class World{
 async init(container){
   const canvas=document.createElement('canvas')
   this.render=new T.WebGLRenderer({canvas,antialias:true,alpha:false,powerPreference:'low-power'})
   this.render.setPixelRatio(Math.min(2,window.devicePixelRatio))
   this.render.shadowMap.enabled=true;this.render.shadowMap.type=T.PCFSoftShadowMap
   this.container=container;container.append(canvas);this.canvas=canvas
   const root=this.root=new T.Scene();root.background=new T.Color(0xe3e2dd)
   this.cam=new T.PerspectiveCamera(35,1,.01,16);this.cam.up.set(0,0,1)
   this.controls=new OrbitControls(this.cam,canvas)
   this.controls.minDistance=.25;this.controls.maxDistance=3.4;this.controls.maxPolarAngle=PI*.493;this.controls.minPolarAngle=.015
   this.controls.addEventListener('change',()=>this.paint())
   const env=new RoomEnvironment(),pmrem=new T.PMREMGenerator(this.render)
   root.environment=pmrem.fromScene(env,.04).texture;root.environmentIntensity=.39;env.dispose();pmrem.dispose()
   root.add(new T.HemisphereLight(0xfffdf5,0xd2b89e,1.15))
   const light=new T.DirectionalLight(0xfff7e9,2.16)
   light.position.set(1.48,1.08,2.66);light.target.position.set(.22,0,0)
   light.castShadow=true;light.shadow.mapSize.set(2048,2048)
   Object.assign(light.shadow.camera,{left:-1.1,right:1.1,bottom:-1.1,top:1.1,near:.3,far:5})
   light.shadow.bias=-.00018;light.shadow.normalBias=.0011;light.shadow.radius=3
   root.add(light,light.target)
   let fill=new T.DirectionalLight(0xeaf3ff,.71);fill.position.set(1,-2,1.5);root.add(fill)
   this.fit()
   new ResizeObserver(()=>this.resize()).observe(container);this.resize()
   const arm=(await new GLTFLoader().loadAsync('/panda.glb')).scene
   arm.traverse(o=>{if(o.isMesh){o.castShadow=true;o.receiveShadow=true;o.material.roughness=.36}})
   this.arm=arm;root.add(arm)
 }
 resize(){
  let {clientWidth:w,clientHeight:h}=this.container
  if(!w||!h)return
  this.cam.aspect=w/h;this.cam.fov=35*Math.max(1,Math.min(1.55,.835/this.cam.aspect))
  this.cam.updateProjectionMatrix();this.render.setSize(w,h,false);this.paint()
 }
 fit(){this.cam.position.set(1.28,-1.19,.891);this.controls.target.set(.26,.01,.273);this.controls.update()}
 paint(){if(this.arm&&this.canvas.style.display!=='none')this.render.render(this.root,this.cam)}
 load(ep){
  this.ep=ep
  this.parts=ep.scene.links.map(n=>this.arm.getObjectByName(n))
  dispose(this.decor);this.decor=interior(this.root,ep.scene)
  this.objects=ep.scene.objects.map(o=>prop(this.decor,o))
  this.path=group(this.decor)
  const curve=new T.CatmullRomCurve3(ep.tcp.filter((p,i,a)=>i===0||Math.abs(a[i-1][2]-p[2])+Math.abs(a[i-1][1]-p[1])>.0004).map(p=>V(...p.slice(0,3))))
  const mat=new T.MeshBasicMaterial({color:0x774aff,transparent:true,opacity:.87})
  mesh(this.path,new T.TubeGeometry(curve,200,.0016,6,false),mat)
  for(let i=0;i<=20;i++)sphere(this.path,[.003,.003,.003],curve.getPointAt(i/20).toArray(),mat)
  this.path.visible=false
 }
 update(i){
   const ep=this.ep
   this.parts.forEach((o,j)=>setTransform(o,ep.links[i][j]))
   this.objects.forEach(({g,shadow,h},j)=>{
    setTransform(g,ep.objects[i][j]);let {x,y,z}=g.position
    shadow.position.set(x,y,.0007);shadow.material.opacity=.42/(1+Math.max(0,z-h/2)*55)
   });this.paint()
 }
}
