import * as T from 'three'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
const vector=(s,def=[0,0,0])=>{let v=s?s.trim().split(/\s+/).map(Number):def;if(v.length!==3||!v.every(Number.isFinite))throw Error('Expected three numbers in the robot file.');return v}
function origin(g,n){
 let o=n?.querySelector(':scope > origin')
 g.position.fromArray(vector(o?.getAttribute('xyz')))
 g.rotation.set(...vector(o?.getAttribute('rpy')),'ZYX')
}
function urdf(text){
 const xml=new DOMParser().parseFromString(text,'application/xml')
 if(xml.querySelector('parsererror')||!xml.querySelector('robot'))throw Error('Choose a valid URDF.')
 let links=new Map(),root=new T.Group(),shapes=0,omitted=0
 const defs=new Map(Array.from(xml.querySelectorAll('robot > material'),n=>[n.getAttribute('name'),n.querySelector('color')?.getAttribute('rgba')]))
 for(let ln of xml.querySelectorAll('robot > link')){
    let group=new T.Group();root.add(group)
    links.set(ln.getAttribute('name'),group)
    let items=[...ln.querySelectorAll(':scope > visual')]
    if(!items.length)items=[...ln.querySelectorAll(':scope > collision')]
    for(let v of items){
       let geom=v.querySelector('geometry')?.firstElementChild
       if(!geom)continue
       let g
       if(geom.tagName==='box')g=new T.BoxGeometry(...vector(geom.getAttribute('size')))
       if(geom.tagName==='cylinder'){const r=Number(geom.getAttribute('radius'));g=new T.CylinderGeometry(r,r,Number(geom.getAttribute('length')),32);g.rotateX(Math.PI/2)}
       if(geom.tagName==='sphere')g=new T.SphereGeometry(Number(geom.getAttribute('radius')),24,16)
       if(!g){omitted++;continue}
       let m=v.querySelector('material'),rgba=m?.querySelector('color')?.getAttribute('rgba')||defs.get(m?.getAttribute('name'))
       const color=rgba?new T.Color().fromArray(rgba.split(/\s+/).map(Number)):new T.Color(0x9483d5)
       let o=new T.Mesh(g,new T.MeshStandardMaterial({color,roughness:.48}));group.add(o);origin(o,v);shapes++
    }
 }
 for(let j of xml.querySelectorAll('robot > joint')){
    let p=links.get(j.querySelector('parent')?.getAttribute('link')),k=links.get(j.querySelector('child')?.getAttribute('link'))
    if(!p||!k)throw Error('A joint references a missing link.')
    for(let up=p;up;up=up.parent)if(up===k)throw Error('Robot joints contain a cycle.')
    p.add(k);origin(k,j)
 }
 if(!shapes)throw Error('No primitive geometry found. Export a self-contained GLB for mesh robots.')
 root.rotation.x=-Math.PI/2
 return {root,label:links.size+' links · '+shapes+' shapes'+(omitted?' · '+omitted+' mesh references omitted':'')}
}
export async function robotPreview(file,host,info){
 if(!file||file.size>32000000)throw Error('Choose a file under 32 MB.')
 let object,label
 if(file.name.toLowerCase().endsWith('.urdf')){
  const d=urdf(await file.text());object=d.root;label=d.label
 }else{
  const mgr=new T.LoadingManager()
  mgr.setURLModifier(u=>{if(!/^(blob:|data:)/.test(u))throw Error('Use a GLB with embedded resources.');return u})
  object=(await new GLTFLoader(mgr).parseAsync(await file.arrayBuffer(),'' )).scene
  let n=0;object.traverse(o=>{if(o.isMesh)n++});label=n+' meshes · GLB'
 }
 const b=new T.Box3().setFromObject(object),r=b.getSize(new T.Vector3()).length()
 if(!r||!Number.isFinite(r))throw Error('Geometry has no measurable size.')
 const scene=new T.Scene();scene.background=new T.Color('#efeff6');scene.add(object)
 const renderer=new T.WebGLRenderer({antialias:true}),cam=new T.PerspectiveCamera(35,1,r/1000,20*r)
 host.replaceChildren(renderer.domElement)
 const center=b.getCenter(new T.Vector3())
 const control=new OrbitControls(cam,renderer.domElement)
 cam.position.copy(center).addScaledVector(new T.Vector3(.8,.5,1).normalize(),1.85*r)
 control.target.copy(center)
 scene.add(new T.HemisphereLight(0xffffff,0xd0d0d9,1.8))
 const sun=new T.DirectionalLight(0xfff2de,2);sun.position.set(1,3,2);scene.add(sun)
 function draw(){renderer.render(scene,cam)}
 control.addEventListener('change',draw);control.update()
 function resize(){renderer.setSize(host.clientWidth,host.clientHeight);cam.aspect=host.clientWidth/host.clientHeight;cam.updateProjectionMatrix();draw()}
 const obs=new ResizeObserver(resize);obs.observe(host);resize();info.textContent=label+' · Drag to rotate'
 return ()=>{obs.disconnect();control.dispose();object.traverse(o=>{o.geometry?.dispose();o.material?.dispose?.()});renderer.dispose();renderer.forceContextLoss()}
}
