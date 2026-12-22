// Static, single-threaded MuJoCo 4.2.0 rollout. All data stays on the client.
import loadMujoco from './mujoco.js';
import pack from './model.js';
import {plan} from './planner.js';

let loading;
const plans = new Map();
async function load() {
  const mj = await loadMujoco();
  if (mj.mj_versionString() !== pack.version) throw new Error('MuJoCo version mismatch');
  const vfs = new mj.MjVFS();
  for (const [name, data] of Object.entries(pack.assets)) {
    vfs.addBuffer(name, Uint8Array.from(atob(data), c => c.charCodeAt(0)));
  }
  return {mj, vfs};
}

function normalize(config) {
  const c = {...pack.defaults, ...config};
  const colors = Object.keys(pack.colors);
  for (const [key, allowed] of Object.entries({
    grip:['standard','firm','precision'], room:['kitchen','lab','warehouse'],
    direction:['left_to_right','right_to_left'], object:['mug','block','cylinder'],
    goal:['bowl','bin','tray','pedestal'], color:colors, goal_color:colors,
  })) {
    if (!allowed.includes(c[key])) throw new Error('Invalid ' + key);
  }
  for (const [key,min,max,integer] of [
    ['seed',0,999,true], ['distractors',0,4,true], ['fps',20,20,true],
    ['mass',0.005,2], ['friction',0.001,5], ['variation',0,1],
  ]) {
    const n = Number(c[key]);
    if (!(n >= min && n <= max) || (integer && !Number.isInteger(n))) {
      throw new Error(key + ' must be in [' + min + ', ' + max + ']');
    }
    c[key] = n;
  }
  return c;
}

function describe(c) {
  const scene = structuredClone(pack.scene);
  const [xy, order, variants] = pack.noise[c.seed];
  const side = c.direction === 'left_to_right' ? 1 : -1;
  const delta = (v, scale) => v * scale * c.variation;
  function item(name, kind, color, x, y, segment) {
    const obj = structuredClone(pack.templates[kind].item);
    obj.pose[0] = x;
    obj.pose[1] = y;
    scene.segments[name] = segment;
    return {...obj, name, color, hex:pack.colors[color], segment};
  }
  const objects = [
    item('object',c.object,c.color,0.45+delta(xy[0],0.045),-0.16*side+delta(xy[1],0.038),3),
    item('goal',c.goal,c.goal_color,0.45+delta(xy[2],0.045),0.16*side+delta(xy[3],0.038),4),
  ];
  const palette = Object.keys(pack.colors).slice(0,6).filter(v => v!==c.color && v!==c.goal_color);
  const [shuffle, random] = variants[palette.length - 4];
  const offsets = [[0.63,-0.24],[0.275,0.255],[0.275,-0.255],[0.63,0.24]];
  for (let i = 0; i < c.distractors; ++i) {
    const [x,y] = offsets[c.variation ? order[i] : i];
    const color = palette[c.variation ? shuffle[i] : i];
    objects.push(item('distractor'+i, i%2 ? 'block':'cylinder', color,
      x+delta(random[2*i],0.015), y+delta(random[2*i+1],0.026), i+5));
  }
  // OpenCV observer calibration for the Three.js viewer. No pixel streams here.
  const eye = [1.04,0.105,0.58].map((v,i) => v+delta(random[2*c.distractors+i],[0.035,0.095,0.03][i]));
  const unit = v => v.map(x => x/Math.hypot(...v));
  const z = unit(eye.map((v,i) => v-scene.camera.target[i]));
  const x = unit([-z[1],z[0],0]);
  const y = [-z[2]*x[1],z[2]*x[0],z[0]*x[1]-z[1]*x[0]];
  scene.camera.eye = eye;
  scene.camera.camera_to_world = [...eye.map((v,i) => [x[i],-y[i],-z[i],v]), [0,0,0,1]];
  if (!c.wrist) delete scene.wrist_camera;
  return {...scene, room:c.room, objects, physics_hz:pack.nsub*c.fps};
}

function xmlFor(scene, c) {
  const items = scene.objects.map(obj => {
    const [a,b,h] = obj.size;
    const mass = obj.name === 'object' ? c.mass : 0.075;
    const radial = (obj.kind === 'mug' ? 1 : 0.5) * a*a / 4;
    const ii = mass * (radial/2 + h*h/12);
    const inertia = obj.kind === 'block'
      ? [b*b+h*h, a*a+h*h, a*a+b*b].map(v => v*mass/12)
      : [ii,ii,mass*radial];
    const rgb = [1,3,5].map(i => parseInt(obj.hex.slice(i,i+2),16)/255);
    const vec = a => a.map(v => v.toPrecision(11)).join(' ');
    return pack.templates[obj.kind].xml
      .replaceAll('@NAME@',obj.name).replace('@POS@',vec(obj.pose.slice(0,3)))
      .replace('@MASS@',String(mass)).replace('@INERTIA@',vec(inertia))
      .replaceAll('@RGBA@',vec([...rgb,1]));
  });
  return pack.xml.replace('@ITEMS@',items.join(''))
    .replaceAll('@FRICTION@',String(c.friction))
    .replaceAll('@KP@',c.grip==='precision' ? '1000':'850')
    .replaceAll('@KV@',c.grip==='precision' ? '25':'17');
}

function splat(taxels, normal, contact, d, id) {
  const R = d.xmat.subarray(9*id), p = d.xpos.subarray(3*id);
  const dx = contact[0]-p[0], dy = contact[1]-p[1], dz = contact[2]-p[2];
  const x = R[0]*dx + R[3]*dy + R[6]*dz;
  const z = R[2]*dx + R[5]*dy + R[8]*dz;
  const pixel = f => Math.min(15, Math.max(0,(f+0.5)*16-0.5));
  const u = pixel(x/0.017), v = pixel((0.0445-z)/0.018);
  const weights = new Float64Array(256);
  let sum = 0;
  for (let k = 0; k < 256; ++k) {
    const r2 = ((k%16)-u)**2 + ((k>>4)-v)**2;
    weights[k] = Math.exp(-0.5*r2/(0.95**2));
    sum += weights[k];
  }
  for (let k = 0; k < 256; ++k) taxels[k>>4][k%16] += weights[k]*normal/sum;
}

function contacts(mj,m,d,ft,ids,fingers) {
  const force = [0,0];
  const tactile = Array.from({length:2}, () => Array.from({length:16}, () => Array(16).fill(0)));
  let supported = false;
  const list = d.contact, bodies = m.geom_bodyid;
  try {
    for (let i=0; i<d.ncon; ++i) {
      const contact = list.get(i);
      try {
        const a = bodies[contact.geom1], b = bodies[contact.geom2];
        if (a!==ids[0] && b!==ids[0]) continue;
        const other = a===ids[0] ? b : a;
        const j = fingers.indexOf(other);
        if (j<0 && other!==ids[1]) continue;
        mj.mj_contactForce(m,d,i,ft);
        const normal = Math.max(0,ft.GetView()[0]);
        if (other===ids[1]) supported ||= normal > 1e-4;
        if (j>=0 && normal>0) {
          force[j] += normal;
          splat(tactile[j], normal, contact.pos, d, other);
        }
      } finally { contact.delete(); }
    }
  } finally { list.delete(); }
  return {force,tactile,supported};
}

function evaluate(c, scene, data, speed) {
  const {objects, force, qpos, goal_contact} = data;
  const [target,goal] = scene.objects;
  const obj = objects.at(-1)[0], dest = objects.at(-1)[1];
  const lift = objects.map(row => row[0][2]-objects[0][0][2]);
  const dist = Math.hypot(obj[0]-dest[0],obj[1]-dest[1]);
  const bound = {mug:0.054,cylinder:0.025,block:Math.SQRT2*0.024}[target.kind];
  const radius = Math.min(...goal.size.slice(0,2))/2 - goal.wall - bound;
  const height = Math.abs(obj[2] - target.size[2]/2 - (goal.support_height ?? goal.wall));
  const tilt = Math.acos(Math.max(-1, Math.min(1,1-2*(obj[3]**2+obj[4]**2))))*180/Math.PI;
  const both = force.map(f => Math.min(...f)>0.2);
  const held = both.map((v,i) => v && lift[i]>0.06);
  // Exactly 20 Hz. Three consecutive airborne samples and five settled samples.
  const checks = {
    bilateral_grasp:both.some(Boolean),
    lifted_while_grasped:held.some((v,i) => v && held[i-1] && held[i-2]),
    inside_goal:dist < radius && height < 0.003,
    upright:tilt < 10,
    released:Math.max(...force.slice(-5).flat())<0.05 &&
      qpos.at(-1)[7]+qpos.at(-1)[8]>target.size[1]+0.004,
    supported:goal_contact.slice(-5).every(Boolean),
    settled:speed<0.015 && objects.slice(-5).every(([p]) =>
      Math.hypot(p[0]-obj[0],p[1]-obj[1],p[2]-obj[2]) < 0.002),
  };
  const reasons = Object.keys(checks).filter(k => !checks[k]);
  const peaks = [0,1].map(j => Math.max(...force.map(row => row[j])));
  return {
    success:reasons.length===0, frames:force.length, duration:(force.length-1)/c.fps,
    peak_force:Math.max(...peaks), peak_forces:peaks,
    peak_total_force:Math.max(...force.map(([a,b]) => a+b)),
    max_lift:Math.max(...lift), goal_error:dist, reason:reasons.join(', ') || 'ok',
    seed:c.seed, checks, final_tilt_deg:tilt, final_speed:speed,
    held_frames:held.filter(Boolean).length, bilateral_frames:both.filter(Boolean).length,
    fps:c.fps, physics_hz:scene.physics_hz, engine:'MuJoCo '+pack.version+' WebAssembly',
  };
}

function rollout(mj,m,d,ft,scene,c) {
  const id = name => mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY.value,name);
  const links = scene.links.map(id);
  const ids = scene.objects.map(x => id(x.name));
  const tcp = mj.mj_name2id(m,mj.mjtObj.mjOBJ_SITE.value,'tcp');
  const fingers = links.slice(-2);
  const key = [c.seed,c.variation,c.direction,c.object,c.goal,c.grip].join('/');
  if (!plans.has(key)) {
    if (plans.size >= 32) plans.delete(plans.keys().next().value);
    plans.set(key,plan(mj,m,scene,c.grip,links[8]));
  }
  const {controls,phases} = plans.get(key);
  const commands = controls.map(q => c.keep_open ? [...q.slice(0,7),0.039,0.039] : q.slice());
  const pose = i => {
    const p = d.xpos, q = d.xquat;
    return [p[3*i],p[3*i+1],p[3*i+2],q[4*i+1],q[4*i+2],q[4*i+3],q[4*i]];
  };
  const data = {
    phase:phases.slice(), qpos:[], qvel:[], action:[], force:[], tcp:[], time:[],
    objects:[], links:[], tactile:[], goal_contact:[],
  };
  d.qpos.set(commands[0]);
  d.ctrl.set(commands[0]);
  for (const [i,cmd] of commands.entries()) {
    if (i>0) {
      const prev = commands[i-1], diff = cmd.map((x,j) => (x-prev[j])/pack.nsub);
      for (let k=1; k<=pack.nsub; ++k) {
        const ctrl = d.ctrl;
        for (let j=0; j<9; ++j) ctrl[j] = prev[j]+k*diff[j];
        mj.mj_step(m,d);
      }
    }
    mj.mj_forward(m,d);
    const {force,tactile,supported} = contacts(mj,m,d,ft,ids,fingers);
    const robot = links.map(pose);
    data.time.push(i/c.fps);
    data.qpos.push(Array.from(d.qpos.subarray(0,9)));
    data.qvel.push(Array.from(d.qvel.subarray(0,9)));
    data.action.push((commands[i+1] ?? cmd).slice());
    data.objects.push(ids.map(pose));
    data.links.push(robot);
    data.tcp.push([...d.site_xpos.subarray(3*tcp,3*tcp+3),...robot[8].slice(3)]);
    data.force.push(force);
    data.tactile.push(tactile);
    data.goal_contact.push(Number(supported));
  }
  if (!d.qpos.every(Number.isFinite) || Math.abs(d.time-data.time.at(-1))>1e-5) {
    throw new Error('Simulation failed its integration check');
  }
  const speed = Math.hypot(...d.qvel.subarray(9,12));
  const summary = evaluate(c,scene,data,speed);
  if (c.keep_open) summary.mode = 'keep_open';
  const channels = {};
  for (const [name,values] of Object.entries(data)) {
    channels[name] = [];
    let v = values;
    while (Array.isArray(v)) { channels[name].push(v.length); v = v[0]; }
  }
  const out = {scene,config:c,summary,channels,created:Date.now()/1000,size:0,...data};
  out.size = new TextEncoder().encode(JSON.stringify(out)).byteLength;
  return out;
}

/** Compute a fresh Panda episode. Mass is in kg, friction is dimensionless. */
export async function browserPhysics(config={}) {
  const c = normalize(config);
  const scene = describe(c);
  const {mj,vfs} = await (loading ??= load());
  const m = mj.MjModel.from_xml_string(xmlFor(scene,c),vfs);
  let d, ft;
  try {
    d = new mj.MjData(m);
    ft = new mj.DoubleBuffer(6);
    return rollout(mj,m,d,ft,scene,c);
  } finally {
    ft?.delete();
    d?.delete();
    m.delete();
  }
}
export default browserPhysics;
