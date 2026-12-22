// Kinetic rover. Route geometry comes from the first test seed of each
// robots_lab/rover_rl/policy.py task. All trajectories are integrated here.
const fps = 20, substeps = 25, steps = 6 * fps;
const radius = 0.205, obstacle_radius = 0.145;
const stockGains = [0.61, 3.1, 3.5, 4.8];
const tunedGains = [0.90, 5.0, 6.0, 8.0]; // argmax in rover_rl/results/sweep.csv

function preset(task, seed, y, yaw, obstacle, markerY, dock) {
  const points = [[obstacle[0] - 0.28, markerY], [obstacle[0] + 0.28, markerY], dock];
  return { task, seed, fps, radius, obstacle_radius, start: [-0.84, y], yaw, obstacle, points };
}

export const presets = {
  hairpin: preset('hairpin', 820000, 0.0870042409878, 0.147966830794,
    [-0.04403682749892724, -0.03317108637779488], -0.5624347789344587, [-0.84, -0.5480331603494089]),
  cross_lane: preset('cross_lane', 830000, -0.0773944033001, -0.059851331013,
    [-0.04351448824506317, -0.05198250616402586], -0.5225231010864111, [0.84, 0.48149576072354433]),
  backwards: preset('backwards', 840000, -0.00976141670513, 3.367017657071499,
    [-0.039991431387631025, -0.01850244735631811], -0.5335968325510743, [0.84, 0.045050551467976874]),
  standard: preset('standard', 810000, -0.026975211876, -0.0796798370931,
    [0.04699355280326462, 0.032400866779332335], 0.561717749147668, [0.84, -0.03474486596527691]),
};

// Preview without loading any physics or policy assets. Yaw offset in degrees,
// dock offset in centimetres along world Y. Returned coordinates use metres.
export function route(scene = {}) {
  const {task = 'hairpin', yawDelta = 0, dockDelta = 0} =
    typeof scene === 'string' ? {task: scene} : scene;
  if (!Object.hasOwn(presets, task)) throw new RangeError('Unknown route');
  if (!Number.isFinite(yawDelta) || Math.abs(yawDelta) > 180 ||
      !Number.isFinite(dockDelta) || Math.abs(dockDelta) > 20) {
    throw new RangeError('Expected yaw within ±180 degrees and dock offset within ±20 cm');
  }
  const r = structuredClone(presets[task]);
  r.yaw += yawDelta * Math.PI / 180;
  r.points[2][1] += dockDelta / 100;
  return {...r, yawDelta, dockDelta};
}

// Contact geometry and inertial bodies from robots_lab/mobile.py. Omit
// massless decorations, lights and textures. Docks and markers are virtual.
function xml({obstacle, start, yaw}) {
  const column = obstacle.map(v => v.toPrecision(12)).join(' ');
  return `<mujoco model="Differential drive">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" iterations="50" impratio="10" tolerance="1e-10"/>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 .1" friction=".9 .003 .0002" solref=".005 1" solimp=".95 .99 .001"/>
    <geom name="obstacle" type="cylinder" pos="${column} .19" size=".145 .19" mass="0"/>
    <body name="chassis" pos="${start.join(' ')} .09" euler="0 0 ${yaw}">
      <freejoint name="vehicle"/>
      <geom type="box" size=".135 .096 .033" mass="1.45"/>
      <geom type="box" pos="0 0 .041" size=".131 .092 .019" mass=".28" contype="0" conaffinity="0"/>
      ${['left','right'].map((name,i) => `
      <geom type="sphere" pos="${i ? '-' : ''}.113 0 -.0635" size=".025" mass=".032" priority="2" friction=".008 .0001 .00001" solref=".006 1"/>
      <body name="${name}" pos="0 ${i ? '-' : ''}.125 -.015">
        <joint name="${name}" type="hinge" axis="0 1 0" damping=".002" armature=".001"/>
        <geom type="cylinder" size=".075 .022" mass=".185" zaxis="0 1 0" friction="1.6 .002 .0001" priority="1" solref=".012 1" solimp=".97 .995 .001"/>
      </body>`).join('')}
      <geom type="cylinder" pos=".06 0 .089" size=".032 .035" mass=".06" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <actuator>
    <velocity name="left_speed" joint="left" kv=".65" ctrlrange="-12 12" forcerange="-1.5 1.5"/>
    <velocity name="right_speed" joint="right" kv=".65" ctrlrange="-12 12" forcerange="-1.5 1.5"/>
  </actuator>
</mujoco>`;
}

function wheels(drive, turn) {
  const clip = value => Math.min(12, Math.max(-12, value));
  return [clip(drive - turn), clip(drive + turn)];
}

function learned(weights, distance, bearing, velocity, yawRate) {
  const [a,b,c,d,e,f,g,h] = weights;
  const r = Math.min(1, 4 * distance), cos = Math.cos(bearing);
  const drive = a * r + b * r * cos + c * (cos - 1) + d * velocity;
  const turn = e * bearing + f * Math.sin(bearing) + g * yawRate * 0.25 + h * Math.tanh(4 * bearing);
  return wheels(6 * drive, 6 * turn);
}

function feedback([top, limit, kd, ka], distance, bearing) {
  const speed = Math.min(top, kd * distance) * Math.max(0, Math.cos(bearing)) ** 3;
  const yaw = Math.min(limit, Math.max(-limit, ka * bearing));
  return wheels(speed / 0.075, (yaw * 0.25 / 2) / 0.075);
}

const distanceTo = ([x,y], [u,v]) => Math.hypot(x-u, y-v);

function rollout(mj, model, scene, controller, params) {
  const {points, obstacle} = scene;
  const xy = [], heading = [], phase = [], speed = [], action = [], clearance = [];
  let stage = 0, path = 0, lastMoving = -1;
  const body = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY.value, 'chassis');
  const data = new mj.MjData(model);
  try {
    mj.mj_forward(model, data);
    for (let i = 0; i <= steps; i++) {
      const pos = [data.qpos[0], data.qpos[1]];
      if (stage < 2 && distanceTo(pos, points[stage]) < 0.084) stage++;
      const target = points[Math.min(stage, 2)];
      const dist = distanceTo(pos, target);
      if (stage === 2 && dist < 0.015) stage = 3;
      const rot = data.xmat, vel = data.qvel;
      const yaw = Math.atan2(rot[9*body+3], rot[9*body]);
      const steer = Math.atan2(target[1]-pos[1], target[0]-pos[0]) - yaw;
      const error = Math.atan2(Math.sin(steer), Math.cos(steer));
      const forward = vel[0] * Math.cos(yaw) + vel[1] * Math.sin(yaw);
      const v = Math.hypot(vel[0], vel[1]);
      const command = stage === 3 ? [0,0] : controller(params, dist, error, forward, vel[5]);
      if (!Number.isFinite(dist + yaw + v + command[0] + command[1]) ||
          Math.abs(data.time - i / fps) > 1e-7) throw new Error('Rover integration failed');
      if (stage !== 3 || v >= 0.03) lastMoving = i;
      if (i > 0) path += distanceTo(xy[i-1], pos);
      xy.push(pos);
      heading.push(yaw);
      phase.push(stage);
      speed.push(v);
      action.push(command);
      clearance.push(distanceTo(pos, obstacle) - obstacle_radius - radius);
      if (i === steps) break;
      data.ctrl.set(command);
      for (let k = 0; k < substeps; k++) mj.mj_step(model, data);
      mj.mj_forward(model, data);
    }
  } finally {
    data.delete();
  }
  const nearest = target => Math.min(...xy.map(pos => distanceTo(pos, target)));
  const minClear = Math.min(...clearance), miss = distanceTo(xy[steps], points[2]);
  const checks = {
    markers: [0,1,2].every(k => phase.includes(k)) &&
      Math.max(nearest(points[0]), nearest(points[1])) < 0.09,
    clearance: minClear >= 0.03,
    docked: stage === 3 && miss < 0.04,
    stopped: Math.max(...speed.slice(-6)) < 0.03,
  };
  const passed = Object.values(checks).every(Boolean);
  return {
    xy, heading, phase, speed, action, clearance, passed, checks,
    parked_s: passed ? (lastMoving + 1) / fps : null,
    goal_error_cm: miss * 100, clearance_cm: minClear * 100, path_m: path,
    marker_1_cm: 100 * nearest(points[0]), marker_2_cm: 100 * nearest(points[1]),
    peak_speed_m_s: Math.max(...speed), speed_at_stop_m_s: speed[steps],
  };
}

let loading;
async function loadPhysics() {
  const {default: loadMujoco} = await import('../physics/mujoco.js');
  const mj = await loadMujoco();
  if (mj.mj_versionString() !== '4.2.0') throw new Error('Expected MuJoCo 4.2.0');
  return mj;
}

/** Run three fresh six-second simulations from one identical initial state. */
export async function run(scene, weights) {
  const r = route(scene);
  if (!Array.isArray(weights) || weights.length !== 8 || !weights.every(Number.isFinite)) {
    throw new TypeError('Expected eight finite rover weights');
  }
  const policy = weights.slice();
  const mj = await (loading ??= loadPhysics().catch(err => { loading = null; throw err; }));
  const vfs = new mj.MjVFS();
  let model;
  try {
    model = mj.MjModel.from_xml_string(xml(r), vfs);
    return {
      ...r, engine: 'MuJoCo ' + mj.mj_versionString() + ' WebAssembly',
      learned: rollout(mj, model, r, learned, policy),
      tuned: rollout(mj, model, r, feedback, tunedGains),
      stock: rollout(mj, model, r, feedback, stockGains),
    };
  } finally {
    model?.delete();
    vfs.delete();
  }
}
