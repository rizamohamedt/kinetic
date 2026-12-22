// Damped least-squares IK. Mirrors studio_engine/planner.py and control_lab/grip.py.
// J is 6 x 7. Solve (J J^T + 1e-5 I) y = e by Cholesky, then dq = J^T y.
function correction(J, error) {
  const L = new Float64Array(36), y = new Float64Array(6);
  for (let i = 0; i < 6; ++i) {
    for (let j = 0; j <= i; ++j) {
      let a = i === j ? 1e-5 : 0;
      for (let k = 0; k < 7; ++k) a += J[7*i+k] * J[7*j+k];
      for (let k = 0; k < j; ++k) a -= L[6*i+k] * L[6*j+k];
      L[6*i+j] = i === j ? Math.sqrt(a) : a / L[6*j+j];
    }
    let value = error[i];
    for (let j = 0; j < i; ++j) value -= L[6*i+j] * y[j];
    y[i] = value / L[6*i+i];
  }
  for (let i = 5; i >= 0; --i) {
    for (let j = i+1; j < 6; ++j) y[i] -= L[6*j+i] * y[j];
    y[i] /= L[6*i+i];
  }
  const dq = new Float64Array(7);
  for (let i = 0; i < 7; ++i) {
    for (let j = 0; j < 6; ++j) dq[i] += J[7*j+i] * y[j];
  }
  return dq;
}

function solve(mj, m, d, hand, jp, jr, xyz) {
  const J = new Float64Array(42);
  for (let iter = 0; iter < 35; ++iter) {
    mj.mj_kinematics(m, d);
    mj.mj_comPos(m, d);
    const R = d.xmat.subarray(hand * 9);
    const tcp = xyz.map((_, i) => d.xpos[3*hand+i] + 0.1029 * R[3*i+2]);
    const error = [
      ...xyz.map((p, i) => p - tcp[i]),
      (R[7]-R[5])/2, (R[6]+R[2])/2, -(R[1]+R[3])/2,
    ];
    if (Math.max(...error.map(Math.abs)) < 2e-7) return Array.from(d.qpos.subarray(0,7));
    mj.mj_jac(m, d, jp, jr, tcp, hand);
    for (const [offset, buf] of [[0, jp], [21, jr]]) {
      const jac = buf.GetView();
      for (let i = 0; i < 3; ++i) {
        J.set(jac.subarray(i*m.nv, i*m.nv+7), offset+7*i);
      }
    }
    const dq = correction(J, error);
    const scale = Math.max(1, Math.max(...dq.map(Math.abs)) / 0.18);
    const limits = m.jnt_range, q = d.qpos;
    for (let k = 0; k < 7; ++k) {
      q[k] = Math.max(limits[2*k]+0.005, Math.min(limits[2*k+1]-0.005, q[k]+dq[k]/scale));
    }
  }
  throw new Error('The Panda could not reach this waypoint');
}

// Motion and dwell expressed in samples at 20 Hz, rounded as in the Python plans.
const standard = [[17,1],[19,3],[7,4],[18,2],[27,2],[19,3],[7,3],[19,1],[12,4]];
const firm = [[17,1],[19,3],[20,4],[30,2],[34,2],[30,3],[20,3],[19,1],[12,4]];
function slide(t) {
  if (t < 0.2) return t*t/0.32;
  if (t > 0.8) return 1 - (1-t)**2/0.32;
  return (t-0.1)/0.8;
}

export function plan(mj, m, scene, grip, hand) {
  const [object, goal] = scene.objects;
  const [x, y, z] = object.pose;
  const [u, v] = goal.pose;
  const enhanced = grip !== 'standard', open = 0.039;
  const closed = Math.max(0, object.size[1]/2 - (enhanced ? 0.024 : 0.009));
  const pickup = z + 0.005;
  const drop = pickup + (goal.support_height ?? goal.wall) + 0.003 - (enhanced ? 0.0028 : 0);
  const home = [0.427, 0, 0.248];
  const waypoints = [
    [x,y,0.184], [x,y,pickup], [x,y,pickup], [x,y,0.184],
    [u,v,0.184], [u,v,drop], [u,v,drop], [u,v,0.228], home,
  ];
  const d = new mj.MjData(m);
  const jp = new mj.DoubleBuffer(3*m.nv), jr = new mj.DoubleBuffer(3*m.nv);
  try {
    d.qpos.set([0,-0.3,0,-2.4,0,2.1,Math.PI/4]);
    const ik = point => solve(mj, m, d, hand, jp, jr, point);
    let q = ik(home), origin = home, opening = open;
    const controls = [[...q, open, open]], phases = [0];
    for (const [phase, target] of waypoints.entries()) {
      const [steps, dwell] = (enhanced ? firm : standard)[phase];
      const n = grip === 'precision' && phase >= 3 && phase <= 5 ? 52 : steps;
      const width = phase < 2 || phase >= 6 ? open : closed;
      for (let k = 1; k <= n; ++k) {
        const t = k/n;
        const s = t**3 * (10 - 15*t + 6*t*t);
        if (phase !== 2 && phase !== 6) q = ik(origin.map((x,i) => x+s*(target[i]-x)));
        const gap = opening + (enhanced ? slide(t) : s)*(width-opening);
        controls.push([...q, gap, gap]);
        phases.push(phase);
      }
      for (let k = 0; k < dwell; ++k) {
        controls.push(controls.at(-1));
        phases.push(phase);
      }
      origin = target;
      opening = width;
    }
    const limits = m.actuator_ctrlrange;
    if (controls.some(row => row.some((x,i) => !Number.isFinite(x) || x<limits[2*i] || x>limits[2*i+1]))) {
      throw new Error('Panda control outside actuator range');
    }
    return {controls, phases};
  } finally {
    jr.delete();
    jp.delete();
    d.delete();
  }
}
