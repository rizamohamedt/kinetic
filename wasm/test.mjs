import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {browserPhysics} from './dist/browserPhysics.js';

const hard = {mass:0.38, friction:0.12, seed:7, room:'lab'};
const cases = [
  {}, ...['standard','firm','precision'].map(grip => ({...hard,grip})),
  {object:'block', goal:'pedestal', direction:'right_to_left', seed:999,
   color:'blue', goal_color:'green', variation:1, distractors:4, grip:'precision'},
  {object:'cylinder', goal:'bin', seed:51, color:'black', goal_color:'white',
   variation:0.8, distractors:3, room:'warehouse', grip:'firm'},
  {object:'block', goal:'tray', seed:5, variation:0, distractors:0},
];
const refs = JSON.parse(execFileSync('../.runtime/bin/python', ['reference.py'], {
  input:JSON.stringify(cases), encoding:'utf8', maxBuffer:10_000_000,
}));
function maxDelta(a,b) {
  if (typeof a==='number') return Math.abs(a-b);
  assert.equal(a.length,b.length);
  return Math.max(...a.map((v,i) => maxDelta(v,b[i])));
}
const runs = [];
for (const [i,c] of cases.entries()) {
  const e = await browserPhysics(c);
  runs.push(e);
  const ref = refs[i];
  const w = e.summary, p = ref.summary;
  const cmd = maxDelta(e.action.slice(0,-1),ref.controls);
  const pos = maxDelta(e.objects.map(([o]) => o.slice(0,3)),ref.positions);
  const force = maxDelta(e.force,ref.forces);
  const robot = maxDelta(e.links.filter((_,i) => i%50===0),ref.links);
  console.log('Case',i,'success',w.success,'max deltas', {cmd,pos,force,robot});
  assert.deepEqual(e.scene.objects,ref.scene.objects);
  assert.deepEqual(e.phase,ref.phase);
  assert.ok(maxDelta(e.scene.camera.camera_to_world,ref.scene.camera.camera_to_world)<1e-10);
  assert.deepEqual(w.checks,p.checks);
  assert.equal(w.success,p.success);
  assert.equal(w.frames,p.frames);
  assert.equal(w.physics_hz,600);
  assert.deepEqual(e.channels.tactile,[p.frames,2,16,16]);
  assert.ok(cmd<1e-9, 'Joint plan changed');
  assert.ok(robot<1e-4, 'Sampled robot pose diverged');
  assert.ok(pos<0.002, 'Object drift exceeded 2 mm');
  // Force spikes are sensitive to a small shift in the time of impact.
  assert.ok(Number.isFinite(force));
  assert.ok(Math.abs(w.peak_force-p.peak_force)<0.5);
  for (const [k,pads] of e.tactile.entries()) {
    for (const [j,pad] of pads.entries()) {
      const total = pad.flat().reduce((a,b) => a+b,0);
      assert.ok(Math.abs(total-e.force[k][j])<1e-9, 'Normal force not conserved');
    }
  }
}
assert.deepEqual(runs.slice(1,4).map(e => e.summary.success),[false,true,true]);
const intervention = await browserPhysics({...cases[3],keep_open:true});
assert.equal(intervention.summary.success,false);
assert.equal(intervention.summary.peak_force,0);
assert.ok(intervention.summary.max_lift < 0.001);
assert.deepEqual(intervention.action.map(a=>a.slice(0,7)),runs[3].action.map(a=>a.slice(0,7)));
assert.ok(intervention.action.every(a => a[7]===0.039 && a[8]===0.039));
const repeat = await browserPhysics(cases[3]);
assert.deepEqual(repeat.objects,runs[3].objects);
assert.deepEqual(repeat.force,runs[3].force);
for (const bad of [{seed:1000},{distractors:-1},{object:'spoon'},{mass:0},{friction:NaN},{fps:60}]) {
  await assert.rejects(browserPhysics(bad));
}
console.log('Seven native comparisons, force conservation, open jaws, repeatability and limits passed.');
