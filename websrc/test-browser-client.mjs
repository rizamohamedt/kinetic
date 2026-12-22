// Run with Node 24 after npm run build in ../wasm. Uses real WebAssembly physics.
import assert from 'node:assert/strict'
import {registerHooks} from 'node:module'
import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'

const root = fileURLToPath(new URL('../',import.meta.url))
registerHooks({
  resolve(name,context,next) {
    if (name==='/physics/browserPhysics.js') {
      return {shortCircuit:true,url:new URL('../wasm/dist/browserPhysics.js',import.meta.url).href}
    }
    const result = next(name,context)
    return name==='./browser-client.js' ? {...result,format:'module'} : result
  },
})
const {request,run} = await import('./browser-client.js')
const prompts = [
  {prompt:'A kitchen where a robot arm puts the red mug in the white bowl.'},
  {prompt:'In the lab, stack a red block weighing 270 g on the black pedestal with friction 0.11'},
  {prompt:'Move the blue cylinder into a green bin in the warehouse, right to left, with no extra props'},
  {prompt:'Place the scarlet coffee mug in the grey basket with two objects',room:'lab',seed:91,variation:0.1},
  {prompt:'Carry a violet can to an azure box with friction of 0.5 weighing 0.22 kg',grip:'firm'},
]
const expected = JSON.parse(execFileSync(root+'.runtime/bin/python',[
  '-B','-c','import json,sys,prompt;print(json.dumps([prompt.parse(d["prompt"],d) for d in json.load(sys.stdin)]))',
],{cwd:root,input:JSON.stringify(prompts),encoding:'utf8'}))
for (const [i,body] of prompts.entries()) assert.deepEqual(await request('/api/parse',body),expected[i])
for (const bad of [{prompt:'Push a mug into a tray'}, {seed:-1}, {seed:1000}, {mass:0.001}, {distractors:5}, {count:4}]) {
  await assert.rejects(run({...prompts[0],...bad}))
}
const fixtures = {
  '/catalog.json':[{id:'example'}],
  '/validation.json':{standard:{successes:1000}},
  '/episodes/example.json':{links:[],config:expected[0],summary:{success:true}},
}
globalThis.fetch = async url => {
  assert.ok(Object.hasOwn(fixtures,url),'Unexpected request '+url)
  return Response.json(fixtures[url])
}
assert.deepEqual(await request('/api/list'),fixtures['/catalog.json'])
assert.deepEqual(await request('/api/evidence'),fixtures['/validation.json'])
assert.deepEqual(await request('/api/episode/example'),fixtures['/episodes/example.json'])
for (const kind of ['mobile','arm','humanoid']) assert.deepEqual(await run({kind}),{ids:[kind],passed:1})
const hard = {...prompts[0],seed:7,mass:0.38,friction:0.12}
const {plans} = await request('/api/v1/compare',hard)
assert.deepEqual(Object.keys(plans),['standard','firm','precision'])
assert.deepEqual(Object.values(plans).map(p=>p.success),[false,true,true])
assert.equal((await request('/api/list')).length,1)
const failed = await run(hard)
assert.equal(failed.passed,0)
const grab = await run({...hard,grip:'precision'})
assert.equal(grab.passed,1)
const get = id => request('/api/episode/'+id)
const replay = await run({kind:'replay',source:grab.ids[0]})
assert.deepEqual((await get(replay.ids[0])).objects,(await get(grab.ids[0])).objects)
const opened = await run({kind:'keep_open',source:'example'})
assert.equal(opened.passed,0)
const repeated = await run({kind:'replay',source:opened.ids[0]})
assert.equal(repeated.passed,0)
assert.equal((await get(repeated.ids[0])).summary.peak_force,0)
for (let j=0; j<3; ++j) {
  const batch = await run({...prompts[0],seed:999,count:3,object:'mug'})
  assert.deepEqual((await Promise.all(batch.ids.map(get))).map(e=>e.config.seed),[999,0,1])
}
const list = await request('/api/list')
assert.equal(list.length,13)
assert.equal(list.at(-1).id,'example')
assert.equal(list[0].config.seed,1)
assert.ok(!('tactile' in list[0]))
await assert.rejects(get(failed.ids[0]),/no longer/)
console.log('Passed Python parser parity, static routes, comparison, batch, replay and eviction tests.')
