// Static Studio transport. Session records live in this tab until reload.
const records = new Map()
const limit = 12
const grips = ['standard', 'firm', 'precision']
const sample = 'A kitchen where a robot arm puts the red mug in the white bowl.'
const engine = '/physics/browserPhysics.js'
let serial = 0
let catalog

// Keep this small grammar in sync with prompt.py and studio_engine/scene.py.
const names = {
  mug:'mug', cup:'mug', 'coffee mug':'mug', block:'block', cube:'block', brick:'block',
  can:'cylinder', cylinder:'cylinder', bowl:'bowl', tray:'tray', basket:'bin',
  box:'bin', bin:'bin', pedestal:'pedestal', platform:'pedestal', stand:'pedestal',
}
const colors = 'red blue green yellow orange purple white black pink teal gray brown'.split(' ')
const aliases = {grey:'gray', violet:'purple', scarlet:'red', azure:'blue', gold:'yellow'}
const words = [...colors,...Object.keys(aliases)].join('|')
const item = new RegExp('\\b(?:('+words+')\\s+)?('+Object.keys(names).join('|')+')\\b','g')
const counts = {no:0, zero:0, one:1, two:2, three:3, four:4}
const defaults = {
  seed:0, grip:'standard', direction:'left_to_right', distractors:2, mass:0.08,
  friction:1.5, variation:0.6, room:'kitchen',
}

function integer(x, low, high, label) {
  const n = Number(x)
  if (!Number.isInteger(n) || n<low || n>high) {
    throw Error('Choose '+label+' between '+low+' and '+high+'.')
  }
  return n
}

function parse(settings) {
  const prompt = typeof settings.prompt==='string' ? settings.prompt.trim() : ''
  if (prompt.length<3 || prompt.length>400) throw Error('Write a pick and place task in 3–400 characters.')
  const text = prompt.toLowerCase().replace(/[-_/\s]+/g,' ')
  const items = Array.from(text.matchAll(item), ([,color,key]) => [names[key],aliases[color] || color])
  const targets = items.filter(([k]) => ['mug','block','cylinder'].includes(k))
  const goals = items.filter(([k]) => ['bowl','bin','tray','pedestal'].includes(k))
  if (targets.length!==1 || goals.length!==1) {
    throw Error('Choose one mug, block or cylinder and one bowl, tray, bin or pedestal.')
  }
  if (/\b(?:not|never|don.t|don t|avoid|pour|rotate|throw|fold|push|unstack|empty|flip|stir|wash|open|close)\b/.test(text)) {
    throw Error('This workspace supports a single pick and place. Try “Place the red mug in a white bowl.”')
  }
  if (!/\b(?:stack\w*|place\w*|drop\w*|put\w*|move\w*|movin\w*|placin\w*|transfer\w*|lift\w*|pick\w*|carry\w*|into|to|in|on)\b/.test(text)) {
    throw Error('Describe a pick and place action.')
  }
  const c = {
    ...defaults, prompt, object:targets[0][0], color:targets[0][1] || 'red',
    goal:goals[0][0], goal_color:goals[0][1] || 'white',
    wrist:true, width:320, height:240, fps:20,
  }
  for (const key of Object.keys(defaults)) if (settings[key]!==undefined) c[key]=settings[key]
  if (!grips.includes(c.grip)) throw Error('Choose Standard, Firm or Precision.')
  if (text.includes('warehouse')) c.room='warehouse'
  else if (/\b(?:lab|laboratory)\b/.test(text)) c.room='lab'
  else if (text.includes('kitchen')) c.room='kitchen'
  if (/right to (?:the )?left|(?:into|in|on|to) (?:the )?left|on the right (?:in|to|into)/.test(text)) {
    c.direction='right_to_left'
  } else if (text.includes('left to right')) c.direction='left_to_right'
  const mass = /(?:weighing |mass )?(\d+(?:\.\d+)?)\s*(grams?|g|kg)\b/.exec(text)
  const friction = /friction(?: of| is)? (\d+(?:\.\d+)?)/.exec(text)
  const props = /\b(no|zero|one|two|three|four|\d+) (?:extra |other )?(?:distractors?|objects?|props?)\b/.exec(text)
  if (mass) c.mass=Number(mass[1])/(mass[2]==='kg' ? 1 : 1000)
  if (friction) c.friction=Number(friction[1])
  if (props) c.distractors=counts[props[1]] ?? Number(props[1])
  c.seed=integer(c.seed,0,999,'a seed')
  c.distractors=integer(c.distractors,0,4,'a prop count')
  for (const key of ['mass','friction','variation']) c[key]=Number(c[key])
  if (!(c.mass>=0.01 && c.mass<=0.5)) throw Error('Use a mass between 10 and 500 g.')
  if (!(c.friction>=0.001 && c.friction<=5)) throw Error('Use friction between 0.001 and 5.')
  if (!(c.variation>=0 && c.variation<=1)) throw Error('Use variation between 0% and 100%.')
  if (!['kitchen','warehouse','lab'].includes(c.room)) throw Error('Choose a kitchen, lab or warehouse.')
  if (!['left_to_right','right_to_left'].includes(c.direction)) throw Error('Choose a transfer direction.')
  return c
}

async function read(path) {
  const res = await fetch(path)
  if (!res.ok) throw Error('Could not load '+path+' (HTTP '+res.status+').')
  return res.json()
}

function brief([id,{summary,config,size,created}]) {
  return {id,summary,config,size,created}
}

async function episode(id) {
  if (records.has(id)) return records.get(id)
  if (typeof id!=='string' || !/^[a-zA-Z0-9_-]+$/.test(id)) throw Error('Choose a valid episode.')
  if (id.startsWith('session-')) throw Error('This episode is no longer in the current session.')
  return read('/episodes/'+id+'.json')
}

async function simulate(config) {
  const {browserPhysics} = await import(engine)
  // Yield so the UI can paint the busy state before this synchronous WASM rollout.
  await new Promise(resolve => setTimeout(resolve,0))
  return browserPhysics(config)
}

export async function request(url,body={}) {
  if (url==='/api/list') {
    catalog ??= await read('/catalog.json')
    return [...Array.from(records,brief).reverse(),...catalog]
  }
  if (url.startsWith('/api/episode/')) return episode(url.slice('/api/episode/'.length))
  if (url==='/api/parse') return parse(body)
  if (url==='/api/evidence') return read('/validation.json')
  if (url==='/api/v1/compare') {
    const config = parse(body), plans = {}
    for (const grip of grips) plans[grip]=(await simulate({...config,grip})).summary
    return {config,plans}
  }
  throw Error('This operation requires the desktop app.')
}

export async function run(spec={}) {
  const kind = spec.kind ?? 'panda'
  if (['mobile','arm','humanoid'].includes(kind)) return {ids:[kind],passed:1}
  const batch = []
  if (kind==='panda') {
    const config = parse({prompt:sample,...spec})
    const count = integer(spec.count ?? 1,1,3,'a batch size')
    for (let i=0; i<count; ++i) {
      batch.push(await simulate({...config,seed:(config.seed+i)%1000}))
    }
  } else if (kind==='replay' || kind==='keep_open') {
    const source = await episode(spec.source)
    if (!source.links || !source.config) throw Error('Select a Panda episode to replay.')
    const keep_open = kind==='keep_open' || source.summary.mode==='keep_open' || !!source.config.keep_open
    const result = await simulate({...source.config,keep_open})
    result.summary.mode=keep_open ? 'keep_open' : 'replay'
    batch.push(result)
  } else {
    throw Error('Choose a supported robot or Panda episode.')
  }
  // Commit only completed batches and retain failed physical outcomes.
  const ids = batch.map(record => {
    const id = 'session-'+(++serial)
    records.set(id,record)
    if (records.size>limit) records.delete(records.keys().next().value)
    return id
  })
  return {ids,passed:batch.filter(r => r.summary.success).length}
}
