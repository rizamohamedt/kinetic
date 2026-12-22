"""Small English task grammar. Every supported physical setting is explicit."""
import re
from studio_engine.scene import COLORS, normalize

EXAMPLE='A kitchen where a robot arm puts the red mug in the white bowl.'
NOUN={'mug':'mug','cup':'mug','coffee mug':'mug','block':'block','cube':'block','brick':'block','can':'cylinder','cylinder':'cylinder','bowl':'bowl','tray':'tray','basket':'bin','box':'bin','bin':'bin','pedestal':'pedestal','platform':'pedestal','stand':'pedestal'}
COLOR={**{s:s for s in COLORS},'grey':'gray','violet':'purple','scarlet':'red','azure':'blue','gold':'yellow'}
MATCH=re.compile(r'\b(?:('+'|'.join(COLOR)+r')\s+)?('+'|'.join(NOUN)+r')\b')
COUNT={'no':0,'zero':0,'one':1,'two':2,'three':3,'four':4}

def parse(prompt, settings=None):
    if not isinstance(prompt,str) or not (3<=len(prompt.strip())<=400):
        raise ValueError('Write a pick and place task in 3–400 characters.')
    text=re.sub(r'[-_/\s]+',' ',prompt.lower())
    items=[(NOUN[m[2]],COLOR.get(m[1])) for m in MATCH.finditer(text)]
    targets=[v for v in items if v[0] in ('mug','block','cylinder')]
    goals=[v for v in items if v[0] in ('bowl','tray','bin','pedestal')]
    if len(targets)!=1 or len(goals)!=1:
        raise ValueError('Choose one mug, block or cylinder and one bowl, tray, bin or pedestal.')
    if re.search(r"\b(?:not|never|don.t|don t|avoid|pour|rotate|throw|fold|push|unstack|empty|flip|stir|wash|open|close)\b",text):
        raise ValueError('This workspace supports a single pick and place. Try “Place the red mug in a white bowl.”')
    if not re.search(r'\b(?:stack\w*|place\w*|drop\w*|put\w*|move\w*|movin\w*|placin\w*|transfer\w*|lift\w*|pick\w*|carry\w*|into|to|in|on)\b',text):
        raise ValueError('Describe a pick and place action.')
    cfg={'prompt':prompt.strip(),'object':targets[0][0],'color':targets[0][1] or 'red','goal':goals[0][0],'goal_color':goals[0][1] or 'white','wrist':True}
    for key in ('seed','mass','friction','distractors','variation','direction','room','grip'):
        if settings is not None and key in settings:cfg[key]=settings[key]
    if cfg.get('grip','standard') not in ('standard','firm','precision'):raise ValueError('Choose Standard, Firm or Precision.')
    if 'warehouse' in text: cfg['room']='warehouse'
    elif re.search(r'\b(?:lab|laboratory)\b',text): cfg['room']='lab'
    elif 'kitchen' in text: cfg['room']='kitchen'
    if re.search(r'right to (?:the )?left|(?:into|in|on|to) (?:the )?left|on the right (?:in|to|into)',text):
        cfg['direction']='right_to_left'
    elif 'left to right' in text:cfg['direction']='left_to_right'
    for pattern,key in [(r'(?:weighing |mass )?(\d+(?:\.\d+)?)\s*(grams?|g|kg)\b','mass'),
                        (r'friction(?: of| is)? (\d+(?:\.\d+)?)','friction')]:
        found=re.search(pattern,text)
        if found:
            cfg[key]=float(found[1])/(1000 if key=='mass' and found[2]!='kg' else 1)
    m=re.search(r'\b(no|zero|one|two|three|four|\d+) (?:extra |other )?(?:distractors?|objects?|props?)\b',text)
    if m:cfg['distractors']=int(COUNT.get(m[1],m[1]))
    for k in ['seed','distractors','mass','friction','variation']:
        if k in cfg:cfg[k]=float(cfg[k])
    if cfg.get('mass',.08)>.5 or cfg.get('mass',.08)<.01:raise ValueError('Use a mass between 10 and 500 g.')
    return normalize(cfg)
