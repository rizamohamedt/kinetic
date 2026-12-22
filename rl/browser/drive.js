import {route, run} from "./engine.js";

const $ = id => document.getElementById(id);
const revision = "b175c82197b10e64bf4c7c4671a9205f9d5f6a9a";
const configURL = "https://huggingface.co/rizamohamed/kinetic-rl/resolve/" + revision + "/config.json";
const expected = "8d33fde3ba6d0d42845305b3843316abbccffeeb9f6432b1bc807ff08a59ef82";
let weights, trial, animation, start;

// The checkpoint contains the actual policy coefficients. Request it only
// after a visitor asks for a simulation. Reuse it for all subsequent trials.
async function loadPolicy() {
  if (weights) return weights;
  const response = await fetch(configURL, {credentials:"omit", cache:"force-cache"});
  if (!response.ok) throw new Error("Weights unavailable");
  const bytes = await response.arrayBuffer();
  const hash = await crypto.subtle.digest("SHA-256", bytes);
  const digest = Array.from(new Uint8Array(hash), x => x.toString(16).padStart(2,"0")).join("");
  if (digest !== expected) throw new Error("Checkpoint changed");
  const config = JSON.parse(new TextDecoder().decode(bytes));
  if (config.name !== "kinetic-rl" || config.control_hz !== 20) throw new Error("Invalid policy");
  weights = config.rover.weights;
  return weights;
}

function plot(name, controller, color, i) {
  const canvas = $(name), ctx = canvas.getContext("2d");
  const path = trial[controller];
  ctx.setTransform(2,0,0,2,0,0);
  ctx.clearRect(0,0,480,353);
  const xy = a => [240 + a[0]*172, 176 - a[1]*172];
  function line(points, width, ink, pattern=[]) {
    ctx.lineWidth = width;
    ctx.strokeStyle = ink;
    ctx.setLineDash(pattern);
    ctx.beginPath();
    for (const p of points) ctx.lineTo(...p);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  function dot(p, r, fill, edge) {
    ctx.beginPath(); ctx.arc(...p,r,0,2*Math.PI);
    ctx.fillStyle = fill; ctx.fill();
    if (edge) {ctx.strokeStyle=edge; ctx.lineWidth=2; ctx.stroke();}
  }
  ctx.lineCap="round"; ctx.lineJoin="round";
  for(let x=0; x<480; x+=24) line([[x,0],[x,353]],1,"#e6ecf4");
  for(let y=0; y<353; y+=24) line([[0,y],[480,y]],1,"#e6ecf4");
  const obstacle = xy(trial.obstacle), goal = xy(trial.points[2]);
  dot(obstacle,trial.obstacle_radius*172,"#5c6d83","#3f516a");
  dot(obstacle,19,"#5c6d83","#9caec2");
  dot(goal,31,"#d1f3ea","#058563");
  dot(goal,21,"#73ceb5");
  const markers=trial.points.slice(0,2).map(xy);
  if(!path) line([xy(trial.start),...markers,goal],2,"#98a9c0",[5,7]);
  for(const [index,p] of markers.entries()){
    dot(p,16,"#ffda8d","#9d650f");
    ctx.font="bold 20px Inter, sans-serif";
    ctx.textAlign="center";
    ctx.fillStyle="#493205";
    ctx.fillText(String(index+1),p[0],p[1]+7);
  }
  if(path) line(path.xy.slice(0,i+1).map(xy),4,color);
  const pos=path ? path.xy[i] : trial.start;
  ctx.save(); ctx.translate(...xy(pos)); ctx.rotate(-(path ? path.heading[i] : trial.yaw));
  ctx.fillStyle="#142136";
  for(const y of [-26,14]) {
    ctx.beginPath(); ctx.roundRect(-15,y,30,12,4); ctx.fill();
  }
  ctx.beginPath(); ctx.roundRect(-23,-18,46,36,7);
  ctx.fillStyle=color; ctx.fill();
  ctx.lineWidth=2; ctx.strokeStyle="#192f47"; ctx.stroke();
  line([[-4,-9],[7,0],[-4,9]],4,"white");
  line([[17,-12],[17,12]],2,"white");
  ctx.restore();
  let message="Ready";
  if (path) {
    if (path.passed && i/20>=path.parked_s) message="Parked "+path.parked_s.toFixed(2)+" s";
    else if (i===120) message="Missed";
    else message=path.speed[i].toFixed(2)+" m/s";
  }
  $(name+"-result").value=message;
  $(name+"-stats").textContent = path ?
    "Final error "+path.goal_error_cm.toFixed(2)+" cm · Min. gap "+path.clearance_cm.toFixed(1)+" cm" :
    controller === "learned" ? "8 learned coefficients" : controller === "stock" ? "Original feedback gains" : "Validation-tuned gains";
}

function draw(i) {
  $("frame").value=i;
  $("clock").value=(i/20).toFixed(2)+" / 6.00 s";
  plot("left","learned","#145ed1",i);
  plot("right",$("compare").value,"#bf480f",i);
}
function pause() {
  cancelAnimationFrame(animation);
  animation=null; $("play").textContent="Play";
}
function play(){
  if(animation) return pause();
  const i = $("frame").valueAsNumber;
  start=performance.now()-(i===120?0:i*50);
  $("play").textContent="Pause";
  function tick(now){
    const frame=Math.max(0,Math.min(120,Math.floor((now-start)/50)));
    if (frame!==$("frame").valueAsNumber) draw(frame);
    if(frame===120) pause();
    else animation=requestAnimationFrame(tick);
  }
  animation=requestAnimationFrame(tick);
}
function inputs(){
  return {task:$("route").value,yawDelta:$("yaw").valueAsNumber,dockDelta:$("dock").valueAsNumber};
}
function ready(active){
  for(const key of ["frame","play","save"]) $(key).disabled=!active;
}
function preview(){
  pause();
  trial=route(inputs());
  const custom=trial.yawDelta || trial.dockDelta;
  $("angle").value=trial.yawDelta+"°";
  $("shift").value=trial.dockDelta+" cm";
  $("seed").textContent=(custom ? "Custom · base " : "Seed ")+trial.seed;
  $("state").textContent=weights ? "Ready to simulate the new route." :
    "Run loads the trained policy from Hugging Face and starts MuJoCo locally.";
  ready(false);
  draw(0);
}
$("setup").addEventListener("submit",async e=>{
  e.preventDefault();
  const scene=inputs();
  pause(); ready(false);
  $("setup").querySelector("fieldset").disabled=true;
  $("reset").disabled=true;
  $("state").textContent="Loading the rover and running three controllers…";
  try {
    trial=await run(scene,await loadPolicy());
    $("state").textContent="Simulated in this browser · 20 Hz control · 500 Hz physics";
    ready(true); draw(0);
    if(matchMedia("(prefers-reduced-motion: reduce)").matches) draw(120);
    else play();
  } catch (error) {
    console.error(error);
    $("state").textContent="Could not load the model or simulator. Check your connection and retry.";
  } finally {
    $("setup").querySelector("fieldset").disabled=false;
    $("reset").disabled=false;
  }
});
$("save").onclick=()=>{
  const data=JSON.stringify({policy:configURL,...trial},null,2);
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([data],{type:"application/json"}));
  a.download="kinetic-"+trial.task+"-"+trial.seed+".json";
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),2000);
};
$("play").onclick=play;
$("frame").oninput=()=>{pause();draw($("frame").valueAsNumber);};
$("compare").onchange=()=>draw($("frame").valueAsNumber);
$("reset").onclick=()=>{$("yaw").value=0; $("dock").value=0; preview();};
for (const id of ["yaw","dock","route"]) $(id).oninput=preview;
document.addEventListener("visibilitychange",()=>{if(document.hidden) pause();});
preview();
