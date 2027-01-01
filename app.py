import math
import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, Response, jsonify, request

with open(Path(__file__).with_name("DecisionTree.pkl"), "rb") as f:
    model = pickle.load(f)

app = Flask(__name__)
FEATURES = list(model.feature_names_in_)
RISK_CLASS = 1  # assumed: class 1 = student at risk of dropping out

# name: (label, min, max, step, default, group). step 0 means a Yes/No switch.
FIELDS = {
    "final_gpa": ("Final GPA", 0, 4, .01, 2.6, "Grades"),
    "sem1_gpa": ("Semester 1 GPA", 0, 4, .01, 2.6, "Grades"),
    "sem2_gpa": ("Semester 2 GPA", 0, 4, .01, 2.6, "Grades"),
    "sem1_credits_passed_pct": ("Sem 1 credits passed (%)", 0, 100, 1, 80, "Grades"),
    "high_school_gpa": ("High school GPA", 0, 4, .01, 2.9, "Grades"),
    "admission_score": ("Admission score", 0, 100, 1, 70, "Grades"),
    "attendance_pct": ("Attendance (%)", 0, 100, 1, 78, "Habits"),
    "study_hours_week": ("Study hours a week", 0, 40, .5, 9, "Habits"),
    "lms_logins_week": ("Online portal logins a week", 0, 30, 1, 7, "Habits"),
    "part_time_job_hours": ("Job hours a week", 0, 40, 1, 12, "Habits"),
    "stress_index": ("Stress (1 to 10)", 1, 10, .1, 5, "Habits"),
    "scholarship": ("Has a scholarship", 0, 1, 0, 0, "Background"),
    "tuition_debt": ("Owes tuition", 0, 1, 0, 0, "Background"),
    "first_generation": ("First in family at college", 0, 1, 0, 0, "Background"),
}


# share of the tree's total impurity reduction due to each input (sums to 1)
WEIGHTS = {n: float(w) for n, w in zip(FEATURES, model.feature_importances_)}


def explain(row):
    """Follow the tree from root to leaf and list every rule used."""
    tree, node, path = model.tree_, 0, []
    x = row.to_numpy(dtype="float32")
    for node_id in model.decision_path(row).indices:
        node = int(node_id)
        i = tree.feature[node]
        if tree.children_left[node] == -1:
            break
        t = float(tree.threshold[node])
        meta = FIELDS[FEATURES[i]]
        if meta[3] == 0:
            rule = f"{meta[0]}: {'No' if x[0][i] <= t else 'Yes'}"
        else:
            rule = f"{meta[0]} {'≤' if x[0][i] <= t else '>'} {round(t, 2):g}"
        path.append(rule)
    return path, int(tree.n_node_samples[node])


@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    try:
        values = {n: float(data[n]) for n in FEATURES}
        for n, v in values.items():
            lo, hi = FIELDS[n][1:3]
            if not math.isfinite(v) or not lo <= v <= hi:
                raise ValueError(n)
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Every field needs a number inside its range."), 400
    row = pd.DataFrame([values], columns=FEATURES)
    probs = model.predict_proba(row)[0]
    risk = float(probs[list(model.classes_).index(RISK_CLASS)])
    path, samples = explain(row)
    return jsonify(risk=risk, at_risk=int(model.predict(row)[0]) == RISK_CLASS,
                   path=path, samples=samples)


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Student Dropout Risk</title>
<link href="https://fonts.googleapis.com/css2?family=Sora:wght@400;600;800&display=swap" rel="stylesheet">
<script src="https://cdnjs.cloudflare.com/ajax/libs/react/18.3.1/umd/react.production.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/react-dom/18.3.1/umd/react-dom.production.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/babel-standalone/7.26.4/babel.min.js"></script>
<style>
:root{--c:#2ee6a8}
*{box-sizing:border-box}
body{margin:0;font-family:Sora,system-ui,sans-serif;color:#eef0ff;background:#0d1030;min-height:100vh}
main{display:grid;grid-template-columns:300px minmax(0,1fr) 300px;grid-template-rows:auto minmax(640px,calc(100vh - 80px)) auto;gap:14px;padding:16px;}
header{grid-column:1/-1;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px}
h1{font-size:1.35rem;margin:0}h2{font-size:.95rem;margin:4px 0 10px}
.card{background:linear-gradient(160deg,#1d2260,#161a48);border:1px solid #ffffff1c;border-radius:18px;padding:14px 16px;overflow:auto;min-height:0}
.hero{position:relative;overflow:hidden;background:radial-gradient(circle at 50% 42%,color-mix(in srgb,var(--c) 28%,transparent),transparent 62%),#11143a;transition:background .5s}
#scene{position:absolute;inset:0}
.read{position:absolute;left:0;right:0;bottom:18px;text-align:center;padding:0 14px}
.read b{display:block;font-size:4rem;line-height:1;color:var(--c);text-shadow:0 0 30px var(--c)}
.read strong{font-size:1.2rem}
.read p{margin:6px 0 0;color:#b9bee8;font-size:.82rem}
label{display:block;margin:0 0 11px;font-size:.78rem}
label div{display:flex;justify-content:space-between;gap:8px;margin-bottom:3px}
input{accent-color:var(--c)}input[type=range]{width:100%;margin:0}input[type=checkbox]{width:18px;height:18px;margin:0}
button{font:600 .82rem Sora,sans-serif;color:#eef0ff;background:#ffffff14;border:1px solid #ffffff30;border-radius:10px;padding:8px 14px;margin-left:8px;cursor:pointer}
button:hover,button:focus-visible{border-color:var(--c);background:#ffffff22}
ol{margin:0;padding-left:20px;font-size:.78rem;line-height:1.9;color:#c9cdf2}
small{color:#9ca3d8}
.weights{grid-column:1/-1;overflow:visible}.weights p{margin:0 0 12px;font-size:.8rem;color:#b9bee8}
.bar{display:grid;grid-template-columns:minmax(110px,220px) 1fr 52px;gap:12px;align-items:center;font-size:.8rem;margin:7px 0}
.bar i{background:#ffffff12;border-radius:9px;height:12px}.bar u{display:block;height:100%;border-radius:9px;background:linear-gradient(90deg,#6d7cff,#2ee6a8)}
.bar b{text-align:right}
.hero #scene{bottom:310px}
.read b{letter-spacing:.08em}
.story{position:relative;height:190px;overflow:hidden;border-bottom:3px solid #ffffff30;margin-bottom:12px}
.stairs{position:absolute;left:4%;bottom:0;display:flex;align-items:flex-end}
.stairs span{width:30px;background:linear-gradient(#2ee6a8,#12795c);border-top:4px solid #b2ffe4}
.story em{position:absolute;font:800 .65rem Sora,sans-serif;font-style:normal;letter-spacing:.1em}
.stairs em{left:0;bottom:-0px;padding:0 0 6px 6px;color:#fff}
.door{position:absolute;right:5%;bottom:0;width:60px;height:116px;border:4px solid #ff5d73;border-bottom:0;border-radius:8px 8px 0 0;background:#05061a}
.door em{top:8px;left:0;width:100%;text-align:center;color:#ff5d73}
.walker{position:absolute;bottom:0;left:calc(50% - 22px);width:44px;height:80px}
.walker svg{width:100%;height:100%;overflow:visible;fill:none;stroke:var(--c);stroke-width:6;stroke-linecap:round;stroke-linejoin:round}
.walker .face{fill:#ffe0a3;stroke-width:3}.walker .ink{fill:#17204d;stroke:none}
.walker .mouth{stroke:#17204d;stroke-width:3}.walker .cap{fill:#ffd43b;stroke:#ffd43b;stroke-width:2}
.walker .tear{fill:#63c7ff;stroke:none;animation:tear 1.2s ease-in infinite}
.legA,.legB{transform-origin:30px 72px;animation:step .4s ease-in-out infinite alternate}
.legB{animation-direction:alternate-reverse}
.stay .walker{animation:climb 6s ease-in-out infinite}
.stay .body{animation:cheer .6s ease-in-out infinite}
.stay i{position:absolute;top:-12px;width:7px;height:11px;animation:fall 1.8s linear infinite both}
.leave .walker{animation:trudge 7s linear infinite}
.leave .head{transform:rotate(14deg);transform-origin:30px 40px}
.leave .legA,.leave .legB{animation-duration:.9s}
@keyframes climb{0%{left:calc(50% - 22px);bottom:0}25%{left:calc(4% + 120px);bottom:0}
31%{left:calc(4% + 101px);bottom:46px}37%{left:calc(4% + 83px);bottom:22px}
43%{left:calc(4% + 68px);bottom:68px}49%{left:calc(4% + 53px);bottom:44px}
55%{left:calc(4% + 38px);bottom:90px}61%{left:calc(4% + 23px);bottom:66px}
67%{left:calc(4% + 8px);bottom:112px}73%,100%{left:calc(4% - 7px);bottom:88px}}
@keyframes trudge{0%{left:calc(50% - 22px);opacity:0}8%{opacity:1}80%{opacity:1}100%{left:calc(95% - 52px);opacity:0;transform:scale(.85)}}
@keyframes cheer{50%{transform:translateY(-7px)}}
@keyframes tear{to{transform:translateY(20px);opacity:0}}
@keyframes fall{to{transform:translateY(205px) rotate(320deg)}}
@keyframes step{from{transform:rotate(-14deg)}to{transform:rotate(14deg)}}
@media(prefers-reduced-motion:reduce){.story *{animation:none!important}.stay i{display:none}.stay .walker{left:calc(4% - 7px);bottom:88px}.leave .walker{left:calc(95% - 85px)}}
@media(max-width:1000px){main{grid-template-columns:1fr;grid-template-rows:none}.hero{height:640px;order:-1}header{order:-2}}
</style></head><body><div id="root"><p style="padding:20px">Loading… If this stays, check your connection or ad blocker and reload.</p></div>
<script type="text/babel">
const {useState,useEffect,useRef} = React;
const FIELDS = __FIELDS__;
const WEIGHTS = __WEIGHTS__;
const RANKED = Object.entries(WEIGHTS).sort((a,b)=>b[1]-a[1]);
const start = Object.fromEntries(Object.entries(FIELDS).map(([k,f])=>[k,f[4]]));
const PRESETS = {
  "Typical student": start,
  "Thriving student": {...start,final_gpa:3.4,sem1_gpa:3.4,sem2_gpa:3.4,attendance_pct:92,study_hours_week:15,scholarship:1,stress_index:2,part_time_job_hours:0},
  "Struggling student": {...start,final_gpa:1.4,sem1_gpa:1.4,sem2_gpa:1.6,attendance_pct:60,study_hours_week:3,tuition_debt:1,stress_index:8.5,part_time_job_hours:30}
};

function Orb({risk}){
  const box = useRef(), target = useRef(risk);
  target.current = risk;
  useEffect(()=>{
    if(!window.THREE) return;
    let r;
    try { r = new THREE.WebGLRenderer({antialias:true,alpha:true}); } catch(e) { return; }
    const el = box.current, scene = new THREE.Scene(), cam = new THREE.PerspectiveCamera(45,1,.1,100);
    cam.position.z = 8.5; r.setPixelRatio(Math.min(devicePixelRatio,2)); el.appendChild(r.domElement);
    const N = 2600, pos = new Float32Array(N*3);
    for(let i=0;i<N;i++){
      const y = 1-2*(i+.5)/N, q = Math.sqrt(1-y*y), a = i*2.39996;
      pos.set([Math.cos(a)*q*1.75, y*1.75, Math.sin(a)*q*1.75], i*3);
    }
    const geo = new THREE.BufferGeometry(); geo.setAttribute("position",new THREE.BufferAttribute(pos.slice(),3));
    const dots = new THREE.Points(geo,new THREE.PointsMaterial({size:.045}));
    const ring = (radius,width,arc,opacity)=>new THREE.Mesh(new THREE.TorusGeometry(radius,width,12,160,arc),new THREE.MeshBasicMaterial({transparent:true,opacity}));
    const track = ring(2.35,.05,Math.PI*2,.18);
    let gauge = ring(2.35,.09,.01,1), shown = 0, t = 0, mx = 0, my = 0, id;
    const orbit = ring(2.75,.01,Math.PI*2,.4);
    const world = new THREE.Group(); world.position.y = .55; world.add(dots,track,gauge,orbit); scene.add(world);
    const safe = new THREE.Color("#2ee6a8"), bad = new THREE.Color("#ff5d73"), color = safe.clone();
    const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const move = e=>{mx=e.clientX/innerWidth-.5; my=e.clientY/innerHeight-.5;};
    const size = ()=>{r.setSize(el.clientWidth,el.clientHeight); cam.aspect=el.clientWidth/el.clientHeight; cam.position.z=Math.max(8.5,7.5/cam.aspect); cam.updateProjectionMatrix();};
    addEventListener("pointermove",move); addEventListener("resize",size); size();
    const loop = ()=>{
      const k = target.current;
      shown += (k-shown)*.07; color.lerp(k>.5?bad:safe,.07);
      [dots,track,gauge,orbit].forEach(o=>o.material.color.copy(color));
      gauge.geometry.dispose();
      gauge.geometry = new THREE.TorusGeometry(2.35,.09,12,160,Math.max(.02,shown*Math.PI*2));
      gauge.rotation.z = Math.PI/2; gauge.scale.x = -1;
      t += calm?0:.012+k*.02;
      const p = geo.attributes.position.array, amp = calm?0:.04+shown*.14;
      for(let i=0;i<N*3;i+=3){
        const w = 1+Math.sin(pos[i]*3+t*2)*Math.cos(pos[i+1]*3+t)*amp;
        p[i]=pos[i]*w; p[i+1]=pos[i+1]*w; p[i+2]=pos[i+2]*w;
      }
      geo.attributes.position.needsUpdate = true;
      dots.rotation.set(my*.8, t*.4+mx*1.5, 0);
      world.rotation.set(my*.3, mx*.4, 0);
      orbit.rotation.set(1.25, t*.3, 0);
      r.render(scene,cam); id = requestAnimationFrame(loop);
    };
    loop();
    return ()=>{cancelAnimationFrame(id); removeEventListener("pointermove",move); removeEventListener("resize",size); r.dispose(); r.domElement.remove();};
  },[]);
  return <div id="scene" ref={box} aria-hidden="true"/>;
}

function Story({leave}){
  return <div className={"story "+(leave?"leave":"stay")} aria-hidden="true">
    <div className="stairs">{[88,66,44,22].map(h=><span key={h} style={{height:h}}/>)}<em>SUCCESS</em></div>
    <div className="door"><em>EXIT</em></div>
    {!leave && Array.from({length:24},(_,i)=>
      <i key={i} style={{left:(i*41%100)+"%",background:["#ffd43b","#2ee6a8","#6d7cff","#ff8fc7"][i%4],animationDelay:(i%8)*.2+"s"}}/>)}
    <div className="walker">
      <svg viewBox="0 0 60 110">
        <g className="body">
          <g className="head">
            <circle cx="30" cy="22" r="17" className="face"/>
            <circle cx="24" cy="19" r="2.5" className="ink"/><circle cx="36" cy="19" r="2.5" className="ink"/>
            <path className="mouth" d={leave?"M22 32Q30 24 38 32":"M21 26Q30 39 39 26Z"}/>
            {!leave && <path className="cap" d="M30 -4 52 4 30 12 8 4Z"/>}
            {leave && <path className="tear" d="M23 23q-4 7 0 8t0-8"/>}
          </g>
          <path d="M30 40V72"/>
          <path className="arms" d={leave?"M30 47Q22 58 22 76M30 47Q38 58 39 76":"M30 50 12 30M30 50 48 30"}/>
        </g>
        <path className="legA" d="M30 72 20 104"/><path className="legB" d="M30 72 40 104"/>
      </svg>
    </div>
  </div>;
}

function App(){
  const [v,setV] = useState(start), [res,setRes] = useState(null), [err,setErr] = useState("");
  useEffect(()=>{
    const ctl = new AbortController();
    const timer = setTimeout(async()=>{
      try{
        const r = await fetch("/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(v),signal:ctl.signal});
        const d = await r.json();
        if(!r.ok) throw new Error(d.error);
        setRes(d); setErr("");
        document.documentElement.style.setProperty("--c",d.at_risk?"#ff5d73":"#2ee6a8");
      }catch(e){ if(e.name!=="AbortError"){setRes(null);setErr("No prediction. Move a control to retry.");} }
    },250);
    return ()=>{clearTimeout(timer);ctl.abort();};
  },[v]);
  const control = ([k,[name,min,max,step]])=>
    <label key={k}><div><span>{name} <small>(weight {(WEIGHTS[k]*100).toFixed(1)}%)</small></span>
      {step ? <b>{v[k]}</b> : <input type="checkbox" checked={!!v[k]} onChange={e=>setV({...v,[k]:e.target.checked?1:0})}/>}</div>
      {step ? <input type="range" min={min} max={max} step={step} value={v[k]} onChange={e=>setV({...v,[k]:+e.target.value})}/> : null}
    </label>;
  const group = g=><div><h2>{g}</h2>{Object.entries(FIELDS).filter(([k,f])=>f[5]===g).map(control)}</div>;
  return <main>
    <header><h1>Student Dropout Risk</h1>
      <div>{Object.keys(PRESETS).map(n=><button key={n} onClick={()=>setV(PRESETS[n])}>{n}</button>)}</div></header>
    <section className="card">{group("Grades")}{group("Background")}</section>
    <section className="card hero">
      <Orb risk={res?res.risk:0}/>
      <div className="read" aria-live="polite">
        {res && <Story key={res.at_risk?"leave":"stay"} leave={res.at_risk}/>}
        <b>{res?(res.at_risk?"LEAVE":"STAY"):"..."}</b>
        <strong>{err || (res?"Dropout risk "+Math.round(res.risk*100)+"%":"Calculating")}</strong>
      </div>
    </section>
    <section className="card">{group("Habits")}
      <h2>Why this result</h2>{res && <ol>{res.path.map((p,i)=><li key={i}>{p}</li>)}</ol>}
    </section>
    <section className="card weights">
      <h2>Weight of every input in the model</h2>
      <p>How much each input shaped the tree across all training data. It is the same for every student.</p>
      {RANKED.map(([k,w])=><div className="bar" key={k}><span>{FIELDS[k][0]}</span>
        <i><u style={{width:(w/RANKED[0][1]*100)+"%"}}/></i><b>{(w*100).toFixed(1)}%</b></div>)}
    </section>
  </main>;
}
ReactDOM.createRoot(document.getElementById("root")).render(<App/>);
</script></body></html>"""


@app.get("/")
def home():
    page = PAGE.replace("__FIELDS__", app.json.dumps(FIELDS, sort_keys=False))
    return Response(page.replace("__WEIGHTS__", app.json.dumps(WEIGHTS)),
                    mimetype="text/html")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))