"""Build an offline interactive 3D viewer and report screenshots.

The generated HTML embeds the official Initial/Target arrays and independently
replay-verified final results. It uses only browser Canvas/JavaScript at view
time; no CDN, server, or optimization run is needed to open it.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
ESA_DIR = ROOT / "SpOC3-main" / "Challenge 3 Programmable Cubes"
sys.path.insert(0, str(ESA_DIR))
sys.path.insert(0, str(ROOT))

from verify_results import verify  # noqa: E402

SCENARIOS = ("ISS", "JWST", "Enterprise")
DEFAULT_RESULTS = {
    "ISS": ROOT / "results/occupied_target_chain_planner_resumable/occupied_target_chain_ISS_seed_2026_148_verified_20261124T171921_501414Z/iss_result.json",
    "JWST": ROOT / "results/single_cube_route_sweep/JWST_548_deadline_audited/single_cube_route_sweep_JWST_seed_2026_20261208T191504_317630Z/jwst_seed_2026_result.json",
    "Enterprise": ROOT / "results/exact_target_placement/Enterprise/macro_search/enterprise_1236_verified_20261207T154728_685599Z.json",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for scenario in SCENARIOS:
        parser.add_argument(f"--{scenario.lower()}-result", type=Path,
                            default=DEFAULT_RESULTS[scenario])
    parser.add_argument("--output", type=Path,
                        default=ROOT / "visualizations" / "final_submission_20261208" / "interactive_cube_viewer.html")
    parser.add_argument("--screenshot-dir", type=Path,
                        default=ROOT / "visualizations" / "final_submission_20261208" / "screenshots")
    parser.add_argument("--no-screenshots", action="store_true",
                        help="Build the HTML only; skip Matplotlib PNGs.")
    return parser.parse_args(argv)


def _best_record(document: dict[str, Any]) -> dict[str, Any]:
    for key in ("best_verified_official_result", "best", "best_result"):
        value = document.get(key)
        if isinstance(value, dict) and "final_positions" in value and "chromosome" in value:
            return value
    if "final_positions" in document and "chromosome" in document:
        return document
    raise ValueError("Result JSON has no saved chromosome and final_positions.")


def _load_scenario(name: str, result_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    result_path = result_path.expanduser().resolve()
    if not result_path.is_file():
        raise FileNotFoundError(result_path)
    old_cwd = Path.cwd()
    try:
        audit = verify(name, result_path)
    finally:
        os.chdir(old_cwd)
    if audit["verification_status"] != "PASS":
        raise RuntimeError(f"Independent replay verification failed for {name}: {audit}")

    setup_path = ESA_DIR / "problems" / f"{name}.json"
    setup = json.loads(setup_path.read_text(encoding="utf-8"))
    data_dir = ESA_DIR / setup["path"]
    initial = np.asarray(np.load(data_dir / "Initial_Config.npy"), dtype=np.int64)
    cube_types = np.asarray(np.load(data_dir / "Initial_Cube_Types.npy"), dtype=np.int64)
    targets = np.asarray(np.load(data_dir / "Target_Config.npy"), dtype=np.int64)
    target_types = np.asarray(np.load(data_dir / "Target_Cube_Types.npy"), dtype=np.int64)
    document = json.loads(result_path.read_text(encoding="utf-8"))
    best = _best_record(document)
    final = np.asarray(best["final_positions"], dtype=np.int64)
    if final.shape != initial.shape or len(targets) != len(initial):
        raise ValueError(f"Unexpected configuration shape for {name}.")
    if int(best.get("commands", audit["commands"])) != audit["commands"]:
        raise ValueError(f"Saved command count disagrees with replay report for {name}.")
    if not np.array_equal(final, np.asarray(best["final_positions"], dtype=np.int64)):
        raise ValueError(f"Could not load saved final positions for {name}.")
    palette = list(setup.get("colours", []))
    type_count = int(max(cube_types.max(), target_types.max())) + 1
    if len(palette) < type_count:
        raise ValueError(f"Official palette for {name} has fewer colors than cube types.")
    payload = {
        "name": name,
        "cubeCount": int(len(initial)),
        "commandLimit": int(audit["command_limit"]),
        "extent": int(np.max(np.concatenate((initial, targets, final), axis=0).max(axis=0)
                              - np.concatenate((initial, targets, final), axis=0).min(axis=0) + 2)),
        "colors": palette[:type_count],
        "initial": initial.tolist(),
        "cubeTypes": cube_types.tolist(),
        "targets": targets.tolist(),
        "targetTypes": target_types.tolist(),
        "final": final.tolist(),
        "correct": int(audit["typed_target_count"]),
        "misplaced": int(audit["misplaced"]),
        "commands": int(audit["commands"]),
        "fitness": float(audit["official_udp_fitness"]),
        "replay": audit["verification_status"],
        "complete": bool(audit["all_positions_and_types_match_target"]),
        "resultPath": str(result_path.relative_to(ROOT).as_posix())
        if result_path.is_relative_to(ROOT) else str(result_path),
    }
    return payload, audit


def _html_document(scenarios: dict[str, dict[str, Any]]) -> str:
    data_json = json.dumps(scenarios, separators=(",", ":"), ensure_ascii=False)
    # Escape characters that can terminate an inline script tag.
    data_json = data_json.replace("</", "<\\/")
    return r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ESA SpOC-3 — Programmable Cubes</title>
<style>
:root{--ink:#172033;--muted:#607086;--line:#d9e1ec;--panel:#fff;--bg:#eef3f8;--blue:#2784d8}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,Segoe UI,Arial,sans-serif}
header{padding:18px 24px;background:#13233d;color:#fff}header h1{font-size:23px;margin:0 0 3px}header p{margin:0;color:#d2dced}
main{max-width:1440px;margin:auto;padding:16px}.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;box-shadow:0 3px 14px #243b5310;margin-bottom:14px;padding:14px}
.controls{display:flex;flex-wrap:wrap;gap:12px 18px;align-items:end}.control{display:flex;flex-direction:column;gap:4px}.control label,.subtle{font-size:12px;color:var(--muted)}select,input,button{font:inherit;border:1px solid #bcc9d8;border-radius:7px;padding:7px 9px;background:#fff;color:var(--ink)}button{cursor:pointer;background:#f8fafc}button:hover{border-color:var(--blue)}.check{display:flex;gap:6px;align-items:center;padding:8px 0}.check input{accent-color:#1775bd}
#scene{width:100%;height:min(68vh,720px);display:block;border-radius:8px;background:linear-gradient(#fbfdff,#f3f7fb);touch-action:none;cursor:grab}#scene:active{cursor:grabbing}.row{display:flex;flex-wrap:wrap;gap:14px;align-items:center}.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:9px;margin-top:11px}.stat{border:1px solid var(--line);border-radius:8px;padding:9px 11px;background:#fbfdff}.stat b{display:block;font-size:18px}.stat span{font-size:12px;color:var(--muted)}.progress{height:8px;background:#e5ebf2;border-radius:6px;overflow:hidden;margin-top:9px}.progress>i{height:100%;display:block;background:#29a56e}.legend{display:flex;flex-wrap:wrap;gap:7px 14px;margin-top:10px}.legend span{display:inline-flex;align-items:center;gap:6px;font-size:12px;color:#40516a}.swatch{width:12px;height:12px;border:1px solid #28364a;border-radius:3px}.edge{width:14px;height:10px;border:2px solid;border-radius:2px}.note{font-size:12px;color:var(--muted);margin:9px 0 0}.foot{font-size:12px;color:var(--muted);padding:0 3px 16px}#hover{min-height:24px;color:#243650;font-weight:600}.pill{display:inline-block;border-radius:99px;padding:2px 8px;font-size:11px;background:#e5f5ed;color:#17613e}.pill.partial{background:#fff4db;color:#805b08}
@media(max-width:700px){main{padding:8px}header{padding:14px}.panel{padding:10px}#scene{height:60vh}}
</style></head><body><header><h1>ESA SpOC-3 · Programmable Cubes</h1><p>Interactive comparison of official Initial and Target configurations with independently replay-verified results.</p></header>
<main><section class="panel controls">
<div class="control"><label for="scenario">Scenario</label><select id="scenario"></select></div>
<div class="control"><label for="stage">Displayed configuration</label><select id="stage"><option value="final">Verified final</option><option value="initial">Initial</option><option value="target">Target reference</option></select></div>
<div class="control"><label for="typeFilter">Cube type</label><select id="typeFilter"><option value="all">All types</option></select></div>
<label class="check"><input id="showTargets" type="checkbox" checked>Target outlines</label>
<label class="check"><input id="showCorrect" type="checkbox" checked>Correct cubes</label>
<label class="check"><input id="showWrong" type="checkbox" checked>Misplaced cubes</label>
<div class="control"><label for="cubeSearch">Find cube ID</label><input id="cubeSearch" type="number" min="0" placeholder="e.g. 57"></div>
<button id="findCube">Find</button><button id="resetView">Reset view</button>
</section>
<section class="panel"><canvas id="scene" aria-label="Interactive 3D cube configuration"></canvas><div id="hover">Hover over a cube for its ID, coordinates, type, and Target status.</div><div id="legend" class="legend"></div>
<div class="stats" id="stats"></div><div class="progress"><i id="progressBar"></i></div>
<p class="note" id="stageNote">Cube coordinates are shown in the ESA simulator's native x, y, z axes. Drag to rotate; Shift-drag or right-drag to pan; scroll to zoom.</p></section>
<div class="foot">The Target checker matches a cube's exact coordinate to an official Target cell of the same cube type. A partial final configuration is not shown as complete. This offline viewer does not execute or modify the simulator.</div></main>
<script>
const DATA=__DATA__;
const canvas=document.getElementById('scene'),ctx=canvas.getContext('2d');
const scenarioSel=document.getElementById('scenario'),stageSel=document.getElementById('stage'),typeSel=document.getElementById('typeFilter');
const targetsToggle=document.getElementById('showTargets'),correctToggle=document.getElementById('showCorrect'),wrongToggle=document.getElementById('showWrong');
let scenario=Object.keys(DATA)[0],cam={yaw:-0.72,pitch:0.53,zoom:1,panX:0,panY:0},hoverIndex=-1,highlightId=null,projected=[];
const GEOMETRY={};
const colorFix={k:'#15191f'};
for(const n of Object.keys(DATA)){const o=document.createElement('option');o.value=n;o.textContent=n;scenarioSel.appendChild(o)}
function colors(){return DATA[scenario].colors.map(c=>colorFix[c]||c)}
function targetKey(p,t){return `${p[0]},${p[1]},${p[2]}|${t}`}
function typedTargetSet(d){return new Set(d.targets.map((p,i)=>targetKey(p,d.targetTypes[i])))}
function configureTypes(){typeSel.innerHTML='<option value="all">All types</option>';colors().forEach((c,t)=>{const o=document.createElement('option');o.value=String(t);o.textContent=`Type ${t}`;typeSel.appendChild(o)})}
function cubeList(){const d=DATA[scenario],stage=stageSel.value;
 if(stage==='target')return d.targets.map((p,i)=>({pos:p,type:d.targetTypes[i],id:null,slot:i,correct:true}));
 const arr=stage==='initial'?d.initial:d.final,targets=typedTargetSet(d);
 return arr.map((p,i)=>({pos:p,type:d.cubeTypes[i],id:i,slot:null,correct:targets.has(targetKey(p,d.cubeTypes[i]))}));}
function geometry(){if(GEOMETRY[scenario])return GEOMETRY[scenario];const d=DATA[scenario],all=d.initial.concat(d.targets,d.final),lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];for(const p of all)for(let k=0;k<3;k++){lo[k]=Math.min(lo[k],p[k]);hi[k]=Math.max(hi[k],p[k])}const g={center:lo.map((v,k)=>(v+hi[k]+1)/2),extent:Math.max(...hi.map((v,k)=>v-lo[k]+2))};GEOMETRY[scenario]=g;return g}
function resize(){const r=canvas.getBoundingClientRect(),ratio=window.devicePixelRatio||1;canvas.width=Math.max(1,Math.floor(r.width*ratio));canvas.height=Math.max(1,Math.floor(r.height*ratio));ctx.setTransform(ratio,0,0,ratio,0,0);draw()}
function project(p){const g=geometry(),dx=p[0]-g.center[0],dy=p[1]-g.center[1],dz=p[2]-g.center[2];
 const cy=Math.cos(cam.yaw),sy=Math.sin(cam.yaw),cp=Math.cos(cam.pitch),sp=Math.sin(cam.pitch);const xr=dx*cy-dy*sy,yr=dx*sy+dy*cy;
 const screenY=yr*cp-dz*sp,depth=yr*sp+dz*cp;const scale=Math.min(canvas.clientWidth,canvas.clientHeight)*.82/g.extent*cam.zoom;
 return {x:canvas.clientWidth/2+cam.panX+xr*scale,y:canvas.clientHeight/2+cam.panY-screenY*scale,depth,scale};}
const VERTS=[[-.5,-.5,-.5],[.5,-.5,-.5],[.5,.5,-.5],[-.5,.5,-.5],[-.5,-.5,.5],[.5,-.5,.5],[.5,.5,.5],[-.5,.5,.5]];
const FACES=[[0,1,2,3],[4,7,6,5],[0,4,5,1],[1,5,6,2],[2,6,7,3],[3,7,4,0]];
const SHADE=[.72,1,.74,.82,.9,.65];
function shade(hex,f){const c=hex.startsWith('#')?hex:'#'+({midnightblue:'191970',darkorange:'ff8c00',snow:'fffafa',silver:'c0c0c0',gold:'ffd700',plum:'dda0dd',lightgray:'d3d3d3',limegreen:'32cd32',lightyellow:'ffffe0',firebrick:'b22222',royalblue:'4169e1',khaki:'f0e68c'}[hex.toLowerCase()]||'778899');const v=c.slice(1);if(v.length!==6)return hex;let out='#';for(let i=0;i<6;i+=2)out+=Math.min(255,Math.round(parseInt(v.slice(i,i+2),16)*f)).toString(16).padStart(2,'0');return out;}
function cubeVerts(c){return VERTS.map(v=>project([c.pos[0]+.5+v[0],c.pos[1]+.5+v[1],c.pos[2]+.5+v[2]]))}
function draw(){if(!ctx||!canvas.clientWidth)return;const w=canvas.clientWidth,h=canvas.clientHeight;ctx.clearRect(0,0,w,h);ctx.fillStyle='#f8fbfe';ctx.fillRect(0,0,w,h);
 const d=DATA[scenario],all=cubeList(),filter=typeSel.value;const visible=all.filter(c=>(filter==='all'||String(c.type)===filter)&&(c.correct?correctToggle.checked:wrongToggle.checked));projected=[];
 if(targetsToggle.checked&&stageSel.value!=='target'){ctx.save();ctx.strokeStyle='rgba(28,129,202,.24)';ctx.lineWidth=.75;for(const p of d.targets){const ghost={pos:p};const vv=cubeVerts(ghost);for(const [a,b] of [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]]){ctx.beginPath();ctx.moveTo(vv[a].x,vv[a].y);ctx.lineTo(vv[b].x,vv[b].y);ctx.stroke()}}ctx.restore()}
 const palette=colors(),faces=[];for(let i=0;i<visible.length;i++){const c=visible[i],vv=cubeVerts(c);const center=project(c.pos.map(v=>v+.5));projected.push({cube:c,x:center.x,y:center.y,r:Math.max(10,center.scale*.8)});for(let fi=0;fi<FACES.length;fi++){const ids=FACES[fi],pts=ids.map(j=>vv[j]);faces.push({pts,depth:pts.reduce((s,p)=>s+p.depth,0)/4,type:c.type,correct:c.correct,selected:c.id!==null&&c.id===highlightId,shade:SHADE[fi]})}}
 faces.sort((a,b)=>a.depth-b.depth);for(const f of faces){ctx.beginPath();ctx.moveTo(f.pts[0].x,f.pts[0].y);for(let j=1;j<f.pts.length;j++)ctx.lineTo(f.pts[j].x,f.pts[j].y);ctx.closePath();ctx.fillStyle=shade(palette[f.type]||'#aaa',f.shade);ctx.fill();ctx.strokeStyle=f.selected?'#111827':(stageSel.value==='target'?'#53647b':(f.correct?'#19a86b':'#d84545'));ctx.lineWidth=f.selected?2.4:.7;ctx.stroke()}
 const axisX=52,axisY=h-46;ctx.save();ctx.font='12px system-ui';ctx.fillStyle='#31435b';ctx.fillText('ESA axes',12,h-14);ctx.strokeStyle='#c63b3b';ctx.beginPath();ctx.moveTo(axisX,axisY);ctx.lineTo(axisX+25,axisY);ctx.stroke();ctx.fillText('x',axisX+28,axisY+4);ctx.strokeStyle='#29965f';ctx.beginPath();ctx.moveTo(axisX,axisY);ctx.lineTo(axisX-13,axisY-18);ctx.stroke();ctx.fillText('y',axisX-24,axisY-19);ctx.strokeStyle='#347cd1';ctx.beginPath();ctx.moveTo(axisX,axisY);ctx.lineTo(axisX,axisY-25);ctx.stroke();ctx.fillText('z',axisX+3,axisY-27);ctx.restore();
 updateStats();updateHover();}
function updateStats(){const d=DATA[scenario],s=stageSel.value;let correct=d.correct,commands=d.commands,fitness=d.fitness,replay=d.replay,label='Verified final';if(s==='initial'){correct=cubeList().filter(c=>c.correct).length;commands=0;fitness='—';replay='Initial reference';label='Initial'}if(s==='target'){correct=d.cubeCount;commands='—';fitness='—';replay='Target reference (not executed)';label='Target reference'}
 const pct=(100*correct/d.cubeCount).toFixed(1);document.getElementById('stats').innerHTML=`<div class="stat"><b>${d.cubeCount}</b><span>Total cubes · ${label}</span></div><div class="stat"><b>${correct}/${d.cubeCount}</b><span>Exact typed Target positions</span></div><div class="stat"><b>${d.cubeCount-correct}</b><span>Not yet at a compatible Target</span></div><div class="stat"><b>${pct}%</b><span>Placement match</span></div><div class="stat"><b>${commands}</b><span>Commands · limit ${d.commandLimit}</span></div><div class="stat"><b>${typeof fitness==='number'?fitness.toFixed(9):fitness}</b><span>Official ESA UDP fitness</span></div><div class="stat"><b>${replay}</b><span>Validation status</span></div>`;document.getElementById('progressBar').style.width=`${pct}%`;
 document.getElementById('stageNote').textContent=s==='target'?'This panel is the official Target reference. It is not a simulated result. Each Target cell is colored by its required cube type.':'Cube coordinates use the ESA simulator’s native x, y, z axes. Drag to rotate; Shift-drag or right-drag to pan; scroll to zoom. Target outlines may overlap current cubes.';
 const legend=document.getElementById('legend');legend.innerHTML='';colors().forEach((c,t)=>{const e=document.createElement('span');e.innerHTML=`<i class="swatch" style="background:${c}"></i>Type ${t}`;legend.appendChild(e)});if(s!=='target'){for(const [label,col] of [['Correct typed Target','#19a86b'],['Misplaced cube','#d84545'],['Official Target outline','#1c81ca']]){const e=document.createElement('span');e.innerHTML=`<i class="edge" style="border-color:${col}"></i>${label}`;legend.appendChild(e)}}}
function updateHover(){const e=document.getElementById('hover');if(hoverIndex<0||hoverIndex>=projected.length){e.textContent=highlightId===null?'Hover over a cube for its ID, coordinates, type, and Target status.':`Selected cube ${highlightId}.`;return}const c=projected[hoverIndex].cube;const label=c.id===null?`Target slot ${c.slot}`:`Cube ${c.id}`;e.innerHTML=`${label} · coordinate (${c.pos.join(', ')}) · type ${c.type} · ${c.correct?'matches a same-type Target':'not at a same-type Target'}`;}
scenarioSel.addEventListener('change',()=>{scenario=scenarioSel.value;highlightId=null;hoverIndex=-1;configureTypes();draw()});stageSel.addEventListener('change',()=>{hoverIndex=-1;draw()});[typeSel,targetsToggle,correctToggle,wrongToggle].forEach(x=>x.addEventListener('change',draw));
document.getElementById('resetView').onclick=()=>{cam={yaw:-0.72,pitch:0.53,zoom:1,panX:0,panY:0};draw()};
function findCube(){const id=Number(document.getElementById('cubeSearch').value);if(!Number.isInteger(id)||id<0||id>=DATA[scenario].cubeCount){document.getElementById('hover').textContent='Enter a valid cube ID for this scenario.';return}stageSel.value='final';typeSel.value='all';highlightId=id;draw();const match=projected.findIndex(x=>x.cube.id===id);if(match>=0){hoverIndex=match;updateHover()}}
document.getElementById('findCube').onclick=findCube;document.getElementById('cubeSearch').addEventListener('keydown',e=>{if(e.key==='Enter')findCube()});
let drag=null;canvas.addEventListener('pointerdown',e=>{canvas.setPointerCapture(e.pointerId);drag={x:e.clientX,y:e.clientY,pan:e.shiftKey||e.button===2,button:e.button}});canvas.addEventListener('pointermove',e=>{if(drag){const dx=e.clientX-drag.x,dy=e.clientY-drag.y;if(drag.pan||e.shiftKey||drag.button===2){cam.panX+=dx;cam.panY+=dy}else{cam.yaw+=dx*.009;cam.pitch=Math.max(-1.35,Math.min(1.35,cam.pitch+dy*.008))}drag.x=e.clientX;drag.y=e.clientY;draw();return}const r=canvas.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;let best=-1,bd=Infinity;for(let i=0;i<projected.length;i++){const p=projected[i],dist=(p.x-x)**2+(p.y-y)**2;if(dist<p.r*p.r&&dist<bd){best=i;bd=dist}}hoverIndex=best;updateHover()});canvas.addEventListener('pointerup',()=>drag=null);canvas.addEventListener('pointercancel',()=>drag=null);canvas.addEventListener('contextmenu',e=>e.preventDefault());canvas.addEventListener('wheel',e=>{e.preventDefault();cam.zoom=Math.max(.25,Math.min(4,cam.zoom*(e.deltaY<0?1.12:.89)));draw()},{passive:false});window.addEventListener('resize',resize);
scenario=Object.keys(DATA)[0];scenarioSel.value=scenario;configureTypes();resize();
</script></body></html>'''.replace("__DATA__", data_json)


def _cube_faces(point: np.ndarray) -> list[list[tuple[float, float, float]]]:
    x, y, z = map(float, point)
    v = [(x, y, z), (x + 1, y, z), (x + 1, y + 1, z), (x, y + 1, z),
         (x, y, z + 1), (x + 1, y, z + 1), (x + 1, y + 1, z + 1),
         (x, y + 1, z + 1)]
    return [[v[i] for i in face] for face in
            ((0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1),
             (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0))]


def _write_screenshot(name: str, payload: dict[str, Any], output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

    initial = np.asarray(payload["initial"], dtype=np.int64)
    target = np.asarray(payload["targets"], dtype=np.int64)
    final = np.asarray(payload["final"], dtype=np.int64)
    cube_types = np.asarray(payload["cubeTypes"], dtype=np.int64)
    target_types = np.asarray(payload["targetTypes"], dtype=np.int64)
    colors = payload["colors"]
    targets_by_type = [
        {tuple(map(int, p)) for p in target[target_types == t]}
        for t in range(len(colors))
    ]
    matches = np.asarray([
        tuple(map(int, p)) in targets_by_type[int(t)]
        for p, t in zip(final, cube_types)
    ], dtype=bool)
    points = np.concatenate((initial, target, final), axis=0)
    lo, hi = points.min(axis=0) - 1, points.max(axis=0) + 2
    fig = plt.figure(figsize=(17, 7), facecolor="white")
    arrays = (initial, target, final)
    types = (cube_types, target_types, cube_types)
    titles = (f"{name} · Initial", f"{name} · Official Target",
              f"{name} · Verified Final · {int(matches.sum())}/{len(final)}")
    for panel, (coords, kinds, title) in enumerate(zip(arrays, types, titles)):
        ax = fig.add_subplot(1, 3, panel + 1, projection="3d")
        faces, face_colors, edges = [], [], []
        for index, (point, cube_type) in enumerate(zip(coords, kinds)):
            color = colors[int(cube_type)]
            edge = "#182536" if panel < 2 else ("#15a36a" if matches[index] else "#d63b3b")
            for face in _cube_faces(point):
                faces.append(face)
                face_colors.append(to_rgba(color, 0.96))
                edges.append(edge)
        collection = Poly3DCollection(faces, facecolors=face_colors,
                                      edgecolors=edges, linewidths=0.12)
        ax.add_collection3d(collection)
        if panel == 2:
            # Light target wireframes make the final panel comparable to the
            # separate Target panel without visually moving any current cube.
            segments = []
            for p in target:
                x, y, z = map(float, p)
                v = [(x,y,z),(x+1,y,z),(x+1,y+1,z),(x,y+1,z),
                     (x,y,z+1),(x+1,y,z+1),(x+1,y+1,z+1),(x,y+1,z+1)]
                for a, b in ((0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),
                             (0,4),(1,5),(2,6),(3,7)):
                    segments.append((v[a],v[b]))
            ax.add_collection3d(Line3DCollection(segments, colors="#3a91ca",
                                                  linewidths=0.17, alpha=0.13))
        ax.set_xlim(float(lo[0]), float(hi[0]))
        ax.set_ylim(float(lo[1]), float(hi[1]))
        ax.set_zlim(float(lo[2]), float(hi[2]))
        ax.set_box_aspect((hi - lo).astype(float))
        ax.set_xlabel("X (ESA)")
        ax.set_ylabel("Y (ESA)")
        ax.set_zlabel("Z (ESA)")
        ax.set_title(title, fontsize=11, pad=8)
        ax.view_init(elev=22, azim=-58)
        ax.grid(False)
    handles = [Patch(facecolor=colors[t], edgecolor="#182536", label=f"Type {t}")
               for t in range(len(colors))]
    handles += [Line2D([0],[0],marker="s",color="white",markeredgecolor="#15a36a",
                       label="Correct typed Target",markersize=8),
                Line2D([0],[0],marker="s",color="white",markeredgecolor="#d63b3b",
                       label="Misplaced",markersize=8),
                Line2D([0],[0],color="#3a91ca",alpha=.5,label="Target outline in final")]
    fig.legend(handles=handles, loc="lower center", ncol=min(8, len(handles)),
               fontsize=8, frameon=False)
    pct = 100 * payload["correct"] / payload["cubeCount"]
    fig.suptitle(f"ESA SpOC-3 {name} · {payload['correct']}/{payload['cubeCount']} correct "
                 f"({pct:.1f}%) · {payload['commands']:,} commands · UDP fitness {payload['fitness']:.9f}",
                 fontsize=13, y=.98)
    fig.tight_layout(rect=(0, .10, 1, .94))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=140, bbox_inches="tight")
    plt.close(fig)


def build(args: argparse.Namespace) -> tuple[Path, list[Path]]:
    old_cwd = Path.cwd()
    output = args.output.expanduser().resolve()
    screenshot_dir = args.screenshot_dir.expanduser().resolve()
    payloads: dict[str, dict[str, Any]] = {}
    audits = []
    try:
        for name in SCENARIOS:
            result_path = getattr(args, f"{name.lower()}_result")
            payload, audit = _load_scenario(name, result_path)
            payloads[name] = payload
            audits.append(audit)
    finally:
        os.chdir(old_cwd)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_html_document(payloads), encoding="utf-8")
    screenshots: list[Path] = []
    if not args.no_screenshots:
        for name in SCENARIOS:
            image = screenshot_dir / f"{name.lower()}_initial_target_verified_final.png"
            _write_screenshot(name, payloads[name], image)
            screenshots.append(image)
    print(json.dumps({
        "interactive_html": str(output),
        "standalone_offline": True,
        "scenario_results": {name: {
            "correct": payloads[name]["correct"],
            "total": payloads[name]["cubeCount"],
            "commands": payloads[name]["commands"],
            "fitness": payloads[name]["fitness"],
            "replay": payloads[name]["replay"],
            "complete": payloads[name]["complete"],
            "result": payloads[name]["resultPath"],
        } for name in SCENARIOS},
        "screenshots": [str(path) for path in screenshots],
    }, indent=2, ensure_ascii=False))
    return output, screenshots


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    build(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
