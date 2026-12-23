import json
L = json.load(open('audit_blind/letters.json'))
html = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Blind lead audit</title>
<style>
:root{--bg:#fff;--fg:#1a1a1a;--mut:#666;--line:#ddd;--acc:#1f6feb}
@media (prefers-color-scheme:dark){:root{--bg:#161616;--fg:#eee;--mut:#aaa;--line:#333;--acc:#58a6ff}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.4 system-ui,sans-serif;padding:12px 16px}
img{max-width:100%;height:auto;border:1px solid var(--line);display:block}
.row{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0}
button{background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:8px 14px;font:inherit;cursor:pointer}
button.on{border-color:var(--acc);outline:2px solid var(--acc)}
.mut{color:var(--mut)} h1{font-size:18px;margin:0 0 6px}
</style></head><body>
<h1>Blind lead audit <span id="pos" class="mut"></span></h1>
<p class="mut">Orange boxes are all detected vehicles, lettered left to right. Pick the vehicle that is directly ahead of the ego vehicle in its own lane and nearest to it (the one a driver would be following). Choose <b>X</b> if that vehicle has no box, <b>N</b> if there is no vehicle ahead in the lane, <b>?</b> if you cannot tell.</p>
<img id="im" alt="frame"><div class="row" id="btns"></div>
<div class="row"><button id="prev">&larr; Prev</button><button id="next">Next &rarr;</button><button id="exp">Export CSV</button><span id="done" class="mut"></span></div>
<p class="mut">Keys: the letter shown on a box, X, N, ? and the arrow keys. Labels autosave in this browser. If a second person labels, use a different browser profile and export separately.</p>
<script>
const L=__LETTERS__, N=80; let i=1, lab={}; const KEY='blindaudit';
try{lab=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){}
const $=id=>document.getElementById(id); function save(){try{localStorage.setItem(KEY,JSON.stringify(lab))}catch(e){}}
function set(v){lab[i]=v;save();if(i<N)i++;show()}
function show(){ $('im').src='img/'+String(i).padStart(2,'0')+'.jpg'; $('pos').textContent=i+' / '+N; const b=$('btns'); b.innerHTML='';
 [...(L[i]||[]),'X','N','?'].forEach(k=>{const e=document.createElement('button');e.textContent=k;e.className=lab[i]===k?'on':'';e.onclick=()=>set(k);b.appendChild(e)}); $('done').textContent=Object.keys(lab).length+' labelled'}
$('prev').onclick=()=>{if(i>1){i--;show()}}; $('next').onclick=()=>{if(i<N){i++;show()}};
document.addEventListener('keydown',e=>{const k=e.key.toUpperCase(); if(e.key==='ArrowLeft')$('prev').click(); else if(e.key==='ArrowRight')$('next').click(); else if((L[i]||[]).includes(k)||['X','N','?'].includes(k))set(k)});
$('exp').onclick=()=>{let s='id,label\\n';for(let k=1;k<=N;k++)s+=k+','+(lab[k]||'')+'\\n';const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([s],{type:'text/csv'}));a.download='blind_labels.csv';a.click()};
show();
</script></body></html>"""
open('audit_blind/audit_blind.html', 'w').write(html.replace('__LETTERS__', json.dumps(L)))
print('html written')
