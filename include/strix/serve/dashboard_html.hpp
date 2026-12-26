#pragma once

#include <string>
#include <string_view>

namespace strix::serve {

// Self-contained single-page dashboard served at GET / and GET /dashboard by both ApiService
// (model servers) and ReplicaProxy (strix-router). Vanilla HTML5 + CSS + JS with zero external
// dependencies or CDN fetches. Split into two literals so each literal stays well under MSVC's
// 16380-byte C2026 limit while the combined SPA stays well under the 30 KiB budget.
inline constexpr std::string_view kDashboardHtmlMarkup = R"STRIX_DASH(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Strix Dashboard</title>
<style>
:root{--bg:#0b0f17;--cd:#131a26;--bd:#232f45;--tx:#e6edf7;--mt:#8b9bb4;--ac:#4f8cff;--ok:#22c55e;--wn:#f59e0b;--er:#ef4444;--c1:#4f8cff;--c2:#22c55e;--c3:#a855f7;--c4:#334155;--in:#0e141f}
[data-theme="light"]{--bg:#f4f7fb;--cd:#fff;--bd:#d8e1ee;--tx:#0f172a;--mt:#52627a;--ac:#2563eb;--ok:#16a34a;--wn:#d97706;--er:#dc2626;--c1:#2563eb;--c2:#16a34a;--c3:#9333ea;--c4:#cbd5e1;--in:#f8fafc}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:14px/1.4 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
.w{max-width:1280px;margin:0 auto;padding:12px}
header,.id,.ct,.cr,.lg{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
header{justify-content:space-between;background:var(--cd);border:1px solid var(--bd);border-radius:10px;padding:10px 14px;margin-bottom:12px}
.ti{font:700 16px/1.2 inherit}
.bg{font:600 11px/1 ui-monospace,Consolas,monospace;padding:3px 8px;border-radius:999px;border:1px solid var(--bd);background:var(--in);text-transform:uppercase}
.ok{color:var(--ok);border-color:var(--ok)}.wn{color:var(--wn);border-color:var(--wn)}.er{color:var(--er);border-color:var(--er)}.ac{color:var(--ac);border-color:var(--ac)}
button,input,textarea{font:inherit;color:var(--tx);background:var(--in);border:1px solid var(--bd);border-radius:8px;padding:5px 9px}
button{cursor:pointer;font-weight:600}.bp{background:var(--ac);color:#fff;border-color:var(--ac)}
.g{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:10px;margin-bottom:10px}
.g2{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:10px;margin-bottom:10px}
.c{background:var(--cd);border:1px solid var(--bd);border-radius:10px;padding:12px}
.c h3{margin:0 0 6px;font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:var(--mt)}
.k{font-size:23px;font-weight:700;font-variant-numeric:tabular-nums}.s{font-size:12px;color:var(--mt);margin-top:2px;font-variant-numeric:tabular-nums}
.bar{height:10px;border-radius:999px;background:var(--in);border:1px solid var(--bd);overflow:hidden;display:flex;margin:6px 0}
.sg{height:100%}.s1{background:var(--c1)}.s2{background:var(--c2)}.s3{background:var(--c3)}.s4{background:var(--c4)}
.lg{font-size:12px;color:var(--mt)}.dt{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:4px}
.kv{display:grid;grid-template-columns:repeat(auto-fit,minmax(115px,1fr));gap:6px;margin-top:6px}.kv div{background:var(--in);border:1px solid var(--bd);border-radius:7px;padding:6px}
.kv .l{font-size:10px;color:var(--mt);text-transform:uppercase}.kv .v{font-size:14px;font-weight:600;font-variant-numeric:tabular-nums}
table{width:100%;border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:6px;border-bottom:1px solid var(--bd);white-space:nowrap}th{color:var(--mt);font-size:11px;text-transform:uppercase}
.tb{overflow-x:auto}.m{font-family:ui-monospace,Consolas,monospace}.ch{display:flex;flex-direction:column;gap:8px}
.co{min-height:56px;max-height:200px;overflow:auto;background:var(--in);border:1px solid var(--bd);border-radius:8px;padding:8px;white-space:pre-wrap;font-size:13px}
.cr textarea{flex:1;min-height:38px;resize:vertical}.rs{font-size:12px;color:var(--mt);margin-bottom:6px;white-space:pre-wrap}.h{display:none!important}.e{color:var(--er);font-size:12px;margin-bottom:8px}
</style>
</head>
<body>
<div class="w">
<header>
<div class="id"><span class="ti" id="ht">Strix</span><span class="bg ac" id="hm">CONNECTING</span><span class="bg" id="hp">-</span><span class="bg" id="hs">-</span><span class="s m" id="hx"></span><button id="bc" class="h">Copy ID</button></div>
<div class="ct"><button id="tm-mon" class="bp">Monitor</button><button id="tm-ben">Benchmark</button><input id="ak" type="password" placeholder="API key" size="13" autocomplete="off"><button id="bp">Pause</button><button id="bt">Light</button></div>
</header>
<div id="err" class="e h"></div>
<div id="vm">
<section id="vw">
<div class="g">
<div class="c"><h3>Decode</h3><div class="k" id="kd">-</div><div class="s" id="kds">waiting</div></div>
<div class="c"><h3>Prefill</h3><div class="k" id="kp">-</div><div class="s" id="kps">-</div></div>
<div class="c"><h3>TTFT</h3><div class="k" id="kt">-</div><div class="s" id="kts">-</div></div>
<div class="c"><h3>Slots &amp; Queue</h3><div class="k" id="ks">-</div><div class="s" id="kss">-</div></div>
<div class="c"><h3>Power / Totals</h3><div class="k" id="ko">-</div><div class="s" id="kos">-</div></div>
</div>
<div class="g2">
<div class="c"><h3>Memory (UMA / VRAM / KV)</h3><div class="bar" id="mb"><div class="sg s1"></div><div class="sg s2"></div><div class="sg s3"></div><div class="sg s4"></div></div><div class="lg" id="ml">No device memory telemetry</div><div class="kv" id="mk"></div></div>
<div class="c"><h3>Speculation &amp; Transport</h3><div class="kv" id="sk"></div><div class="kv" id="xk"></div></div>
</div>
<div class="c" style="margin-bottom:10px"><h3>Recent Requests</h3><div class="tb"><table><thead><tr><th>ID</th><th>Route</th><th>Status</th><th>Prompt (Cache)</th><th>Out</th><th>TTFT</th><th>Prefill</th><th>Decode</th><th>Draft</th></tr></thead><tbody id="rt"><tr><td colspan="9" class="s">No requests</td></tr></tbody></table></div></div>
</section>
<section id="vr" class="h">
<div class="g">
<div class="c"><h3>Healthy Replicas</h3><div class="k" id="rh">-</div><div class="s" id="rhs">-</div></div>
<div class="c"><h3>Router Queue</h3><div class="k" id="rq">-</div><div class="s" id="rqs">-</div></div>
<div class="c"><h3>Policy</h3><div class="k" id="rp">-</div><div class="s" id="rps">-</div></div>
<div class="c"><h3>In-Flight</h3><div class="k" id="ri">-</div><div class="s" id="ris">-</div></div>
</div>
<div class="c" style="margin-bottom:10px"><h3>Replicas</h3><div class="tb"><table><thead><tr><th>#</th><th>Endpoint</th><th>Health</th><th>Slots</th><th>Queue</th><th>In-Flight</th><th>EWMA Dec</th><th>EWMA Pf</th><th>Fwd/Err</th><th>S/P/L/F</th></tr></thead><tbody id="rpt"></tbody></table></div></div>
</section>
<section class="c"><h3>Chat Playground (/v1/chat/completions)</h3><div class="ch"><div class="cr"><textarea id="ci" placeholder="Prompt..."></textarea><button id="cs" class="bp">Send</button><button id="cx" disabled>Stop</button></div><div class="co"><details id="cd" class="rs h"><summary>Thinking</summary><div id="ct"></div></details><div id="co">Ready.</div></div><div id="cr" class="s m"></div></div></section>
</div>
<section id="vb" class="h"><div class="c"><h3>Benchmark</h3><div class="s">Loading benchmark UI...</div></div></section>
</div>
)STRIX_DASH";

inline constexpr std::string_view kDashboardHtmlScript = R"STRIX_DASH(<script>
(()=>{
const $=i=>document.getElementById(i),E=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const F=(n,d=1)=>Number.isFinite(n)?n.toFixed(d):'-',G=b=>Number.isFinite(b)&&b>=0?(b/1073741824).toFixed(2)+' GiB':'-';
const D=s=>{if(!Number.isFinite(s))return'-';s=Math.floor(s);const h=s/3600|0,m=s%3600/60|0;return h?h+'h '+m+'m':m?m+'m '+s%60+'s':s+'s';};
const KV=(e,rs)=>{e.innerHTML=rs.map(([l,v])=>`<div><div class="l">${E(l)}</div><div class="v">${E(v)}</div></div>`).join('');};
const B=(e,t,c)=>{e.textContent=t;e.className='bg '+(c||'');};
let mode=null,paused=false,benchBusy=false,benchLd=false,tm=null,eid='',mid='',ac=null;
const ak=$('ak');ak.value=sessionStorage.getItem('strix_key')||'';ak.onchange=()=>sessionStorage.setItem('strix_key',ak.value);
const H=()=>ak.value.trim()?{Authorization:'Bearer '+ak.value.trim()}:{};
const T=t=>{document.documentElement.dataset.theme=t;$('bt').textContent=t==='light'?'Dark':'Light';localStorage.setItem('strix_theme',t);};
T(localStorage.getItem('strix_theme')||'dark');
$('bt').onclick=()=>T(document.documentElement.dataset.theme==='light'?'dark':'light');
$('bp').onclick=()=>{paused=!paused;$('bp').textContent=paused?'Resume':'Pause';if(!paused&&!benchBusy)tick();};
$('bc').onclick=()=>{if(eid&&navigator.clipboard)navigator.clipboard.writeText(eid);};
window.__strixDash={setBenchBusy(b){benchBusy=!!b;if(benchBusy)clearTimeout(tm);else if(!paused&&!document.hidden){clearTimeout(tm);tick();}},getModel:()=>mid,getMode:()=>mode,escape:E};
function setTab(t){
 const b=t==='bench';
 $('vm').classList.toggle('h',b);$('vb').classList.toggle('h',!b);
 $('tm-mon').classList.toggle('bp',!b);$('tm-ben').classList.toggle('bp',b);
 if(b){
  if(window.__strixBench){window.__strixBench.onShow();return;}
  if(!benchLd){benchLd=true;const s=document.createElement('script');s.src='/dashboard/bench.js';s.onerror=()=>{benchLd=false;$('vb').innerHTML='<div class="c"><h3>Benchmark</h3><div class="e">Failed to load /dashboard/bench.js</div></div>';};document.head.appendChild(s);}
 }
}
$('tm-mon').onclick=()=>setTab('mon');
$('tm-ben').onclick=()=>setTab('bench');
function hq(h,p){
 if(!h||!h.count)return null;const t=h.count*p;let pv=0,pb=0;
 const bs=Array.isArray(h.buckets)?h.buckets:(Array.isArray(h.counts)?h.counts.map((c,i)=>({count:c,le:i<(h.le||[]).length?h.le[i]:'+Inf'})):[]);
 for(const b of bs){const c=+b.count,le=b.le==='+Inf'?Infinity:+b.le;if(c>=t)return Number.isFinite(le)?pb+(c>pv?(le-pb)*(t-pv)/(c-pv):0):pb;pv=c;pb=le;}
 return h.sum/h.count;
}
function prof(s,hl){
 if(s.profile)return typeof s.profile==='string'?s.profile:(s.profile.tier||s.profile.name||'-');
 const id=s.execution_identity||'';if(id.startsWith('strix-worker-v1|')){const p=id.split('|');if(p[3])return p[3];}
 const ex=hl&&hl.execution;return(ex&&(ex.decode_profile||ex.profile))||'-';
}
function rW(s,hl){
 $('vw').classList.remove('h');$('vr').classList.add('h');
 mid=s.model||'strix';$('ht').textContent=mid;B($('hm'),'WORKER','ac');
 const pf=prof(s,hl);B($('hp'),pf,pf==='exact'?'ok':pf==='turbo'?'wn':'ac');
 const st=s.state||(hl&&hl.status)||'unknown';B($('hs'),st,/^(ready|idle|ok|generating)$/.test(st)?'ok':/^(queued|draining)$/.test(st)?'wn':'er');
 eid=s.execution_identity||'';$('bc').classList.toggle('h',!eid);
 $('hx').textContent=[s.engine,s.context_tokens?'ctx '+s.context_tokens:'','up '+D(s.uptime_seconds)].filter(Boolean).join(' · ');
 const rs=Array.isArray(s.requests)?s.requests:[],la=rs.find(r=>r.status==='done')||rs[0];
 const ob=s.observed||s.latency||{},ht=ob.ttft_seconds,hd=ob.decode_tokens_per_second||ob.decode_tok_s;
 const cp=s.capacity||{},sl=s.slots||{},q=s.queue||{},to=s.totals||{};
 const dtps=la&&la.decode_tok_s>0?la.decode_tok_s:null;
 $('kd').textContent=la?F(la.decode_tok_s)+' tok/s':'-';
 const ds=[dtps?'last · TPOT '+F(1e3/dtps,1)+' ms':'',hd&&hd.count?`n=${hd.count} · p50 ${F(hq(hd,.5))} · p95 ${F(hq(hd,.95))}`:(la?`${la.output_tokens||0} tok/${F(la.decode_ms,0)}ms`:'no samples')].filter(Boolean);
 $('kds').textContent=ds.join(' · ');
 $('kp').textContent=la?F(la.prefill_tok_s,0)+' tok/s':'-';
 $('kps').textContent=la?`${la.prompt_tokens||0} (${la.reused_tokens||la.cached_tokens||0} cache)`:'-';
 const lt=la&&(la.first_token_ms??la.ttft_ms)!=null?(la.first_token_ms??la.ttft_ms):null;
 $('kt').textContent=lt!=null?F(lt,1)+' ms':(ht&&ht.count?F(1e3*ht.sum/ht.count,1)+' ms':'-');
 $('kts').textContent=ht&&ht.count?`n=${ht.count} · p50 ${F(hq(ht,.5)*1e3,0)} · p95 ${F(hq(ht,.95)*1e3,0)} ms`:'no TTFT';
 const bu=cp.slots_busy??sl.busy??q.running??0,ts=cp.slots_total??sl.total??0;
 $('ks').textContent=ts?`${bu}/${ts}`:`${q.running||0} run`;$('kss').textContent=`q ${cp.queue_depth??q.queued??0} · done ${q.completed||0} · err ${q.failed||0}`;
 const pw=s.power&&s.power.latest;
 if(pw&&Number.isFinite(pw.watts)){$('ko').textContent=F(pw.watts,1)+' W';$('kos').textContent=(pw.gpu_mhz?F(pw.gpu_mhz,0)+' MHz · ':'')+`${to.generated_tokens||0} tok`;}
 else{$('ko').textContent=(to.generated_tokens||0)+' tok';$('kos').textContent=`${to.requests||0} req · cache ${F(to.prompt_tokens?100*(to.cached_tokens||0)/to.prompt_tokens:0,0)}%`;}
 const mm=s.memory||{},ld=s.load||{},tb=mm.device_total_bytes||0,fb=mm.device_free_bytes;
 const ub=mm.device_used_bytes??ld.device_used_bytes??(tb&&fb!=null?Math.max(0,tb-fb):0);
 const wb=mm.weights_bytes||0,kb=mm.kv_state_bytes||mm.state_bytes||0,ws=mm.workspace_bytes||0,sg=$('mb').children;
 if(tb>0){
  const ot=Math.max(0,ub-wb-kb-ws),pc=v=>Math.min(100,Math.max(0,100*v/tb)).toFixed(1)+'%';
  sg[0].style.width=pc(wb);sg[1].style.width=pc(kb);sg[2].style.width=pc(ws);sg[3].style.width=pc(ot);
  $('ml').innerHTML=`<span><i class="dt s1"></i>W ${G(wb)}</span><span><i class="dt s2"></i>KV ${G(kb)}</span><span><i class="dt s3"></i>WS ${G(ws)}</span><span><i class="dt s4"></i>Oth ${G(ot)}</span><span>Free ${G(fb??Math.max(0,tb-ub))}/${G(tb)}</span>`;
 }else if(ub>0){sg[0].style.width='100%';sg[1].style.width=sg[2].style.width=sg[3].style.width='0%';$('ml').textContent='Used '+G(ub);}
 else{for(const x of sg)x.style.width='0%';$('ml').textContent='Device memory not reported';}
 const mr=[['KV Free',cp.kv_bytes_free!=null?G(cp.kv_bytes_free):'n/a'],['Ctx',String(s.context_tokens||'-')],['Cached',String(to.cached_tokens||0)]];
 if(mm.unified_memory!=null)mr.push(['Mem',mm.unified_memory?'UMA':'VRAM']);KV($('mk'),mr);
 const sp=s.speculation||s.dspark||{};let cy=sp.cycles??0,pr=sp.proposed??0,ac=sp.accepted??0;
 if(!pr&&rs.length)for(const r of rs){cy+=r.mtp_cycles||0;pr+=r.mtp_proposed||0;ac+=r.mtp_accepted||0;}
 const rt=sp.acceptance_rate!=null?100*sp.acceptance_rate:(pr?100*ac/pr:null);
 KV($('sk'),[['Spec',sp.kind||(sp.enabled===false?'off':(pr?'active':'idle'))],['Accept',rt!=null?F(rt,1)+'%':'-'],['Tok/Cyc',cy?F(1+ac/cy,2):'-'],['Acc/Prop',`${ac}/${pr}`]]);
 const tr=s.group||s.transport||s.cluster;
 if(tr){
  const xr=[['Topo',`r${tr.rank??0}/${tr.world??1}`],['Link',tr.link||tr.transport||tr.mode||'-']];
  if(tr.exchanges!=null)xr.push(['Xchg',String(tr.exchanges)]);
  if(tr.mean_exchange_us!=null)xr.push(['Mean',F(tr.mean_exchange_us,0)+' us']);else if(tr.bytes_sent!=null)xr.push(['Sent',G(tr.bytes_sent)]);
  KV($('xk'),xr);
 }else $('xk').innerHTML='';
 $('rt').innerHTML=rs.length?rs.slice(0,20).map(r=>{const tt=r.first_token_ms??r.ttft_ms;return`<tr><td class="m">${E((r.id||'').slice(0,16))}</td><td>${E(r.route||'')}</td><td>${E(r.status||'')}</td><td>${r.prompt_tokens||0} (${r.reused_tokens||r.cached_tokens||0})</td><td>${r.output_tokens||0}</td><td>${tt!=null?F(tt,1)+' ms':'-'}</td><td>${F(r.prefill_tok_s,0)}</td><td>${F(r.decode_tok_s,1)}</td><td>${r.mtp_proposed?F(100*(r.mtp_accepted||0)/r.mtp_proposed,0)+'%':'-'}</td></tr>`;}).join(''):'<tr><td colspan="9" class="s">No requests</td></tr>';
}
function rR(s){
 $('vw').classList.add('h');$('vr').classList.remove('h');
 const rp=Array.isArray(s.replicas)?s.replicas:[],ok=rp.filter(r=>r.healthy).length;
 $('ht').textContent='Strix Router';B($('hm'),'ROUTER','ac');B($('hp'),s.policy_preset||'router','ac');
 B($('hs'),ok?'ok':'down',ok===rp.length&&ok?'ok':ok?'wn':'er');
 eid=s.execution_identity||'';$('bc').classList.toggle('h',!eid);
 $('hx').textContent=`sweep #${s.status_sweep||0} · ${s.work_policy||'count'}`;
 $('rh').textContent=`${ok}/${rp.length}`;$('rhs').textContent=s.pair_decode?'pair: '+s.pair_decode:'kv: '+(s.kv_reservation||'off');
 $('rq').textContent=String(s.queued||0);$('rqs').textContent=`tot ${s.queued_total||0} · retry ${s.retried_before_send||0} · unpl ${s.unplaced||0}`;
 $('rp').textContent=s.policy_preset||'-';$('rps').textContent=`work=${s.work_policy||'-'} · cap=${s.slot_cap||0}`;
 $('ri').textContent=String(rp.reduce((a,r)=>a+(r.inflight||0),0));$('ris').textContent='dec '+rp.reduce((a,r)=>a+(r.decode_slots_inflight||0),0);
 $('rpt').innerHTML=rp.map(r=>{const c=r.capacity||{},ms=r.ewma_ms_per_token;return`<tr><td>${r.index}</td><td class="m">${E(r.endpoint)}</td><td><span class="bg ${r.healthy?'ok':'er'}">${r.healthy?'up':'down'}</span></td><td>${c.slots_busy||0}/${c.slots_total||0}</td><td>${c.queue_depth||0}</td><td>${r.inflight||0} (${r.decode_slots_inflight||0}d)</td><td>${ms>0?F(1e3/ms,1)+' tok/s':'-'}</td><td>${r.ewma_prefill_ms_per_ktok>0?F(r.ewma_prefill_ms_per_ktok,0)+' ms/k':'-'}</td><td>${r.forwarded||0}/${r.failed||0}</td><td>${r.by_session||0}/${r.by_prefix||0}/${r.by_load||0}/${r.by_fanout||0}</td></tr>`;}).join('');
}
async function tick(){
 if(paused||benchBusy||document.hidden)return;
 try{
  if(mode===null){
   const pr=await fetch('/router/status',{headers:H()});
   if(pr.ok){const j=await pr.json();if(Array.isArray(j.replicas)){mode='router';rR(j);$('err').classList.add('h');return;}}
   mode='worker';
  }
  if(mode==='router'){const r=await fetch('/router/status',{headers:H()});if(!r.ok)throw new Error('HTTP '+r.status);rR(await r.json());}
  else{
   const [sr,hr]=await Promise.all([fetch('/api/status?detail=1',{headers:H()}),fetch('/health',{headers:H()}).catch(()=>null)]);
   if(!sr.ok)throw new Error('HTTP '+sr.status);rW(await sr.json(),hr&&hr.ok?await hr.json().catch(()=>null):null);
  }
  $('err').classList.add('h');
 }catch(e){$('err').textContent='Poll: '+e.message;$('err').classList.remove('h');}
 finally{clearTimeout(tm);if(!paused&&!benchBusy&&!document.hidden)tm=setTimeout(tick,1500);}
}
document.addEventListener('visibilitychange',()=>{if(!document.hidden&&!paused&&!benchBusy){clearTimeout(tm);tick();}});
$('cx').onclick=()=>{if(ac)ac.abort();};
$('cs').onclick=async()=>{
 const p=$('ci').value.trim();if(!p)return;
 const o=$('co'),rc=$('cr'),th=$('ct'),cd=$('cd');
 o.textContent='';th.textContent='';cd.classList.add('h');cd.open=true;
 rc.textContent='Streaming...';$('cs').disabled=true;$('cx').disabled=false;
 ac=new AbortController();
 try{
  const res=await fetch('/v1/chat/completions',{method:'POST',signal:ac.signal,headers:{'Content-Type':'application/json',...H()},body:JSON.stringify({model:mid||'strix',messages:[{role:'user',content:p}],stream:true,max_tokens:1024})});
  if(!res.ok){o.textContent=await res.text();rc.textContent='HTTP '+res.status;return;}
  const rd=res.body.getReader(),dc=new TextDecoder();let bf='',ls=null,se=null,got=false;
  for(;;){
   const {done,value}=await rd.read();if(done)break;bf+=dc.decode(value,{stream:true});
   let i;while((i=bf.indexOf('\n'))>=0){
    const ln=bf.slice(0,i).trim();bf=bf.slice(i+1);if(!ln.startsWith('data:'))continue;
    const d=ln.slice(5).trim();if(!d||d==='[DONE]')continue;
    try{
     const j=JSON.parse(d);
     if(j.error){se=typeof j.error==='string'?j.error:(j.error.message||JSON.stringify(j.error));continue;}
     const dl=j.choices&&j.choices[0]&&j.choices[0].delta;
     if(dl){const r=dl.reasoning_content||dl.reasoning;if(r){cd.classList.remove('h');th.textContent+=r;got=true;}if(dl.content){o.textContent+=dl.content;got=true;}}
     if(j.strix)ls=j.strix;
    }catch(_){}
   }
  }
  if(se){rc.textContent='Err: '+se;if(!o.textContent)o.textContent=se;}
  else rc.textContent=ls?`pf ${F(ls.prefill_ms,0)}ms · dec ${F(ls.decode_tokens_per_second??ls.decode_tok_s,1)} tok/s · cache ${ls.cached_tokens??0} · draft ${ls.mtp_accepted??0}/${ls.mtp_proposed??0}`:(got?'Done.':'Empty reply.');
 }catch(e){rc.textContent=e.name==='AbortError'?'Stopped.':'Err: '+e.message;}
 finally{ac=null;$('cs').disabled=false;$('cx').disabled=true;}
};
if(location.hash.includes('bench'))setTab('bench');
tick();
})();
</script>
</body>
</html>
)STRIX_DASH";

static_assert(kDashboardHtmlMarkup.size() < 16000U, "markup literal must stay under MSVC C2026 limit");
static_assert(kDashboardHtmlScript.size() < 16000U, "script literal must stay under MSVC C2026 limit");
static_assert(kDashboardHtmlMarkup.size() + kDashboardHtmlScript.size() < 30U * 1024U,
              "combined dashboard SPA must stay under 30 KiB");

[[nodiscard]] inline std::string_view dashboard_html() {
    static const std::string html = [] {
        std::string out;
        out.reserve(kDashboardHtmlMarkup.size() + kDashboardHtmlScript.size());
        out.append(kDashboardHtmlMarkup);
        out.append(kDashboardHtmlScript);
        return out;
    }();
    return html;
}

}  // namespace strix::serve
