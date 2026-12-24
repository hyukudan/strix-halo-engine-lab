#pragma once

#include <string>
#include <string_view>

namespace strix::serve {

// Lazy-loaded Benchmark tab script served at GET /dashboard/bench.js by ApiService and ReplicaProxy.
// Zero-dependency vanilla JS with inline SVG charts, split across raw string literals so every
// literal stays well under MSVC's 16380-byte C2026 limit.
inline constexpr std::string_view kDashboardBenchJsPart1 = R"STRIX_BENCH((()=>{
if(window.__strixBench)return;
const D=window.__strixDash||{};
const E=D.escape||(s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])));
const F=(n,d=1)=>Number.isFinite(+n)?(+n).toFixed(d):'-';
const FMT_P95=v=>(v===null||v===undefined||!Number.isFinite(+v))?'n < 100':F(v,1);
const PROTO='http'+':'+'//';
const DEF_HOST='127.0.0.1:8099';
const METRICS=[
 ['decode_tok_s','Decode tok/s',true],
 ['prefill_tok_s','Prefill tok/s',true],
 ['effective_tok_s','Effective tok/s',true],
 ['tpot_ms','TPOT ms',false],
 ['ttft_ms','TTFT ms',false]
];
const DEF_WL=['code','prose','summary','translation','reasoning','json','multi_turn','long_context','edit'];
const CSS=`
.bn-bar,.bn-nav,.bn-row,.bn-acts{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.bn-bar{justify-content:space-between;margin-bottom:10px}
.bn-nav{margin-bottom:10px}
.bn-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:10px;margin-bottom:10px}
.bn-charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:10px;margin-bottom:10px}
.bn-svg{width:100%;height:auto;display:block;overflow:visible}
.bn-chk{display:flex;flex-wrap:wrap;gap:6px}
.bn-chk label{display:inline-flex;align-items:center;gap:4px;padding:3px 8px;border:1px solid var(--bd);border-radius:7px;background:var(--in);font-size:12px;cursor:pointer}
.bn-f{display:flex;flex-direction:column;gap:4px;font-size:12px}
.bn-f span{color:var(--mt);font-size:11px;text-transform:uppercase}
.bn-prog{height:8px;border-radius:999px;background:var(--in);border:1px solid var(--bd);overflow:hidden;margin:6px 0}
.bn-prog>div{height:100%;background:var(--ac);transition:width .2s}
.bn-pre{background:var(--in);border:1px solid var(--bd);border-radius:8px;padding:10px;font:12px/1.5 ui-monospace,Consolas,monospace;overflow-x:auto;white-space:pre-wrap}
.bn-tag{display:inline-block;font-size:11px;padding:1px 6px;border-radius:999px;border:1px solid var(--bd);background:var(--in);margin-right:4px}
.bn-sel{font:inherit;color:var(--tx);background:var(--in);border:1px solid var(--bd);border-radius:8px;padding:5px 9px}
`;
if(!document.getElementById('strix-bench-css')){
 const st=document.createElement('style');st.id='strix-bench-css';st.textContent=CSS;document.head.appendChild(st);
}
function parseLoopbackHost(raw){
 const t=String(raw||'').trim();
 if(!t)return null;
 let c=t;
 if(!/^[a-z][a-z0-9+.-]*:\/\//i.test(c))c=PROTO+c.replace(/^\/+/,'');
 let u;
 try{u=new URL(c);}catch(_){return null;}
 if(u.protocol!=='http:'&&u.protocol!=='https:')return null;
 if(u.username||u.password||u.search||u.hash)return null;
 if(u.pathname&&u.pathname!=='/')return null;
 const hn=u.hostname.toLowerCase();
 if(hn!=='127.0.0.1'&&hn!=='localhost'&&hn!=='[::1]'&&hn!=='::1')return null;
 const host=hn==='::1'?'[::1]':hn;
 return u.port?(host+':'+u.port):host;
}
function cleanHost(raw){
 return parseLoopbackHost(raw)||DEF_HOST;
}
const S={
 view:'run',
 host:cleanHost(sessionStorage.getItem('strix_bench_host')),
 token:sessionStorage.getItem('strix_bench_token')||'',
 status:'idle',
 err:'',
 hashErr:'',
 suites:[],
 arms:[],
 runs:[],
 activeId:null,
 activeAc:null,
 live:{phase:'',done:0,total:0,arm:'',wl:'',c:1,pass:0,samples:[],summary:[],log:''},
 selRun:null,
 cmpA:'',
 cmpB:'',
 cmpDataA:null,
 cmpDataB:null,
 metric:'decode_tok_s',
 filter:'',
 form:{suite:'core',workloads:['code','prose','summary','json'],passes:10,warmup:2,concurrency:[1,4,8],arms:[],name:'',tags:''}
};
function readHash(){
 const h=location.hash.replace(/^#/,'');if(!h)return;
 const p=new URLSearchParams(h);
 let changed=false;
 const tokKey=p.has('bench_token')?'bench_token':(p.has('token')?'token':null);
 const prevHost=S.host;
 if(p.has('bench_host')||p.has('bench_url')){
  const parsedHost=parseLoopbackHost(p.get('bench_host')||p.get('bench_url'));
  if(parsedHost){
   S.host=parsedHost;
   sessionStorage.setItem('strix_bench_host',S.host);
   if(S.host!==prevHost&&!tokKey){
    S.token='';
    sessionStorage.removeItem('strix_bench_token');
   }
  }else{
   S.hashErr='Rejected non-loopback bench_host (only 127.0.0.1, localhost, [::1] allowed).';
   if(!tokKey){
    S.token='';
    sessionStorage.removeItem('strix_bench_token');
   }
  }
  p.delete('bench_host');p.delete('bench_url');changed=true;
 }
 if(tokKey){
  S.token=(p.get(tokKey)||'').trim();
  sessionStorage.setItem('strix_bench_token',S.token);
  p.delete('bench_token');p.delete('token');changed=true;
 }
 if(changed&&history.replaceState){
  const rest=p.toString();
  history.replaceState(null,'',location.pathname+location.search+(rest?'#'+rest:'#bench'));
 }
}
function baseUrl(){return PROTO+cleanHost(S.host);}
function authHeaders(extra){
 const h=Object.assign({},extra||{});
 if(S.token.trim()){
  h['Authorization']='Bearer '+S.token.trim();
 }
 return h;
}
async function api(path,opts){
 const o=Object.assign({method:'GET'},opts||{});
 o.headers=authHeaders(o.headers);
 const r=await fetch(baseUrl()+path,o);
 if(r.status===401||r.status===403){S.status='auth';throw new Error('Auth rejected (HTTP '+r.status+')');}
 if(!r.ok){
  let msg='HTTP '+r.status;
  try{const t=await r.text();if(t){const j=JSON.parse(t);msg=j.error?.message||j.error||j.detail||t;}}catch(_){}
  const e=new Error(msg);e.status=r.status;throw e;
 }
 const ct=r.headers.get('content-type')||'';
 return ct.includes('application/json')?r.json():r.text();
}
function setBusy(b){if(D.setBenchBusy)D.setBenchBusy(!!b);}
function rootEl(){return document.getElementById('vb');}
function renderOffline(){
 const cmd='python -m tools.bench.web.server --port 8099';
 return `<div class="c">
 <h3>Benchmark Sidecar Offline</h3>
 <p class="s">The local benchmark sidecar at <span class="m">${E(cleanHost(S.host))}</span> is unreachable${S.err?' ('+E(S.err)+')':''}.</p>
 <p class="s">Start the loopback sidecar in a terminal, then paste the printed session token above (or open the dashboard URL it prints):</p>
 <pre class="bn-pre">${E(cmd)}</pre>
 <p class="s">For remote servers, forward both the model port and sidecar port over SSH loopback tunnels. Session tokens are stored only in <span class="m">sessionStorage</span>.</p>
 </div>`;
}
async function connectAndLoad(){
 const notice=S.hashErr||'';S.hashErr='';S.err=notice;S.status='connecting';render();
 try{
  const [su,rl]=await Promise.all([api('/v1/bench/suites'),api('/v1/bench/runs').catch(()=>({runs:[]}))]);
  S.status='ok';
  S.suites=Array.isArray(su)?su:(su.suites||[]);
  S.arms=Array.isArray(su.arms)?su.arms:(S.suites[0]?.arms||[]);
  if(S.suites.length&&!S.suites.some(x=>(x.id||x.name)===S.form.suite))S.form.suite=S.suites[0].id||S.suites[0].name||'core';
  if(!S.form.arms.length&&S.arms.length)S.form.arms=[typeof S.arms[0]==='string'?S.arms[0]:(S.arms[0].name||S.arms[0].id)];
  S.runs=Array.isArray(rl)?rl:(rl.runs||[]);
  if(!S.cmpA&&S.runs[0])S.cmpA=S.runs[0].id;
  if(!S.cmpB&&S.runs[1])S.cmpB=S.runs[1].id;
 }catch(e){
  if(S.status!=='auth')S.status='offline';
  const msg=e.message||'unreachable';
  S.err=notice?(notice+' '+msg):msg;
 }
 render();
}
async function openRun(id,goResult){
 if(!id)return;
 try{
  const data=await api('/v1/bench/runs/'+encodeURIComponent(id));
  S.selRun=data;
  if(goResult)S.view='result';
  render();
 }catch(e){S.err=e.message;render();}
}
async function streamEvents(id){
 if(S.activeAc)S.activeAc.abort();
 S.activeAc=new AbortController();
 S.activeId=id;
 setBusy(true);
 S.live={phase:'starting',done:0,total:0,arm:'',wl:'',c:1,pass:0,samples:[],summary:[],log:'Connected to run '+id};
 render();
 try{
  const res=await fetch(baseUrl()+'/v1/bench/runs/'+encodeURIComponent(id)+'/events',{headers:authHeaders({Accept:'text/event-stream'}),signal:S.activeAc.signal});
  if(!res.ok)throw new Error('SSE HTTP '+res.status);
  const rd=res.body.getReader(),dc=new TextDecoder();
  let buf='',evName='message',evData='';
  const flush=()=>{
   if(!evData)return;
   let p=null;try{p=JSON.parse(evData);}catch(_){}
   if(p){
    if(evName==='pass_start'){
     S.live.phase='running';S.live.arm=p.arm||'';S.live.wl=p.workload||'';S.live.c=p.c||1;S.live.pass=p.pass||0;
     if(p.total)S.live.total=p.total;
     S.live.log=`Pass ${S.live.pass} · ${S.live.arm} · ${S.live.wl} · C=${S.live.c}`;
    }else if(evName==='sample'){
     S.live.samples.push(p);S.live.done=p.completed||S.live.samples.length;
     if(p.total)S.live.total=p.total;
     if(p.pass_done||S.live.samples.length%Math.max(1,S.live.c)===0)render();
    }else if(evName==='summary'){
     S.live.summary=Array.isArray(p)?p:(p.summary||[]);
     render();
    }else if(evName==='done'){
     S.live.phase=p.status||'done';S.live.log='Finished ('+S.live.phase+')';
    }else if(evName==='error'){
     S.live.phase='failed';S.err=p.message||p.error||'Run failed';S.live.log='Error: '+S.err;
    }
   }
   evName='message';evData='';
  };
  for(;;){
   const {done,value}=await rd.read();if(done)break;
   buf+=dc.decode(value,{stream:true});
   let idx;
   while((idx=buf.indexOf('\n'))>=0){
    const ln=buf.slice(0,idx).replace(/\r$/,'');buf=buf.slice(idx+1);
    if(!ln){flush();continue;}
    if(ln.startsWith('event:'))evName=ln.slice(6).trim();
    else if(ln.startsWith('data:'))evData+=(evData?'\n':'')+ln.slice(5).trim();
   }
  }
  flush();
 }catch(e){
  if(e.name!=='AbortError'){S.err='Stream: '+e.message;S.live.log=S.err;}
 }finally{
  S.activeAc=null;const finId=S.activeId;S.activeId=null;setBusy(false);
  try{const rl=await api('/v1/bench/runs');S.runs=Array.isArray(rl)?rl:(rl.runs||[]);}catch(_){}
  if(finId)await openRun(finId,true);else render();
 }
}
)STRIX_BENCH";

inline constexpr std::string_view kDashboardBenchJsPart2 = R"STRIX_BENCH(
const PAL=['var(--c1)','var(--c2)','var(--c3)','var(--wn)','var(--er)'];
function metricLabel(m){const x=METRICS.find(k=>k[0]===m);return x?x[1]:m;}
function svgEmpty(msg){
 return `<svg class="bn-svg" viewBox="0 0 520 120" role="img" aria-label="${E(msg)}"><rect x="1" y="1" width="518" height="118" rx="8" fill="var(--in)" stroke="var(--bd)"/><text x="260" y="64" text-anchor="middle" fill="var(--mt)" font-size="12">${E(msg)}</text></svg>`;
}
function svgBarIqr(summary,metric){
 const rows=(summary||[]).filter(r=>r.metric===metric&&Number.isFinite(+r.median));
 if(!rows.length)return svgEmpty('No summary data for '+metricLabel(metric));
 const arms=[...new Set(rows.map(r=>r.arm||'A'))];
 const keys=[...new Set(rows.map(r=>`${r.workload||'wl'} C${r.c||1}`))];
 const W=540,H=230,PL=52,PR=16,PT=22,PB=46,PW=W-PL-PR,PH=H-PT-PB;
 let maxV=0;
 for(const r of rows){
  const hi=Array.isArray(r.iqr)&&Number.isFinite(+r.iqr[1])?+r.iqr[1]:+r.median;
  if(hi>maxV)maxV=hi;
 }
 maxV=maxV>0?maxV*1.12:1;
 const yOf=v=>PT+PH-(v/maxV)*PH;
 let g='';
 for(let i=0;i<=4;i++){
  const v=maxV*i/4,y=yOf(v);
  g+=`<line x1="${PL}" y1="${y.toFixed(1)}" x2="${W-PR}" y2="${y.toFixed(1)}" stroke="var(--bd)" stroke-dasharray="2,3"/>`;
  g+=`<text x="${PL-6}" y="${(y+4).toFixed(1)}" text-anchor="end" fill="var(--mt)" font-size="10">${E(F(v,v>=100?0:1))}</text>`;
 }
 const gw=PW/Math.max(1,keys.length),bw=Math.min(28,(gw-10)/Math.max(1,arms.length));
 keys.forEach((k,ki)=>{
  const gx=PL+ki*gw+(gw-bw*arms.length)/2;
  arms.forEach((a,ai)=>{
   const r=rows.find(x=>(x.arm||'A')===a&&`${x.workload||'wl'} C${x.c||1}`===k);
   if(!r)return;
   const x=gx+ai*bw,y=yOf(+r.median),h=Math.max(1,PT+PH-y),col=PAL[ai%PAL.length];
   g+=`<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(4,bw-2).toFixed(1)}" height="${h.toFixed(1)}" rx="3" fill="${col}" opacity="0.85"><title>${E(a+' · '+k+': med '+F(r.median)+' (n='+(r.n||0)+', p95 '+FMT_P95(r.p95)+')')}</title></rect>`;
   if(Array.isArray(r.iqr)&&Number.isFinite(+r.iqr[0])&&Number.isFinite(+r.iqr[1])){
    const cx=x+Math.max(4,bw-2)/2,y0=yOf(+r.iqr[0]),y1=yOf(+r.iqr[1]);
    g+=`<line x1="${cx.toFixed(1)}" y1="${y0.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${y1.toFixed(1)}" stroke="var(--tx)" stroke-width="1.5"/>`;
    g+=`<line x1="${(cx-3).toFixed(1)}" y1="${y0.toFixed(1)}" x2="${(cx+3).toFixed(1)}" y2="${y0.toFixed(1)}" stroke="var(--tx)" stroke-width="1.5"/>`;
    g+=`<line x1="${(cx-3).toFixed(1)}" y1="${y1.toFixed(1)}" x2="${(cx+3).toFixed(1)}" y2="${y1.toFixed(1)}" stroke="var(--tx)" stroke-width="1.5"/>`;
   }
  });
  const lx=PL+ki*gw+gw/2;
  g+=`<text x="${lx.toFixed(1)}" y="${H-PB+14}" text-anchor="middle" fill="var(--mt)" font-size="10">${E(k.slice(0,12))}</text>`;
 });
 const leg=arms.map((a,i)=>`<rect x="${PL+i*76}" y="4" width="9" height="9" rx="2" fill="${PAL[i%PAL.length]}"/><text x="${PL+i*76+13}" y="12" fill="var(--mt)" font-size="10">${E(a)}</text>`).join('');
 return `<svg class="bn-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Median and IQR chart">${leg}${g}</svg>`;
}
function sampleMetricVal(s,m){
 if(!s)return null;
 if(Number.isFinite(+s[m]))return +s[m];
 if(m==='decode_tok_s'&&s.decode_ms>0&&s.completion_tokens>0)return (Math.max(0,s.completion_tokens-1)*1000)/s.decode_ms;
 if(m==='prefill_tok_s'&&s.prefill_ms>0&&s.prompt_tokens>0)return (Math.max(0,s.prompt_tokens-(s.cached_tokens||0))*1000)/s.prefill_ms;
 if(m==='effective_tok_s'&&s.total_ms>0&&s.completion_tokens>0)return (s.completion_tokens*1000)/s.total_ms;
 if(m==='tpot_ms'&&s.decode_ms>0&&s.completion_tokens>1)return s.decode_ms/(s.completion_tokens-1);
 if(m==='ttft_ms'&&Number.isFinite(+s.ttft_ms))return +s.ttft_ms;
 return null;
}
function svgScatter(samples,metric){
 const pts=[];
 (samples||[]).forEach((s,i)=>{
  if(s.warmup)return;
  const v=sampleMetricVal(s,metric);
  if(Number.isFinite(v))pts.push({i,p:s.pass??i,v,arm:s.arm||'A',wl:s.workload||'',ok:s.valid!==false,why:s.invalid_reason||''});
 });
 if(!pts.length)return svgEmpty('No per-pass samples for '+metricLabel(metric));
 const arms=[...new Set(pts.map(p=>p.arm))];
 const W=540,H=200,PL=52,PR=16,PT=18,PB=30,PW=W-PL-PR,PH=H-PT-PB;
 const minV=Math.min(...pts.map(p=>p.v))*0.92,maxV=Math.max(...pts.map(p=>p.v))*1.08||1;
 const span=Math.max(1e-6,maxV-minV);
 const yOf=v=>PT+PH-((v-minV)/span)*PH;
 const xOf=idx=>PL+(pts.length===1?PW/2:(idx/(pts.length-1))*PW);
 let g='';
 for(let i=0;i<=3;i++){
  const v=minV+span*i/3,y=yOf(v);
  g+=`<line x1="${PL}" y1="${y.toFixed(1)}" x2="${W-PR}" y2="${y.toFixed(1)}" stroke="var(--bd)" stroke-dasharray="2,3"/>`;
  g+=`<text x="${PL-6}" y="${(y+4).toFixed(1)}" text-anchor="end" fill="var(--mt)" font-size="10">${E(F(v,v>=100?0:1))}</text>`;
 }
 pts.forEach((p,idx)=>{
  const cx=xOf(idx),cy=yOf(p.v),col=PAL[arms.indexOf(p.arm)%PAL.length];
  const fill=p.ok?col:'none',stroke=p.ok?col:'var(--er)';
  g+=`<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="3.6" fill="${fill}" stroke="${stroke}" stroke-width="1.5"><title>${E(`${p.arm} ${p.wl} pass ${p.p}: ${F(p.v)}${p.ok?'':' [invalid: '+p.why+']'}`)}</title></circle>`;
 });
 g+=`<text x="${PL+PW/2}" y="${H-6}" text-anchor="middle" fill="var(--mt)" font-size="10">Sample index (hollow red = invalid)</text>`;
 return `<svg class="bn-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Per-pass scatter chart">${g}</svg>`;
}
function svgConcurrency(summary,metric){
 const rows=(summary||[]).filter(r=>r.metric===metric&&Number.isFinite(+r.median)&&Number.isFinite(+r.c));
 const cs=[...new Set(rows.map(r=>+r.c))].sort((a,b)=>a-b);
 if(cs.length<2)return svgEmpty('Need >=2 concurrency levels (e.g. C=1/4/8)');
 const seriesKeys=[...new Set(rows.map(r=>`${r.arm||'A'} · ${r.workload||'wl'}`))];
 const W=540,H=210,PL=52,PR=18,PT=22,PB=34,PW=W-PL-PR,PH=H-PT-PB;
 const maxV=Math.max(...rows.map(r=>+r.median))*1.12||1;
 const xOf=c=>PL+(cs.indexOf(c)/(cs.length-1))*PW;
 const yOf=v=>PT+PH-(v/maxV)*PH;
 let g='';
 for(let i=0;i<=4;i++){
  const v=maxV*i/4,y=yOf(v);
  g+=`<line x1="${PL}" y1="${y.toFixed(1)}" x2="${W-PR}" y2="${y.toFixed(1)}" stroke="var(--bd)" stroke-dasharray="2,3"/>`;
  g+=`<text x="${PL-6}" y="${(y+4).toFixed(1)}" text-anchor="end" fill="var(--mt)" font-size="10">${E(F(v,v>=100?0:1))}</text>`;
 }
 cs.forEach(c=>{
  const x=xOf(c);
  g+=`<text x="${x.toFixed(1)}" y="${H-PB+16}" text-anchor="middle" fill="var(--mt)" font-size="10">C=${E(c)}</text>`;
 });
 seriesKeys.forEach((sk,si)=>{
  const col=PAL[si%PAL.length];
  const pts=cs.map(c=>rows.find(r=>`${r.arm||'A'} · ${r.workload||'wl'}`===sk&&+r.c===c)).filter(Boolean);
  if(!pts.length)return;
  const d=pts.map((r,i)=>`${i?'L':'M'}${xOf(+r.c).toFixed(1)},${yOf(+r.median).toFixed(1)}`).join(' ');
  g+=`<path d="${d}" fill="none" stroke="${col}" stroke-width="2"/>`;
  pts.forEach(r=>{
   g+=`<circle cx="${xOf(+r.c).toFixed(1)}" cy="${yOf(+r.median).toFixed(1)}" r="3.8" fill="${col}"><title>${E(sk+' C='+r.c+': '+F(r.median))}</title></circle>`;
  });
 });
 const leg=seriesKeys.slice(0,5).map((sk,i)=>`<rect x="${PL+i*95}" y="4" width="9" height="9" rx="2" fill="${PAL[i%PAL.length]}"/><text x="${PL+i*95+12}" y="12" fill="var(--mt)" font-size="10">${E(sk.slice(0,13))}</text>`).join('');
 return `<svg class="bn-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Concurrency scaling chart">${leg}${g}</svg>`;
}
function svgAbDelta(abRows,metric){
 const rows=(abRows||[]).filter(r=>(!metric||r.metric===metric)&&Number.isFinite(+r.delta_pct));
 if(!rows.length)return svgEmpty('No A/B delta data');
 const W=540,RH=28,PT=20,PB=24,PL=132,PR=92,PW=W-PL-PR,H=PT+PB+rows.length*RH;
 let maxAbs=5;
 for(const r of rows){
  maxAbs=Math.max(maxAbs,Math.abs(+r.delta_pct));
  if(Array.isArray(r.ci95)){
   if(Number.isFinite(+r.ci95[0]))maxAbs=Math.max(maxAbs,Math.abs(+r.ci95[0]));
   if(Number.isFinite(+r.ci95[1]))maxAbs=Math.max(maxAbs,Math.abs(+r.ci95[1]));
  }
 }
 maxAbs*=1.15;
 const xOf=v=>PL+PW/2+(v/maxAbs)*(PW/2);
 const x0=xOf(0);
 let g=`<line x1="${x0.toFixed(1)}" y1="${PT}" x2="${x0.toFixed(1)}" y2="${H-PB}" stroke="var(--mt)" stroke-width="1"/>`;
 [-maxAbs,0,maxAbs].forEach(v=>{
  const x=xOf(v);
  g+=`<text x="${x.toFixed(1)}" y="${H-6}" text-anchor="middle" fill="var(--mt)" font-size="10">${v>0?'+':''}${E(F(v,1))}%</text>`;
 });
 rows.forEach((r,i)=>{
  const y=PT+i*RH+6,cy=y+8,d=+r.delta_pct;
  const col=r.verdict==='faster'?'var(--ok)':r.verdict==='slower'?'var(--er)':r.verdict==='insufficient'?'var(--wn)':'var(--mt)';
  const x1=Math.min(x0,xOf(d)),bw=Math.max(2,Math.abs(xOf(d)-x0));
  const lbl=`${r.workload||'wl'} C${r.c||1}`;
  g+=`<text x="${PL-6}" y="${(cy+4).toFixed(1)}" text-anchor="end" fill="var(--tx)" font-size="11">${E(lbl.slice(0,18))}</text>`;
  g+=`<rect x="${x1.toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="16" rx="3" fill="${col}" opacity="0.82"><title>${E(`${lbl}: ${d>=0?'+':''}${F(d,2)}% (${r.verdict||'n/a'}, ids=${r.ids||'n/a'})`)}</title></rect>`;
  if(Array.isArray(r.ci95)&&Number.isFinite(+r.ci95[0])&&Number.isFinite(+r.ci95[1])){
   const lo=xOf(+r.ci95[0]),hi=xOf(+r.ci95[1]);
   g+=`<line x1="${lo.toFixed(1)}" y1="${cy.toFixed(1)}" x2="${hi.toFixed(1)}" y2="${cy.toFixed(1)}" stroke="var(--tx)" stroke-width="1.6"/>`;
   g+=`<line x1="${lo.toFixed(1)}" y1="${(cy-4).toFixed(1)}" x2="${lo.toFixed(1)}" y2="${(cy+4).toFixed(1)}" stroke="var(--tx)" stroke-width="1.6"/>`;
   g+=`<line x1="${hi.toFixed(1)}" y1="${(cy-4).toFixed(1)}" x2="${hi.toFixed(1)}" y2="${(cy+4).toFixed(1)}" stroke="var(--tx)" stroke-width="1.6"/>`;
  }
  const tag=`${d>=0?'+':''}${F(d,1)}% ${r.verdict||''}`;
  g+=`<text x="${W-PR+6}" y="${(cy+4).toFixed(1)}" fill="${col}" font-size="10" font-weight="600">${E(tag)}</text>`;
 });
 return `<svg class="bn-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="A/B delta with CI95 chart">${g}</svg>`;
}
)STRIX_BENCH";

inline constexpr std::string_view kDashboardBenchJsPart3 = R"STRIX_BENCH(
function metricSelectHtml(){
 return `<select id="bn-met" class="bn-sel">${METRICS.map(([k,l])=>`<option value="${E(k)}"${S.metric===k?' selected':''}>${E(l)}</option>`).join('')}</select>`;
}
function renderRunView(){
 const curSuite=S.suites.find(x=>(x.id||x.name)===S.form.suite)||S.suites[0]||{};
 const wls=Array.isArray(curSuite.workloads)&&curSuite.workloads.length?curSuite.workloads.map(w=>typeof w==='string'?w:(w.id||w.name)):DEF_WL;
 const arms=S.arms.length?S.arms.map(a=>typeof a==='string'?a:(a.name||a.id)):['default'];
 const busy=!!S.activeId;
 const pct=S.live.total?Math.min(100,Math.round(100*S.live.done/S.live.total)):0;
 return `<div class="bn-grid">
 <div class="c">
  <h3>Configure Benchmark Run</h3>
  <div class="bn-f" style="margin-bottom:8px"><span>Suite</span>
   <select id="bn-suite" class="bn-sel">${(S.suites.length?S.suites:[{id:'core',version:1}]).map(x=>{const id=x.id||x.name||'core';return`<option value="${E(id)}"${S.form.suite===id?' selected':''}>${E(id)}${x.version?' v'+E(x.version):''}${x.sha256?' ('+E(String(x.sha256).slice(0,8))+')':''}</option>`;}).join('')}</select>
  </div>
  <div class="bn-f" style="margin-bottom:8px"><span>Workloads</span>
   <div class="bn-chk">${wls.map(w=>`<label><input type="checkbox" data-wl="${E(w)}"${S.form.workloads.includes(w)?' checked':''}>${E(w)}</label>`).join('')}</div>
  </div>
  <div class="bn-row" style="margin-bottom:8px">
   <label class="bn-f"><span>Passes</span><input id="bn-passes" type="number" min="1" max="200" value="${E(S.form.passes)}" style="width:80px"></label>
   <label class="bn-f"><span>Warmup</span><input id="bn-warmup" type="number" min="0" max="20" value="${E(S.form.warmup)}" style="width:80px"></label>
   <div class="bn-f"><span>Concurrency</span><div class="bn-chk">${[1,4,8].map(c=>`<label><input type="checkbox" data-cc="${c}"${S.form.concurrency.includes(c)?' checked':''}>C=${c}</label>`).join('')}</div></div>
  </div>
  <div class="bn-f" style="margin-bottom:8px"><span>Arms</span>
   <div class="bn-chk">${arms.map(a=>`<label><input type="checkbox" data-arm="${E(a)}"${S.form.arms.includes(a)?' checked':''}>${E(a)}</label>`).join('')}</div>
  </div>
  <div class="bn-row" style="margin-bottom:10px">
   <label class="bn-f" style="flex:1"><span>Run Name</span><input id="bn-name" type="text" placeholder="e.g. eager-vs-graphs" value="${E(S.form.name)}"></label>
   <label class="bn-f" style="flex:1"><span>Tags (comma-separated)</span><input id="bn-tags" type="text" placeholder="baseline, fast" value="${E(S.form.tags)}"></label>
  </div>
  <div class="bn-acts">
   <button id="bn-start" class="bp"${busy?' disabled':''}>Start Benchmark</button>
   <button id="bn-cancel"${busy?'':' disabled'}>Cancel Run</button>
   ${busy?`<span class="bg wn">POLLING PAUSED (${E(S.activeId)})</span>`:''}
  </div>
 </div>
 <div class="c">
  <h3>Live Progress</h3>
  <div class="s m">${E(S.live.log||'Idle. Ready to launch.')}</div>
  <div class="bn-prog"><div style="width:${pct}%"></div></div>
  <div class="s">Completed: ${E(S.live.done)}${S.live.total?' / '+E(S.live.total):''} · Status: ${E(S.live.phase||'idle')}</div>
  <div style="margin-top:10px">${S.live.samples.length?svgScatter(S.live.samples,S.metric):svgEmpty('Per-pass scatter updates after each pass')}</div>
 </div>
 </div>`;
}
function renderResultView(){
 const r=S.selRun;
 if(!r)return `<div class="c"><h3>Result</h3><p class="s">Select a run from History or execute a new benchmark.</p></div>`;
 const st=r.status||'unknown';
 const sc=st==='done'?'ok':st==='partial'||st==='cancelled'?'wn':'er';
 const tags=Array.isArray(r.tags)?r.tags:(r.label&&Array.isArray(r.label.tags)?r.label.tags:[]);
 const name=r.name||(r.label&&r.label.name)||r.id||'Unnamed';
 const notes=r.notes||(r.label&&r.label.notes)||'';
 const sum=Array.isArray(r.summary)?r.summary:[];
 const samples=Array.isArray(r.samples)?r.samples:[];
 const ab=Array.isArray(r.ab)?r.ab:[];
 const arms=Array.isArray(r.arms)?r.arms:[];
 return `<div class="c" style="margin-bottom:10px">
  <div class="bn-bar">
   <div class="bn-row"><span class="ti">${E(name)}</span><span class="bg ${sc}">${E(st)}</span><span class="s m">${E(r.id||'')}</span></div>
   <div class="bn-acts">
    ${metricSelectHtml()}
    <button id="bn-exp-json">Export JSON</button>
    <button id="bn-exp-csv">Export CSV</button>
    <button id="bn-del" class="er">Delete</button>
   </div>
  </div>
  <div class="s m">Suite: ${E(r.suite?.id||'-')} v${E(r.suite?.version??'-')} (${E(String(r.suite?.sha256||'').slice(0,12))}) · GPU: ${E(r.hardware?.gpu||r.hardware?.label||'-')} · Arms: ${E(arms.map(a=>`${a.name||'A'}:${a.model||'-'}(${a.profile||'-'})`).join(', ')||'-')}</div>
  <div class="bn-row" style="margin-top:8px">
   <input id="bn-ed-name" type="text" placeholder="Run name" value="${E(name)}" style="flex:1">
   <input id="bn-ed-tags" type="text" placeholder="tag1, tag2" value="${E(tags.join(', '))}" style="flex:1">
   <input id="bn-ed-notes" type="text" placeholder="Notes..." value="${E(notes)}" style="flex:2">
   <button id="bn-ed-save" class="bp">Save</button>
  </div>
 </div>
 <div class="bn-charts">
  <div class="c"><h3>Median &amp; IQR (${E(metricLabel(S.metric))})</h3>${svgBarIqr(sum,S.metric)}</div>
  <div class="c"><h3>Per-Pass Samples (${E(metricLabel(S.metric))})</h3>${svgScatter(samples,S.metric)}</div>
  <div class="c"><h3>Concurrency Scaling (${E(metricLabel(S.metric))})</h3>${svgConcurrency(sum,S.metric)}</div>
  ${ab.length?`<div class="c"><h3>A/B Delta &amp; CI95 (${E(metricLabel(S.metric))})</h3>${svgAbDelta(ab,S.metric)}</div>`:''}
 </div>
 <div class="c"><h3>Summary</h3><div class="tb"><table>
  <thead><tr><th>Arm</th><th>Workload</th><th>C</th><th>Metric</th><th>n</th><th>Median</th><th>IQR</th><th>p50</th><th>p95</th></tr></thead>
  <tbody>${sum.length?sum.map(x=>`<tr><td>${E(x.arm||'A')}</td><td>${E(x.workload||'-')}</td><td>${E(x.c??1)}</td><td class="m">${E(x.metric||'')}</td><td>${E(x.n??0)}</td><td>${E(F(x.median))}</td><td>${Array.isArray(x.iqr)?E(F(x.iqr[0])+' .. '+F(x.iqr[1])):'-'}</td><td>${E(F(x.p50))}</td><td>${E(FMT_P95(x.p95))}</td></tr>`).join(''):'<tr><td colspan="9" class="s">No summary rows</td></tr>'}</tbody>
 </table></div></div>`;
}
function renderHistoryView(){
 const q=S.filter.trim().toLowerCase();
 const list=S.runs.filter(r=>{
  if(!q)return true;
  const hay=[r.id,r.name,r.label?.name,r.status,r.suite?.id,...(r.tags||r.label?.tags||[])].join(' ').toLowerCase();
  return hay.includes(q);
 });
 return `<div class="c">
  <div class="bn-bar"><h3>Run History (${E(list.length)})</h3>
   <div class="bn-acts"><input id="bn-flt" type="text" placeholder="Filter by name, tag, id..." value="${E(S.filter)}"><button id="bn-ref">Refresh</button></div>
  </div>
  <div class="tb"><table>
   <thead><tr><th>Name</th><th>Status</th><th>ID</th><th>Suite</th><th>Tags</th><th>Actions</th></tr></thead>
   <tbody>${list.length?list.map(r=>{
    const nm=r.name||r.label?.name||r.id;
    const tgs=r.tags||r.label?.tags||[];
    const sc=r.status==='done'?'ok':r.status==='partial'||r.status==='cancelled'?'wn':'er';
    return `<tr><td>${E(nm)}</td><td><span class="bg ${sc}">${E(r.status||'-')}</span></td><td class="m">${E(r.id||'')}</td><td>${E(r.suite?.id||'-')}</td><td>${tgs.map(t=>`<span class="bn-tag">${E(t)}</span>`).join('')}</td>
    <td><button data-open="${E(r.id)}">Open</button> <button data-cmpa="${E(r.id)}">Set A</button> <button data-cmpb="${E(r.id)}">Set B</button> <button data-del="${E(r.id)}">Del</button></td></tr>`;
   }).join(''):'<tr><td colspan="6" class="s">No benchmark runs recorded yet.</td></tr>'}</tbody>
  </table></div>
 </div>`;
}
function buildCompareDelta(a,b,metric){
 if(a&&a.id===b?.id&&Array.isArray(a.ab)&&a.ab.length)return a.ab.filter(r=>!metric||r.metric===metric);
 const sa=(a?.summary||[]).filter(r=>r.metric===metric);
 const sb=(b?.summary||[]).filter(r=>r.metric===metric);
 const out=[];
 for(const ra of sa){
  const rb=sb.find(x=>x.workload===ra.workload&&+x.c===+ra.c&&(x.arm||'')===(ra.arm||''))
   ||sb.find(x=>x.workload===ra.workload&&+x.c===+ra.c);
  if(!rb||!ra.median)continue;
  const pct=((+rb.median-+ra.median)/Math.abs(+ra.median))*100;
  out.push({workload:ra.workload,c:ra.c,metric,delta_pct:pct,ci95:null,ids:'unavailable',verdict:'raw delta',a:ra.median,b:rb.median,p95a:ra.p95,p95b:rb.p95});
 }
 return out;
}
function renderCompareView(){
 const opts=S.runs.map(r=>`<option value="${E(r.id)}">${E(r.name||r.label?.name||r.id)} (${E(r.status||'-')})</option>`).join('');
 const rows=buildCompareDelta(S.cmpDataA,S.cmpDataB,S.metric);
 const merged=[
  ...(S.cmpDataA?.summary||[]).map(x=>Object.assign({},x,{arm:'A:'+(x.arm||'A')})),
  ...(S.cmpDataB&&S.cmpDataB.id!==S.cmpDataA?.id?(S.cmpDataB.summary||[]).map(x=>Object.assign({},x,{arm:'B:'+(x.arm||'B')})):[])
 ];
 return `<div class="c" style="margin-bottom:10px">
  <div class="bn-bar"><h3>Compare Runs (A vs B)</h3>
   <div class="bn-acts">
    <select id="bn-ca" class="bn-sel"><option value="">-- Run A --</option>${opts}</select>
    <select id="bn-cb" class="bn-sel"><option value="">-- Run B --</option>${opts}</select>
    ${metricSelectHtml()}
    <button id="bn-cmp-go" class="bp">Load Compare</button>
   </div>
  </div>
 </div>
 <div class="bn-charts">
  <div class="c"><h3>Delta % (B vs A · ${E(metricLabel(S.metric))})</h3>${svgAbDelta(rows,S.metric)}</div>
  <div class="c"><h3>Concurrency Overlay (${E(metricLabel(S.metric))})</h3>${svgConcurrency(merged,S.metric)}</div>
 </div>
 <div class="c"><h3>Side-by-Side</h3><div class="tb"><table>
  <thead><tr><th>Workload</th><th>C</th><th>Run A</th><th>Run B</th><th>Delta %</th><th>CI95</th><th>IDs</th><th>Verdict</th></tr></thead>
  <tbody>${rows.length?rows.map(r=>`<tr><td>${E(r.workload||'-')}</td><td>${E(r.c??1)}</td><td>${E(r.a!=null?F(r.a):'-')}</td><td>${E(r.b!=null?F(r.b):'-')}</td><td>${r.delta_pct>=0?'+':''}${E(F(r.delta_pct,2))}%</td><td>${Array.isArray(r.ci95)?E(F(r.ci95[0],2)+'% .. '+F(r.ci95[1],2)+'%'):'-'}</td><td>${E(r.ids||'-')}</td><td><span class="bg ${r.verdict==='faster'?'ok':r.verdict==='slower'?'er':r.verdict==='insufficient'?'wn':''}">${E(r.verdict||'-')}</span></td></tr>`).join(''):'<tr><td colspan="8" class="s">Select Run A and Run B then click Load Compare.</td></tr>'}</tbody>
 </table></div></div>`;
}
)STRIX_BENCH";

inline constexpr std::string_view kDashboardBenchJsPart4 = R"STRIX_BENCH(
async function downloadExport(id,fmt){
 try{
  const res=await fetch(baseUrl()+'/v1/bench/runs/'+encodeURIComponent(id)+'/export?format='+encodeURIComponent(fmt),{headers:authHeaders()});
  if(!res.ok)throw new Error('HTTP '+res.status);
  const blob=await res.blob();
  const u=URL.createObjectURL(blob);
  const a=document.createElement('a');a.href=u;a.download=`bench-${id}.${fmt}`;
  document.body.appendChild(a);a.click();a.remove();
  setTimeout(()=>URL.revokeObjectURL(u),1000);
 }catch(e){S.err='Export: '+e.message;render();}
}
function bindEvents(el){
 const on=(id,ev,fn)=>{const n=document.getElementById(id);if(n)n.addEventListener(ev,fn);};
 on('bn-conn','click',()=>{
  const parsedHost=parseLoopbackHost(document.getElementById('bn-host')?.value);
  if(!parsedHost){
   S.err='Host must be loopback (127.0.0.1, localhost, or [::1]).';
   render();
   return;
  }
  S.host=parsedHost;
  S.token=(document.getElementById('bn-tok')?.value||'').trim();
  sessionStorage.setItem('strix_bench_host',S.host);
  sessionStorage.setItem('strix_bench_token',S.token);
  connectAndLoad();
 });
 el.querySelectorAll('[data-v]').forEach(b=>b.addEventListener('click',()=>{S.view=b.dataset.v;render();}));
 on('bn-met','change',e=>{S.metric=e.target.value;render();});
 on('bn-suite','change',e=>{S.form.suite=e.target.value;render();});
 on('bn-start','click',async()=>{
  S.err='';
  S.form.passes=Math.max(1,parseInt(document.getElementById('bn-passes')?.value||'10',10)||10);
  S.form.warmup=Math.max(0,parseInt(document.getElementById('bn-warmup')?.value||'2',10)||0);
  S.form.name=(document.getElementById('bn-name')?.value||'').trim();
  S.form.tags=(document.getElementById('bn-tags')?.value||'').trim();
  S.form.workloads=[...el.querySelectorAll('[data-wl]:checked')].map(x=>x.dataset.wl);
  S.form.concurrency=[...el.querySelectorAll('[data-cc]:checked')].map(x=>+x.dataset.cc);
  S.form.arms=[...el.querySelectorAll('[data-arm]:checked')].map(x=>x.dataset.arm);
  if(!S.form.workloads.length){S.err='Select at least one workload.';render();return;}
  if(!S.form.concurrency.length){S.err='Select at least one concurrency level.';render();return;}
  try{
   const body={suite:S.form.suite,workloads:S.form.workloads,passes:S.form.passes,warmup:S.form.warmup,concurrency:S.form.concurrency,arms:S.form.arms,name:S.form.name,tags:S.form.tags?S.form.tags.split(',').map(t=>t.trim()).filter(Boolean):[]};
   const res=await api('/v1/bench/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
   const id=res.id||res.run_id;
   if(id)streamEvents(id);
  }catch(e){
   S.err=e.status===409?'Another benchmark run is already active (HTTP 409).':e.message;
   render();
  }
 });
 on('bn-cancel','click',async()=>{
  if(!S.activeId)return;
  try{await api('/v1/bench/runs/'+encodeURIComponent(S.activeId)+'/cancel',{method:'POST'});}catch(e){S.err=e.message;}
  if(S.activeAc)S.activeAc.abort();
 });
 on('bn-ed-save','click',async()=>{
  if(!S.selRun?.id)return;
  const name=(document.getElementById('bn-ed-name')?.value||'').trim();
  const tags=(document.getElementById('bn-ed-tags')?.value||'').split(',').map(t=>t.trim()).filter(Boolean);
  const notes=document.getElementById('bn-ed-notes')?.value||'';
  try{
   await api('/v1/bench/runs/'+encodeURIComponent(S.selRun.id),{method:'PATCH',headers:{'Content-Type':'application/json'},body:JSON.stringify({name,tags,notes})});
   await openRun(S.selRun.id,true);
   const rl=await api('/v1/bench/runs');S.runs=Array.isArray(rl)?rl:(rl.runs||[]);
  }catch(e){S.err=e.message;render();}
 });
 on('bn-del','click',async()=>{
  if(!S.selRun?.id)return;
  try{
   await api('/v1/bench/runs/'+encodeURIComponent(S.selRun.id),{method:'DELETE'});
   S.selRun=null;S.view='history';await connectAndLoad();
  }catch(e){S.err=e.message;render();}
 });
 on('bn-exp-json','click',()=>{if(S.selRun?.id)downloadExport(S.selRun.id,'json');});
 on('bn-exp-csv','click',()=>{if(S.selRun?.id)downloadExport(S.selRun.id,'csv');});
 on('bn-flt','input',e=>{S.filter=e.target.value;render();});
 on('bn-ref','click',connectAndLoad);
 el.querySelectorAll('[data-open]').forEach(b=>b.addEventListener('click',()=>openRun(b.dataset.open,true)));
 el.querySelectorAll('[data-cmpa]').forEach(b=>b.addEventListener('click',()=>{S.cmpA=b.dataset.cmpa;S.view='compare';loadCompare();}));
 el.querySelectorAll('[data-cmpb]').forEach(b=>b.addEventListener('click',()=>{S.cmpB=b.dataset.cmpb;S.view='compare';loadCompare();}));
 el.querySelectorAll('[data-del]').forEach(b=>b.addEventListener('click',async()=>{
  try{await api('/v1/bench/runs/'+encodeURIComponent(b.dataset.del),{method:'DELETE'});await connectAndLoad();}catch(e){S.err=e.message;render();}
 }));
 const ca=document.getElementById('bn-ca'),cb=document.getElementById('bn-cb');
 if(ca)ca.value=S.cmpA;if(cb)cb.value=S.cmpB;
 on('bn-cmp-go','click',()=>{S.cmpA=ca?.value||'';S.cmpB=cb?.value||'';loadCompare();});
}
async function loadCompare(){
 try{
  const [da,db]=await Promise.all([
   S.cmpA?api('/v1/bench/runs/'+encodeURIComponent(S.cmpA)):null,
   S.cmpB?(S.cmpB===S.cmpA?null:api('/v1/bench/runs/'+encodeURIComponent(S.cmpB))):null
  ]);
  S.cmpDataA=da;S.cmpDataB=S.cmpB===S.cmpA?da:db;
 }catch(e){S.err=e.message;}
 render();
}
function render(){
 const el=rootEl();if(!el)return;
 const pill=S.status==='ok'?['CONNECTED','ok']:S.status==='auth'?['AUTH ERR','er']:S.status==='connecting'?['CONNECTING','ac']:['OFFLINE','wn'];
 const hdr=`<div class="c" style="margin-bottom:10px">
  <div class="bn-bar">
   <div class="bn-row"><span class="ti">Benchmark</span><span class="bg ${pill[1]}">${pill[0]}</span></div>
   <div class="bn-row">
    <input id="bn-host" type="text" placeholder="127.0.0.1:8099" value="${E(S.host)}" size="16" autocomplete="off">
    <input id="bn-tok" type="password" placeholder="Session token" value="${E(S.token)}" size="16" autocomplete="off">
    <button id="bn-conn" class="bp">Connect</button>
   </div>
  </div>
  ${S.err?`<div class="e">${E(S.err)}</div>`:''}
  <div class="bn-nav">
   ${[['run','Run'],['result','Result'],['history','History'],['compare','Compare']].map(([k,l])=>`<button data-v="${k}" class="${S.view===k?'bp':''}">${l}</button>`).join('')}
  </div>
 </div>`;
 const body=S.status==='offline'?renderOffline():(S.view==='run'?renderRunView():S.view==='result'?renderResultView():S.view==='history'?renderHistoryView():renderCompareView());
 el.innerHTML=hdr+body;
 bindEvents(el);
}
readHash();
window.__strixBench={onShow(){if(S.status==='idle')connectAndLoad();else render();},connect:connectAndLoad,parseLoopbackHost};
connectAndLoad();
})();
)STRIX_BENCH";

static_assert(kDashboardBenchJsPart1.size() < 16000U, "bench.js part 1 must stay under MSVC C2026 limit");
static_assert(kDashboardBenchJsPart2.size() < 16000U, "bench.js part 2 must stay under MSVC C2026 limit");
static_assert(kDashboardBenchJsPart3.size() < 16000U, "bench.js part 3 must stay under MSVC C2026 limit");
static_assert(kDashboardBenchJsPart4.size() < 16000U, "bench.js part 4 must stay under MSVC C2026 limit");
static_assert(kDashboardBenchJsPart1.size() + kDashboardBenchJsPart2.size() +
              kDashboardBenchJsPart3.size() + kDashboardBenchJsPart4.size() < 64U * 1024U,
              "combined dashboard bench.js asset must stay under 64 KiB");

[[nodiscard]] inline std::string_view dashboard_bench_js() {
    static const std::string js = [] {
        std::string out;
        out.reserve(kDashboardBenchJsPart1.size() + kDashboardBenchJsPart2.size() +
                    kDashboardBenchJsPart3.size() + kDashboardBenchJsPart4.size());
        out.append(kDashboardBenchJsPart1);
        out.append(kDashboardBenchJsPart2);
        out.append(kDashboardBenchJsPart3);
        out.append(kDashboardBenchJsPart4);
        return out;
    }();
    return js;
}

}  // namespace strix::serve
