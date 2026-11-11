import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {spawn} from 'node:child_process';
const root=path.dirname(fileURLToPath(import.meta.url)),profile=path.join(root,'qa_profile');
const build=JSON.parse(fs.readFileSync(path.join(root,'report_build.json'),'utf8'));
const log=fs.openSync(path.join(root,'browser_spawn.log'),'w'),started=Date.now();
const chrome=spawn('C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',['--headless=new','--disable-gpu','--no-first-run','--no-default-browser-check','--remote-debugging-port=0','--enable-logging=stderr',`--user-data-dir=${profile}`,'about:blank'],{windowsHide:true,stdio:['ignore','ignore',log]});
let ws,id=0;const pending=new Map(),errors=[],network=[];const pause=ms=>new Promise(r=>setTimeout(r,ms));
function assert(v,m){if(!v)throw Error(m)}
function call(method,params={}){return new Promise((resolve,reject)=>{const n=++id;pending.set(n,{resolve,reject});ws.send(JSON.stringify({id:n,method,params}));setTimeout(()=>{if(pending.has(n)){pending.delete(n);reject(Error('timeout '+method))}},30000).unref()})}
async function js(expression){const r=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails));return r.result.value}
async function shot(name){const r=await call('Page.captureScreenshot',{format:'png'});fs.writeFileSync(path.join(root,name),Buffer.from(r.data,'base64'))}
try{
 const portfile=path.join(profile,'DevToolsActivePort');for(let j=0;(!fs.existsSync(portfile)||fs.statSync(portfile).mtimeMs<started)&&j<100&&chrome.exitCode===null;j++)await pause(100);
 assert(fs.existsSync(portfile)&&fs.statSync(portfile).mtimeMs>=started,'Chrome start failed: '+fs.readFileSync(path.join(root,'browser_spawn.log'),'utf8').slice(-3000));
 const port=fs.readFileSync(portfile,'utf8').split('\n')[0],tabs=await(await fetch(`http://127.0.0.1:${port}/json/list`)).json();ws=new WebSocket(tabs.find(t=>t.type==='page').webSocketDebuggerUrl);await new Promise((ok,no)=>{ws.onopen=ok;ws.onerror=no});
 ws.onmessage=event=>{const r=JSON.parse(event.data),p=pending.get(r.id);if(p){pending.delete(r.id);r.error?p.reject(Error(JSON.stringify(r.error))):p.resolve(r.result)}else if(r.method==='Runtime.exceptionThrown')errors.push(r.params);else if(r.method==='Network.requestWillBeSent'&&/^https?:/.test(r.params.request.url))network.push(r.params.request.url)};
 ws.onclose=()=>{for(const p of pending.values())p.reject(Error('Browser closed'));pending.clear()};
 await call('Page.enable');await call('Runtime.enable');await call('Network.enable');await call('Emulation.setDeviceMetricsOverride',{width:1280,height:1500,deviceScaleFactor:1,mobile:false});await call('Page.navigate',{url:pathToFileURL(path.join(root,'REPORT.html')).href});
 for(let j=0;j<100;j++){if(await js(`document.readyState==='complete'&&document.querySelectorAll('.case').length===${build.cases}`))break;await pause(100)}
 const desktop=await js("({title:document.title,cases:document.querySelectorAll('.case').length,structures:document.querySelectorAll('figure svg').length,frozen:document.querySelectorAll('.frozen').length,opened:document.querySelectorAll('.opened').length,overflow:document.documentElement.scrollWidth>innerWidth})");
 assert(desktop.cases===200&&desktop.structures===build.structures&&desktop.frozen===200&&desktop.opened===200&&!desktop.overflow,'desktop counts/layout');await shot('report_desktop.png');
 const filters={};for(const value of Object.keys(build.expected_filters))filters[value]=await js(`document.querySelector('#filter').value=${JSON.stringify(value)};filterCases();document.querySelectorAll('.case:not([hidden])').length`);
 assert(Object.entries(build.expected_filters).every(([k,v])=>filters[k]===v),'filter counts');
 await js("document.querySelector('#filter').value='all';document.querySelector('#search').value='X173';filterCases()");assert(await js("document.querySelectorAll('.case:not([hidden])').length")===1,'case search');
 await js("document.querySelector('#search').value='';filterCases();document.querySelector('#expand').click()");assert(await js("document.querySelectorAll('.case[open]').length")===200,'expand');await js("document.querySelector('#collapse').click()");assert(await js("document.querySelectorAll('.case[open]').length")===0,'collapse');
 const gain=build.primary_corrections[0]||'X001';await js(`location.hash=${JSON.stringify(gain)}`);await pause(150);assert(await js(`document.getElementById(${JSON.stringify(gain)}).open`),'hash');await shot('report_case_desktop.png');
 const decision=JSON.parse(fs.readFileSync(path.join(root,'predictions_frozen.json'),'utf8'));
 const texts=await js("Object.fromEntries([...document.querySelectorAll('.case')].map(el=>[el.id,el.querySelector('.frozen').textContent]))");
 for(const [mid,r] of Object.entries(decision))for(const k of ['evidence','contrast','model_use','limit'])assert(texts[mid].includes(r[k]),'preserved rationale '+mid+' '+k);
 await call('Emulation.setDeviceMetricsOverride',{width:320,height:1400,deviceScaleFactor:1,mobile:false});await js("location.hash='';document.querySelector('#collapse').click();scrollTo(0,0)");await pause(100);
 const mobile=await js("({width:innerWidth,scroll:document.documentElement.scrollWidth,overflow:document.documentElement.scrollWidth>innerWidth})");assert(!mobile.overflow,'mobile overflow');await shot('report_mobile.png');
 const loss=build.primary_damages[0]||gain;await js(`location.hash=${JSON.stringify(loss)}`);await pause(100);assert(await js("document.documentElement.scrollWidth<=innerWidth"),'case mobile overflow');await shot('report_case_mobile.png');
 await js("location.hash='X053'");await pause(100);assert(await js("document.getElementById('X053').textContent.includes('La respuesta está ausente de la lista')"),'empty case visible');
 assert(errors.length===0&&network.length===0,'javascript errors or external requests');
 const result={status:'PASS',desktop,mobile,filters,manual_rationale_fields_checked:800,search:true,expand_all:true,hash_navigation:true,empty_case_visible:true,javascript_errors:errors,external_requests:network};fs.writeFileSync(path.join(root,'report_qa.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result));await call('Browser.close').catch(()=>{});
}finally{if(ws)ws.close();if(chrome.exitCode===null)chrome.kill()}
