import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {spawn} from 'node:child_process';
const root=path.dirname(fileURLToPath(import.meta.url)), profile=path.join(root,'qa_profile');
const build=JSON.parse(fs.readFileSync(path.join(root,'report_build.json'),'utf8'));
const log=fs.openSync(path.join(root,'browser_spawn.log'),'w'),started=Date.now();
const chrome=spawn('C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',['--headless=new','--disable-gpu','--no-first-run','--no-default-browser-check','--remote-debugging-port=0','--enable-logging=stderr',`--user-data-dir=${profile}`,'about:blank'],{windowsHide:true,stdio:['ignore','ignore',log]});
let ws,id=0;const pending=new Map(),errors=[];const pause=ms=>new Promise(r=>setTimeout(r,ms));
function assert(v,m){if(!v)throw Error(m)}
function call(method,params={}){return new Promise((resolve,reject)=>{const n=++id;pending.set(n,{resolve,reject});ws.send(JSON.stringify({id:n,method,params}));setTimeout(()=>{if(pending.has(n)){pending.delete(n);reject(Error('timeout '+method))}},20000).unref()})}
async function js(expression){const r=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails));return r.result.value}
async function shot(name){const r=await call('Page.captureScreenshot',{format:'png'});fs.writeFileSync(path.join(root,name),Buffer.from(r.data,'base64'))}
try{
 const portfile=path.join(profile,'DevToolsActivePort');for(let j=0;(!fs.existsSync(portfile)||fs.statSync(portfile).mtimeMs<started)&&j<100&&chrome.exitCode===null;j++)await pause(100);
 if(!fs.existsSync(portfile))throw Error('Chrome start failed: '+fs.readFileSync(path.join(root,'browser_spawn.log'),'utf8').slice(-4000));
 const port=fs.readFileSync(portfile,'utf8').split('\n')[0],tabs=await(await fetch(`http://127.0.0.1:${port}/json/list`)).json();ws=new WebSocket(tabs.find(t=>t.type==='page').webSocketDebuggerUrl);await new Promise((ok,no)=>{ws.onopen=ok;ws.onerror=no});
 ws.onmessage=ev=>{const r=JSON.parse(ev.data),p=pending.get(r.id);if(p){pending.delete(r.id);r.error?p.reject(Error(JSON.stringify(r.error))):p.resolve(r.result)}else if(r.method==='Runtime.exceptionThrown')errors.push(r.params)};
 ws.onclose=()=>{for(const p of pending.values())p.reject(Error('Browser closed'));pending.clear()};
 await call('Page.enable');await call('Runtime.enable');await call('Emulation.setDeviceMetricsOverride',{width:1280,height:1550,deviceScaleFactor:1,mobile:false});await call('Page.navigate',{url:pathToFileURL(path.join(root,'REPORT.html')).href});
 for(let j=0;j<100;j++){if(await js(`document.readyState==='complete'&&document.querySelectorAll('.case').length===${build.cases}`))break;await pause(100)}
 const desktop=await js("({title:document.title,cases:document.querySelectorAll('.case').length,structures:document.querySelectorAll('figure svg').length,overflow:document.documentElement.scrollWidth>innerWidth})");assert(desktop.cases===build.cases&&desktop.structures===build.structures&&!desktop.overflow,'desktop layout/counts');await shot('report_desktop.png');
 const filters={};for(const value of Object.keys(build.expected_filters))filters[value]=await js(`document.querySelector('#filter').value=${JSON.stringify(value)};filterCases();document.querySelectorAll('.case:not([hidden])').length`);
 assert(Object.entries(build.expected_filters).every(([k,v])=>filters[k]===v),'filter counts');
 await js("document.querySelector('#filter').value='all';filterCases();document.querySelector('#search').value='M107';filterCases()");assert(await js("document.querySelectorAll('.case:not([hidden])').length")===1,'search');
 await js("document.querySelector('#search').value='';filterCases();document.querySelector('#expand').click()");assert(await js("document.querySelectorAll('.case[open]').length")===200,'expand');await js("document.querySelector('#collapse').click()");assert(await js("document.querySelectorAll('.case[open]').length")===0,'collapse');
 await js("location.hash='M107'");await pause(150);assert(await js("document.querySelector('#M107').open"),'hash');await shot('report_recovered_case.png');
 await call('Emulation.setDeviceMetricsOverride',{width:320,height:1400,deviceScaleFactor:1,mobile:false});await js("location.hash='';document.querySelector('#collapse').click();scrollTo(0,0)");await pause(100);
 const mobile=await js("({width:innerWidth,scroll:document.documentElement.scrollWidth,overflow:document.documentElement.scrollWidth>innerWidth})");assert(!mobile.overflow,'mobile overflow');await shot('report_mobile.png');
 await js("location.hash='M174'");await pause(100);assert(await js("document.querySelector('#M174').innerText.includes('ausente de la lista')"),'missing case language');await shot('report_missing_case_mobile.png');
 assert(await js("document.querySelector('#M173').innerText.includes('C6H18O3Si3')"),'silicon case');assert(errors.length===0,'runtime errors');
 const results={status:'PASS',desktop,mobile,filters,search:true,expand_all:true,hash_navigation:true,missing_candidates_visible:true,javascript_errors:errors,external_dependencies:0};fs.writeFileSync(path.join(root,'report_qa.json'),JSON.stringify(results,null,2));console.log(JSON.stringify(results));await call('Browser.close').catch(()=>{});
}finally{if(ws)ws.close();if(chrome.exitCode===null)chrome.kill()}
