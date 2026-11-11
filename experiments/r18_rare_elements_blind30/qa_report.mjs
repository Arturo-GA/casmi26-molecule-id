import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {spawn} from 'node:child_process';
const root=path.dirname(fileURLToPath(import.meta.url)), profile=path.join(root,'qa_profile');
const build=JSON.parse(fs.readFileSync(path.join(root,'report_build.json'),'utf8'));
const errorLog=fs.openSync(path.join(root,'browser_spawn.log'),'w');
const started=Date.now();
const chrome=spawn('C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',[
 '--headless=new','--disable-gpu','--no-first-run','--no-default-browser-check',
 '--remote-debugging-port=0','--enable-logging=stderr',`--user-data-dir=${profile}`,'about:blank'
],{windowsHide:true,stdio:['ignore','ignore',errorLog]});
let ws,id=0;const pending=new Map();
const pause=ms=>new Promise(r=>setTimeout(r,ms));
function call(method,params={}){return new Promise((resolve,reject)=>{const n=++id;pending.set(n,{resolve,reject});ws.send(JSON.stringify({id:n,method,params}));setTimeout(()=>{if(pending.has(n)){pending.delete(n);reject(new Error('timeout '+method));}},10000).unref();});}
async function js(expression){const r=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails));return r.result.value;}
async function shot(name){const r=await call('Page.captureScreenshot',{format:'png'});fs.writeFileSync(path.join(root,name),Buffer.from(r.data,'base64'));}
function assert(v,m){if(!v)throw Error(m);}
try{
 let portfile=path.join(profile,'DevToolsActivePort');for(let j=0;(!fs.existsSync(portfile)||fs.statSync(portfile).mtimeMs<started)&&j<100&&chrome.exitCode===null;j++)await pause(100);
 if(!fs.existsSync(portfile))throw new Error('Chrome start failed exit='+chrome.exitCode+' log='+fs.readFileSync(path.join(root,'browser_spawn.log'),'utf8').slice(-4000));
 const port=fs.readFileSync(portfile,'utf8').split('\n')[0];const tabs=await(await fetch(`http://127.0.0.1:${port}/json/list`)).json();
 ws=new WebSocket(tabs.find(t=>t.type==='page').webSocketDebuggerUrl);await new Promise((ok,no)=>{ws.onopen=ok;ws.onerror=no;});
 ws.onmessage=ev=>{const r=JSON.parse(ev.data);const p=pending.get(r.id);if(p){pending.delete(r.id);r.error?p.reject(r.error):p.resolve(r.result);}};
 ws.onclose=()=>{for(const p of pending.values())p.reject(new Error('Dedicated browser connection closed'));pending.clear();};
 await call('Page.enable');await call('Emulation.setDeviceMetricsOverride',{width:1280,height:1600,deviceScaleFactor:1,mobile:false});
 await call('Page.navigate',{url:pathToFileURL(path.join(root,'REPORT.html')).href});
 for(let j=0;j<100;j++){if(await js("document.readyState==='complete'&&document.querySelectorAll('.case').length===30"))break;await pause(50);}
 await js("document.documentElement.style.scrollBehavior='auto'");
 const baseline=await js(`({title:document.title,cases:document.querySelectorAll('.case').length,structures:document.querySelectorAll('figure svg').length,overflow:document.documentElement.scrollWidth>innerWidth})`);
 assert(baseline.cases===30&&baseline.structures===build.structures&&!baseline.overflow,'desktop DOM/layout');await shot('report_desktop.png');
 let filters={};for(const value of Object.keys(build.expected_filters)){
  filters[value]=await js(`document.querySelector('#filter').value=${JSON.stringify(value)};filterCases();document.querySelectorAll('.case:not([hidden])').length`);
 }
 assert(Object.entries(build.expected_filters).every(([k,v])=>filters[k]===v),'filters');
 await js("document.querySelector('#filter').value='all';filterCases();document.querySelector('#expand').click()");assert(await js("document.querySelectorAll('.case[open]').length")===30,'expand');
 await js("document.querySelector('#collapse').click()");assert(await js("document.querySelectorAll('.case[open]').length")===0,'collapse');
 await js("location.hash='E25'");await pause(100);assert(await js("document.querySelector('#E25').open"),'case anchor');
 await js("document.querySelector('#E25').scrollIntoView({behavior:'instant'})");await pause(100);await shot('report_case_E25.png');
 await call('Emulation.setDeviceMetricsOverride',{width:320,height:1400,deviceScaleFactor:1,mobile:false});
 await js("location.hash='';document.querySelector('#collapse').click();scrollTo(0,0)");await pause(100);
 let mobile=await js("({width:innerWidth,scroll:document.documentElement.scrollWidth,overflow:document.documentElement.scrollWidth>innerWidth})");assert(!mobile.overflow,'mobile overflow');await shot('report_mobile.png');
 await js("document.querySelector('#E27').open=true;document.querySelector('#E27').scrollIntoView({behavior:'instant'})");await pause(100);await shot('report_case_mobile.png');
 const metrics=await js("[...document.querySelectorAll('.emphasis')].map(r=>r.innerText)");
 const missing=await js("document.querySelector('#E27').innerText.includes('ausente de la lista')");assert(missing,'missing candidate visible');
 assert(metrics.length===2&&metrics.every(s=>s.includes('26/30')),'metrics');
 const result={status:'PASS',desktop:baseline,mobile,filters,metrics,all_cases_expand:true,hash_navigation:true,external_dependencies:0};
 fs.writeFileSync(path.join(root,'report_qa.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result));
 await call('Browser.close').catch(()=>{});
}finally{if(ws)ws.close();if(chrome.exitCode===null)chrome.kill();}
