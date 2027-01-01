'use strict';
const http=require('node:http'),fs=require('node:fs'),path=require('node:path');
const {generate,stream}=require('./engine');
const PORT=Number(process.env.PORT)||10000,ROOT=__dirname;
function loadDb(){const dir=path.join(ROOT,'data');let rows=[];for(const f of ['general.json','programming.json','language.json','reasoning.json'])try{const x=JSON.parse(fs.readFileSync(path.join(dir,f),'utf8'));rows=rows.concat(Array.isArray(x)?x:(x.items||[]));}catch{}return rows;}
const db=loadDb();
function send(res,status,obj){res.writeHead(status,{'content-type':'application/json; charset=utf-8','cache-control':'no-store'});res.end(JSON.stringify(obj));}
function body(req){return new Promise((resolve,reject)=>{let s='';req.on('data',c=>{s+=c;if(s.length>1000000)reject(Error('Request too large'));});req.on('end',()=>{try{resolve(JSON.parse(s||'{}'));}catch(e){reject(e);}});req.on('error',reject);});}
const server=http.createServer(async(req,res)=>{
 const url=new URL(req.url,'http://localhost');
 if(req.method==='GET'&&url.pathname==='/api/health')return send(res,200,{ready:true,model:'Cracken 1.0',knowledge:db.length});
 if(req.method==='POST'&&url.pathname==='/api/chat'){
  try{const b=await body(req),prompt=String(b.message||'').slice(0,12000),history=Array.isArray(b.history)?b.history.slice(-12):[];
   if(b.stream===false)return send(res,200,generate(prompt,history,db));
   res.writeHead(200,{'content-type':'text/event-stream; charset=utf-8','cache-control':'no-cache, no-transform','connection':'keep-alive','x-accel-buffering':'no'});
   for await(const item of stream(prompt,history,db)){res.write('data: '+JSON.stringify(item)+'\\n\\n');await new Promise(r=>setTimeout(r,12));}
   res.write('data: [DONE]\\n\\n');res.end();
  }catch(e){if(!res.headersSent)send(res,400,{error:e.message});else res.end();}
  return;
 }
 if(req.method==='GET'&&(url.pathname==='/'||url.pathname==='/index.html')){const f=path.join(ROOT,'public','index.html');res.writeHead(200,{'content-type':'text/html; charset=utf-8'});return fs.createReadStream(f).pipe(res);}
 send(res,404,{error:'Not found'});
});
server.listen(PORT,'0.0.0.0',()=>console.log('Cracken 1.0 listening on '+PORT));
