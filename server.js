'use strict';
const http=require('node:http'),fs=require('node:fs'),path=require('node:path');
const {generate,stream}=require('./engine');
const nativeModel=require('./model/runtime');
const PORT=Number(process.env.PORT)||10000,ROOT=__dirname;
function loadDb(){
 const dir=path.join(ROOT,'data');let rows=[];
 for(const f of ['general.json','programming.json','language.json','reasoning.json']){
  try{const x=JSON.parse(fs.readFileSync(path.join(dir,f),'utf8'));rows=rows.concat(Array.isArray(x)?x:(x.items||[]));}catch{}
 }
 return rows;
}
const db=loadDb();
function send(res,status,obj){res.writeHead(status,{'content-type':'application/json; charset=utf-8','cache-control':'no-store'});res.end(JSON.stringify(obj));}
function body(req){return new Promise((resolve,reject)=>{let s='';req.on('data',c=>{s+=c;if(s.length>1000000)reject(Error('Request too large'));});req.on('end',()=>{try{resolve(JSON.parse(s||'{}'));}catch(e){reject(e);}});req.on('error',reject);});}
function cleanHistory(h){return (Array.isArray(h)?h:[]).filter(x=>x&&['user','assistant'].includes(x.role)&&typeof x.content==='string').slice(-12).map(x=>({role:x.role,content:x.content.slice(0,12000)}));}
function event(res,obj){res.write('data: '+JSON.stringify(obj)+'\n\n');}
const EFFORTS={
 low:{maxTokens:80,temperature:0.72,topK:16},
 medium:{maxTokens:160,temperature:0.78,topK:24},
 high:{maxTokens:260,temperature:0.80,topK:32},
 extra_high:{maxTokens:380,temperature:0.82,topK:40},
 max:{maxTokens:520,temperature:0.84,topK:48},
 maxthink:{maxTokens:700,temperature:0.82,topK:48}
};
function generationOptions(value){return EFFORTS[String(value||'medium').toLowerCase()]||EFFORTS.medium;}
async function answer(prompt,history,options){
 const text=await nativeModel.generate(prompt,history,options);
 return text||'Я пока не смог сформировать ответ. Попробуй переформулировать вопрос.';
}
const server=http.createServer(async(req,res)=>{
 const url=new URL(req.url,'http://localhost');
 if(req.method==='GET'&&url.pathname==='/api/health'){
  const model=await nativeModel.load();
  return send(res,200,{ready:true,model:'Cracken 1.0',engine:model?'native-js-transformer':'fallback-rules',nativeModelLoaded:Boolean(model),provider:'local',knowledge:db.length,architecture:model?model.model.config:null});
 }
 if(req.method==='POST'&&url.pathname==='/api/chat'){
  try{
   const b=await body(req),prompt=String(b.message||'').slice(0,12000),history=cleanHistory(b.history),options=generationOptions(b.effort);
   if(!prompt.trim())return send(res,400,{error:'Пустое сообщение'});
   const model=await nativeModel.load();
   if(model){
    if(b.stream===false){
     const text=await answer(prompt,history,options);
     return send(res,200,{text,engine:'native-js-transformer'});
    }
    res.writeHead(200,{'content-type':'text/event-stream; charset=utf-8','cache-control':'no-cache, no-transform','connection':'keep-alive','x-accel-buffering':'no'});
    res.flushHeaders?.();
    for await(const token of nativeModel.generateStream(prompt,history,options)){
     event(res,{token,engine:'native-js-transformer'});
    }
    event(res,{meta:{engine:'native-js-transformer'}});event(res,'[DONE]');res.end();return;
   }
   if(b.stream===false)return send(res,200,{...generate(prompt,history,db),engine:'fallback-rules',warning:'Собственные веса модели ещё не обучены или не найдены.'});
   res.writeHead(200,{'content-type':'text/event-stream; charset=utf-8','cache-control':'no-cache, no-transform','connection':'keep-alive','x-accel-buffering':'no'});
   res.flushHeaders?.();
   for await(const item of stream(prompt,history,db))event(res,item);
   event(res,{notice:'native-model-not-trained'});event(res,'[DONE]');res.end();return;
  }catch(e){if(!res.headersSent)return send(res,500,{error:e.message});event(res,{error:e.message});res.end();}
  return;
 }
 if(req.method==='GET'&&(url.pathname==='/'||url.pathname==='/index.html')){
  const file=path.join(ROOT,'public','index.html');res.writeHead(200,{'content-type':'text/html; charset=utf-8'});return fs.createReadStream(file).pipe(res);
 }
 send(res,404,{error:'Not found'});
});
server.listen(PORT,'0.0.0.0',()=>console.log('Cracken 1.0 native JS model server on '+PORT));
