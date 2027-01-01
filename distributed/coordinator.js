'use strict';
const http=require('node:http'),fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const tf=require('@tensorflow/tfjs');
const {GPT}=require('../model/gpt');
const {Tokenizer}=require('../model/tokenizer');
const ROOT=path.join(__dirname,'..'),MODEL=path.join(ROOT,'model');
const PORT=Number(process.env.DIST_PORT)||Number(process.env.PORT)||8787,MIN_WORKERS=Math.max(1,Number(process.env.DIST_MIN_WORKERS)||1),LEASE_MS=60000,DIST_SECRET=process.env.DIST_SECRET||'';
let model,optimizer,tokenizer,examples=[],round=0,workers=new Map(),pending=new Map(),activeTasks=new Map(),completed=0,savedOptimizer=null;\nlet localTraining={running:false,stop:false,step:0,target:0,loss:null,error:null,startedAt:null};
function send(res,status,obj){res.writeHead(status,{'content-type':'application/json; charset=utf-8','access-control-allow-origin':'*','cache-control':'no-store'});res.end(JSON.stringify(obj));}
function readBody(req){return new Promise((ok,no)=>{let s='';req.on('data',c=>{s+=c;if(s.length>20*1024*1024){no(Error('Request too large'));req.destroy();}});req.on('end',()=>{try{ok(JSON.parse(s||'{}'));}catch(e){no(e);}});req.on('error',no);});}
function loadExamples(){
 const dir=path.join(ROOT,'data');
 if(fs.existsSync(dir)){
  for(const file of fs.readdirSync(dir).filter(x=>x.endsWith('.json'))){
   const data=JSON.parse(fs.readFileSync(path.join(dir,file),'utf8'));
   for(const row of (Array.isArray(data)?data:(data.items||[]))){
    if(row&&typeof row.q==='string'&&typeof row.a==='string'&&row.q.trim()&&row.a.trim())
     examples.push('Пользователь: '+row.q.trim()+'\nCracken: '+row.a.trim()+'\n');
   }
  }
 }
 try{
  const skills=require('../code-skills');
  for(const [lang,pack] of Object.entries(skills.packs||{}))
   for(const item of pack.instructions||[])
    examples.push('Пользователь: Объясни '+lang+' '+item.topic+'.\nCracken: '+item.instruction+' Пример: '+item.example+'\n');
 }catch(error){console.warn('Could not load code-skills:',error.message);}
 const chat=[
  ['Привет!','Привет! Рад тебя видеть. Как дела?'],
  ['Как дела?','Всё хорошо, спасибо! А у тебя как проходит день?'],
  ['Мне скучно','Давай найдём занятие! Можем придумать игру, обсудить интересную тему или что-нибудь создать.'],
  ['Спасибо!','Пожалуйста! Рад, что смог помочь.'],
  ['Пока','Пока! Хорошего тебе дня, ещё увидимся.'],
  ['Расскажи шутку','Почему программист не любит природу? Там слишком много багов.'],
  ['Я устал','Похоже, день выдался непростым. Иногда полезно немного отдохнуть и переключиться.'],
  ['Мне грустно','Жаль, что настроение сейчас такое. Хочешь рассказать, что произошло? Я постараюсь поддержать разговор.'],
  ['Я рад!','Классно! Такие моменты стоит ценить. Что случилось хорошего?'],
  ['Что такое искусственный интеллект?','Искусственный интеллект — это программы, которые находят закономерности в данных и выполняют задачи, обычно требующие человеческого интеллекта.'],
  ['Что такое JavaScript?','JavaScript — язык программирования для интерактивных сайтов, серверов и приложений.'],
  ['Почему небо голубое?','Атмосфера сильнее рассеивает короткие синие волны солнечного света, поэтому небо кажется голубым.'],
  ['Что можно поделать вечером?','Можно посмотреть фильм, поиграть, прогуляться, послушать музыку или заняться небольшим творческим проектом.'],
  ['Я не понял','Ничего страшного. Попробую объяснить иначе и привести простой пример.'],
  ['Объясни простыми словами','Конечно! Объясню проще и по шагам, без лишних терминов.'],
  ['Ты можешь ошибаться?','Да. Я могу ошибаться или неправильно понять вопрос, поэтому важные факты лучше перепроверять.'],
  ['Кто ты?','Я Cracken — экспериментальная языковая модель, которую обучают отвечать на вопросы и поддерживать диалог.'],
  ['Давай поговорим','Давай! Можем обсудить игры, технологии, фильмы или любую тему, которая тебе интересна.'],
  ['Сколько будет 2 плюс 2?','2 + 2 = 4.'],
  ['Доброе утро','Доброе утро! Пусть день начнётся спокойно и продуктивно.'],
  ['Доброй ночи','Доброй ночи! Хорошего отдыха.']
 ];
 for(let repeat=0;repeat<6;repeat++)
  for(const [q,a] of chat)examples.push('Пользователь: '+q+'\nCracken: '+a+'\n');
 if(!examples.length)throw Error('No training examples: add data/*.json or check code-skills.js');
 console.log('Loaded '+examples.length+' training examples.');
}
function sample(ctx,batch){const xs=[],ys=[];for(let b=0;b<batch;b++){const row=tokenizer.encode(examples[Math.floor(Math.random()*examples.length)],{bos:true,eos:true});const start=Math.floor(Math.random()*Math.max(1,row.length-ctx));const x=row.slice(start,start+ctx),y=row.slice(start+1,start+ctx+1);while(x.length<ctx)x.push(0);while(y.length<ctx)y.push(0);xs.push(x);ys.push(y);}return {x:xs,y:ys};}
function snapshot(){return Object.fromEntries(Object.entries(model.vars).map(([k,v])=>[k,Array.from(v.dataSync())]));}
async function checkpoint(){
 const state=await optimizer.getWeights();
 let saved;
 try{saved=state.map(w=>{const copy=w.tensor.clone();try{return {name:w.name,shape:copy.shape,dtype:copy.dtype,values:Array.from(copy.dataSync())};}finally{copy.dispose();}});}
 finally{/* Preserve optimizer-owned tensors returned by getWeights. */}
 const p={...model.export(),version:4,step:completed,tokenizer:'bpe',optimizer:saved};
 fs.mkdirSync(MODEL,{recursive:true});
 const tmp=path.join(MODEL,'weights.tmp');fs.writeFileSync(tmp,JSON.stringify(p));fs.renameSync(tmp,path.join(MODEL,'weights.json'));
 console.log('Distributed checkpoint saved at step '+completed+' (Adam state included).');
}
async function aggregate(){const items=[...pending.values()];pending.clear();if(!items.length)return null;const byName=new Map(Object.entries(model.vars)),acc={};for(const item of items)for(const [name,arr] of Object.entries(item.gradients)){if(!byName.has(name))throw Error('Unknown gradient variable '+name);if(!Array.isArray(arr)||arr.length!==byName.get(name).size)throw Error('Invalid gradient size for '+name);if(!acc[name])acc[name]=new Float64Array(arr.length);for(let i=0;i<arr.length;i++){if(!Number.isFinite(arr[i]))throw Error('Non-finite gradient');acc[name][i]+=arr[i];}}const grads={};for(const [name,sum] of Object.entries(acc)){const v=byName.get(name);grads[name]=tf.tensor(Float32Array.from(sum,x=>x/items.length),v.shape);}
const gradNames=Object.keys(grads),gradValues=Object.values(grads);
const norm=tf.tidy(()=>tf.sqrt(tf.addN(gradValues.map(t=>t.square().sum()))).dataSync()[0]);
const clip=Number(process.env.DIST_GRAD_CLIP)||1.0,scale=Math.min(1,clip/(norm+1e-6)),clipped={};
gradNames.forEach(name=>clipped[name]=tf.tidy(()=>grads[name].mul(scale)));
Object.values(grads).forEach(t=>t.dispose());optimizer.applyGradients(clipped);Object.values(clipped).forEach(t=>t.dispose());completed++;if(completed%10===0)await checkpoint();round++;return {round,workers:items.length,steps:completed};}
async function main(){await tf.setBackend('cpu');await tf.ready();loadExamples();const wp=path.join(MODEL,'weights.json'),tp=path.join(MODEL,'tokenizer.json');if(fs.existsSync(wp)&&fs.existsSync(tp)){const saved=JSON.parse(fs.readFileSync(wp,'utf8'));tokenizer=Tokenizer.load(tp);model=new GPT(saved.config);model.import(saved);completed=Number(saved.step)||0;savedOptimizer=saved.optimizer||null;console.log('Loaded checkpoint at step '+completed);}else{tokenizer=Tokenizer.train(examples,Number(process.env.CRACKEN_VOCAB)||4096);tokenizer.save(tp);model=new GPT({vocabSize:tokenizer.vocabSize,context:96,dim:128,heads:4,layers:4,ff:384});const initial={...model.export(),version:3,step:0,tokenizer:'bpe'};fs.writeFileSync(wp,JSON.stringify(initial));console.log('Initialized fresh distributed model; training starts from step 0.');}optimizer=tf.train.adam(Number(process.env.DIST_LR)||0.0002);
 if(Array.isArray(savedOptimizer)&&savedOptimizer.length){
  const restore=savedOptimizer.map(w=>({name:w.name,tensor:tf.tensor(w.values,w.shape,w.dtype||'float32')}));
  try{await optimizer.setWeights(restore);console.log('Restored distributed Adam optimizer state.');}
  catch(e){console.warn('Could not restore distributed Adam state:',e.message);}
  finally{restore.forEach(w=>w.tensor.dispose());}
 }
const server=http.createServer(async(req,res)=>{const u=new URL(req.url,'http://localhost');if(req.method==='OPTIONS'){res.writeHead(204,{'access-control-allow-origin':'*','access-control-allow-methods':'GET,POST,OPTIONS','access-control-allow-headers':'content-type,x-cracken-token'});return res.end();}
try{
if(DIST_SECRET&&req.method==='POST'&&req.headers['x-cracken-token']!==DIST_SECRET)return send(res,401,{error:'Invalid connector token'});
if(req.method==='GET'&&u.pathname==='/api/status')return send(res,200,{service:'Cracken Distributed',ready:true,round,steps:completed,connectedWorkers:workers.size,waitingGradients:pending.size,examples:examples.length,architecture:model.config});
if(req.method==='GET'&&u.pathname==='/api/train/status')return send(res,200,{...localTraining,steps:completed,examples:examples.length});
if(req.method==='POST'&&u.pathname==='/api/train/start'){
 const b=await readBody(req);
 if(localTraining.running)return send(res,409,{error:'Training is already running'});
 if(activeTasks.size||pending.size)return send(res,409,{error:'Wait for distributed worker tasks to finish before starting local training'});
 const target=Math.max(1,Math.min(100000,Number(b.steps)||1000));
 const batchSize=Math.max(1,Math.min(8,Number(b.batch)||2));
 localTraining={running:true,stop:false,step:0,target,loss:null,error:null,startedAt:Date.now()};
 (async()=>{
  try{
   const rows=examples.map(s=>tokenizer.encode(s,{bos:true,eos:true})).filter(x=>x.length>3);
   if(!rows.length)throw Error('No encoded training examples');
   const ctx=model.config.context,clip=Number(process.env.DIST_GRAD_CLIP)||1;
   for(let n=1;n<=target&&!localTraining.stop;n++){
    const xs=[],ys=[];
    for(let k=0;k<batchSize;k++){
     const row=rows[Math.floor(Math.random()*rows.length)],start=Math.floor(Math.random()*Math.max(1,row.length-ctx));
     const x=row.slice(start,start+ctx),y=row.slice(start+1,start+ctx+1);
     while(x.length<ctx)x.push(0);while(y.length<ctx)y.push(0);xs.push(x);ys.push(y);
    }
    const tx=tf.tensor2d(xs,[batchSize,ctx],'int32'),ty=tf.tensor2d(ys,[batchSize,ctx],'int32');
    let result,clipped;
    try{
     result=tf.variableGrads(()=>model.loss(tx,ty),Object.values(model.vars));
     const loss=result.value.dataSync()[0];if(!Number.isFinite(loss))throw Error('Non-finite loss at local step '+n);
     const names=Object.keys(result.grads),vals=Object.values(result.grads);
     const norm=tf.tidy(()=>tf.sqrt(tf.addN(vals.map(t=>t.square().sum()))).dataSync()[0]);
     const scale=Math.min(1,clip/(norm+1e-6));clipped={};
     names.forEach(name=>clipped[name]=tf.tidy(()=>result.grads[name].mul(scale)));
     optimizer.applyGradients(clipped);localTraining.loss=loss;
    }finally{
     tx.dispose();ty.dispose();
     if(result){result.value.dispose();Object.values(result.grads).forEach(t=>t.dispose());}
     if(clipped)Object.values(clipped).forEach(t=>t.dispose());
    }
    localTraining.step=n;
    if(n%10===0||n===target)await checkpoint();
   }
  }catch(e){localTraining.error=e.message;}
  finally{localTraining.running=false;localTraining.stop=false;}
 })();
 return send(res,202,{ok:true,target});
}
if(req.method==='POST'&&u.pathname==='/api/train/stop'){
 localTraining.stop=true;return send(res,200,{ok:true,stopping:true});
}

if(req.method==='POST'&&u.pathname==='/api/import/checkpoint'){
 const b=await readBody(req);
 if(!b||!b.config||!b.weights) return send(res,400,{error:'Invalid checkpoint format'});
 if(JSON.stringify(b.config)!==JSON.stringify(model.config)) return send(res,409,{error:'Checkpoint architecture does not match coordinator model'});
 for(const [name,v] of Object.entries(model.vars)) if(!Array.isArray(b.weights[name])||b.weights[name].length!==v.size||b.weights[name].some(x=>!Number.isFinite(x))) return send(res,400,{error:'Invalid tensor: '+name});
 model.import({weights:b.weights}); completed=Number.isSafeInteger(b.step)&&b.step>=0?b.step:completed;
 if(Array.isArray(b.optimizer)){const restore=b.optimizer.map(w=>({name:w.name,tensor:tf.tensor(w.values,w.shape,w.dtype||'float32')}));try{await optimizer.setWeights(restore);savedOptimizer=b.optimizer;}finally{restore.forEach(w=>w.tensor.dispose());}}
 await checkpoint(); return send(res,200,{ok:true,step:completed});
}
if(req.method==='POST'&&u.pathname==='/api/import/tokenizer'){
 const b=await readBody(req);
 if(!Array.isArray(b.tokens)||!Array.isArray(b.merges)||b.tokens.length!==model.config.vocabSize) return send(res,409,{error:'Tokenizer vocabulary size must match model vocabSize'});
 const tmp=path.join(MODEL,'tokenizer.import.tmp');fs.writeFileSync(tmp,JSON.stringify(b));
 try{Tokenizer.load(tmp);fs.renameSync(tmp,path.join(MODEL,'tokenizer.json'));tokenizer=Tokenizer.load(path.join(MODEL,'tokenizer.json'));}
 catch(e){if(fs.existsSync(tmp))fs.unlinkSync(tmp);throw e;}
 return send(res,200,{ok:true,vocabSize:tokenizer.vocabSize});
}
if(req.method==='GET'&&u.pathname==='/api/checkpoint'){const file=path.join(MODEL,'weights.json');res.writeHead(200,{'content-type':'application/json','content-disposition':'attachment; filename=cracken-weights.json','access-control-allow-origin':'*'});return fs.createReadStream(file).pipe(res);}
if(req.method==='GET'&&u.pathname==='/api/tokenizer'){const file=path.join(MODEL,'tokenizer.json');res.writeHead(200,{'content-type':'application/json','content-disposition':'attachment; filename=cracken-tokenizer.json','access-control-allow-origin':'*'});return fs.createReadStream(file).pipe(res);}
if(req.method==='POST'&&u.pathname==='/api/worker/register'){const b=await readBody(req),id=crypto.randomUUID();workers.set(id,{name:String(b.name||'Worker').slice(0,80),lastSeen:Date.now()});return send(res,200,{workerId:id,protocol:1});}
if(req.method==='POST'&&u.pathname==='/api/worker/task'){if(localTraining.running)return send(res,409,{error:'Coordinator is running local training'});const b=await readBody(req),id=String(b.workerId||'');if(!workers.has(id))return send(res,403,{error:'Worker not registered'});workers.get(id).lastSeen=Date.now();const taskId=crypto.randomUUID();activeTasks.set(id,{taskId,round,createdAt:Date.now()});return send(res,200,{taskId,round,config:model.config,weights:snapshot(),batch:sample(model.config.context,Number(process.env.DIST_BATCH)||2)});}
if(req.method==='POST'&&u.pathname==='/api/worker/gradients'){const b=await readBody(req),id=String(b.workerId||'');if(!workers.has(id))return send(res,403,{error:'Worker not registered'});const task=activeTasks.get(id);if(!task||!b.taskId||b.taskId!==task.taskId)return send(res,409,{error:'Unknown, expired or already submitted task'});if(Date.now()-task.createdAt>LEASE_MS)return send(res,409,{error:'Task expired; request a fresh task'});if(!b.gradients||typeof b.gradients!=='object')return send(res,400,{error:'Missing gradients'});activeTasks.delete(id);pending.set(id,{gradients:b.gradients});workers.get(id).lastSeen=Date.now();let result={accepted:true,waiting:pending.size,required:MIN_WORKERS};if(pending.size>=MIN_WORKERS)result={...result,...await aggregate()};return send(res,200,result);}
if(req.method==='GET'&&u.pathname==='/'){res.writeHead(200,{'content-type':'text/html; charset=utf-8'});return fs.createReadStream(path.join(__dirname,'worker.html')).pipe(res);}
return send(res,404,{error:'Not found'});
}catch(e){return send(res,400,{error:e.message});}});
setInterval(()=>{const now=Date.now();for(const [id,w] of workers)if(now-w.lastSeen>LEASE_MS*3){workers.delete(id);pending.delete(id);activeTasks.delete(id);}for(const [id,t] of activeTasks)if(now-t.createdAt>LEASE_MS)activeTasks.delete(id);},LEASE_MS);
server.listen(PORT,'0.0.0.0',()=>console.log('Cracken Distributed listening on '+PORT));}
main().catch(e=>{console.error(e);process.exit(1);});
