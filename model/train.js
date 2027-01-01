'use strict';
const fs=require('node:fs'),path=require('node:path'),tf=require('@tensorflow/tfjs');
const {Tokenizer}=require('./tokenizer'),{GPT}=require('./gpt'),skills=require('../code-skills');
const ROOT=path.join(__dirname,'..'),DATA=path.join(ROOT,'data'),WEIGHTS=path.join(__dirname,'weights.json'),TOK=path.join(__dirname,'tokenizer.json');
const CHAT=[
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
function corpus(){
 const out=[];
 if(fs.existsSync(DATA))for(const f of fs.readdirSync(DATA).filter(x=>x.endsWith('.json')).sort()){
  const d=JSON.parse(fs.readFileSync(path.join(DATA,f),'utf8')),rows=Array.isArray(d)?d:(d.items||[]);
  for(const r of rows)if(r&&typeof r.q==='string'&&typeof r.a==='string'&&r.q.trim()&&r.a.trim())out.push('Пользователь: '+r.q.trim()+'\nCracken: '+r.a.trim()+'\n');
 }
 for(const [lang,pack] of Object.entries(skills.packs||{}))for(const x of pack.instructions||[])out.push('Пользователь: Объясни '+lang+' '+x.topic+'.\nCracken: '+x.instruction+' Пример: '+x.example+'\n');
 for(let n=0;n<6;n++)for(const [q,a] of CHAT)out.push('Пользователь: '+q+'\nCracken: '+a+'\n');
 return out;
}
function shuffle(a){const b=a.slice();for(let i=b.length-1;i>0;i--){const j=Math.floor(Math.random()*(i+1));[b[i],b[j]]=[b[j],b[i]];}return b;}
function sample(rows,ctx){const r=rows[Math.floor(Math.random()*rows.length)],start=Math.floor(Math.random()*Math.max(1,r.length-ctx));const x=r.slice(start,start+ctx),y=r.slice(start+1,start+ctx+1);while(x.length<ctx)x.push(0);while(y.length<ctx)y.push(0);return [x,y];}
function clipGradients(grads,maxNorm){
 const names=Object.keys(grads),values=names.map(n=>grads[n]);
 const norm=tf.tidy(()=>tf.sqrt(tf.addN(values.map(t=>t.square().sum()))).dataSync()[0]);
 const scale=Math.min(1,maxNorm/(norm+1e-6)),out={};
 names.forEach(n=>out[n]=tf.tidy(()=>grads[n].mul(scale)));
 return {grads:out,norm,scale};
}
function batch(rows,ctx,size){const xs=[],ys=[];for(let i=0;i<size;i++){const [x,y]=sample(rows,ctx);xs.push(x);ys.push(y);}return {x:tf.tensor2d(xs,[size,ctx],'int32'),y:tf.tensor2d(ys,[size,ctx],'int32')};}
async function evaluate(model,rows,ctx,size,count){
 let total=0;
 for(let i=0;i<count;i++){const b=batch(rows,ctx,size);try{const v=tf.tidy(()=>model.loss(b.x,b.y).dataSync()[0]);total+=v;}finally{b.x.dispose();b.y.dispose();}}
 return total/count;
}
async function optimizerState(opt){
 const list=await opt.getWeights();
 try{return list.map(w=>{const copy=w.tensor.clone();try{return {name:w.name,shape:copy.shape,dtype:copy.dtype,values:Array.from(copy.dataSync())};}finally{copy.dispose();}});}
 finally{/* getWeights may expose optimizer-owned tensors; do not dispose them. */}
}
async function restoreOptimizer(opt,saved){
 if(!Array.isArray(saved)||!saved.length)return false;
 const list=saved.map(w=>({name:w.name,tensor:tf.tensor(w.values,w.shape,w.dtype||'float32')}));
 try{await opt.setWeights(list);return true;}finally{list.forEach(w=>w.tensor.dispose());}
}
async function main(){
 await tf.setBackend('cpu');await tf.ready();
 const data=corpus();if(data.length<100)throw Error('Недостаточно обучающих примеров: '+data.length);
 const resume=process.env.CRACKEN_RESUME==='1'&&fs.existsSync(WEIGHTS)&&fs.existsSync(TOK);
 let tokenizer,previous=null;
 if(resume){tokenizer=Tokenizer.load(TOK);previous=JSON.parse(fs.readFileSync(WEIGHTS,'utf8'));console.log('Resume checkpoint',previous.step||0);}
 else{tokenizer=Tokenizer.train(data,Number(process.env.CRACKEN_VOCAB)||4096);tokenizer.save(TOK);}
 const encoded=data.map(s=>tokenizer.encode(s,{bos:true,eos:true})).filter(s=>s.length>3);
 const shuffled=shuffle(encoded),cut=Math.max(1,Math.floor(shuffled.length*.95));
 const train=shuffled.slice(0,cut),valid=shuffled.slice(cut);
 const ctx=previous?.config?.context||Number(process.env.CRACKEN_CONTEXT)||96;
 const config=previous?.config||{vocabSize:tokenizer.vocabSize,context:ctx,dim:128,heads:4,layers:4,ff:384};
 if(config.vocabSize!==tokenizer.vocabSize)throw Error('Tokenizer and checkpoint vocab mismatch; disable CRACKEN_RESUME.');
 const model=new GPT(config);if(previous)model.import(previous);
 const lr=Number(process.env.CRACKEN_LR)||0.0002,opt=tf.train.adam(lr);
 if(previous?.optimizer?.length){try{await restoreOptimizer(opt,previous.optimizer);console.log('Adam optimizer state restored.');}catch(e){console.warn('Could not restore Adam state; continuing with fresh optimizer:',e.message);}}
 const size=Number(process.env.CRACKEN_BATCH)||4,steps=Number(process.env.CRACKEN_STEPS)||1200,baseStep=previous?.step||0;
 const clip=Number(process.env.CRACKEN_GRAD_CLIP)||1.0,evalEvery=Number(process.env.CRACKEN_EVAL_EVERY)||100,saveEvery=Number(process.env.CRACKEN_SAVE_EVERY)||100;
 console.log('Cracken training',JSON.stringify(config),'examples',train.length,'validation',valid.length,'steps',steps,'lr',lr,'clip',clip);
 async function save(step){
  const p=model.export();p.version=4;p.step=baseStep+step;p.tokenizer='bpe';p.optimizer=await optimizerState(opt);
  const tmp=WEIGHTS+'.tmp';fs.writeFileSync(tmp,JSON.stringify(p));fs.renameSync(tmp,WEIGHTS);
  console.log('CHECKPOINT saved at step',p.step,'(Adam state included)');
 }
 for(let step=1;step<=steps;step++){
  const b=batch(train,ctx,size);
  let lossValue=NaN;
  try{
   const result=tf.variableGrads(()=>model.loss(b.x,b.y),Object.values(model.vars));
   lossValue=result.value.dataSync()[0];
   const clipped=clipGradients(result.grads,clip);
   opt.applyGradients(clipped.grads);
   result.value.dispose();Object.values(result.grads).forEach(t=>t.dispose());Object.values(clipped.grads).forEach(t=>t.dispose());
  }finally{b.x.dispose();b.y.dispose();}
  if(!Number.isFinite(lossValue))throw Error('Non-finite training loss at step '+(baseStep+step));
  if(step%evalEvery===0||step===1){
   const val=await evaluate(model,valid.length?valid:train,ctx,Math.min(size,2),Math.max(1,Number(process.env.CRACKEN_EVAL_BATCHES)||8));
   console.log('STEP',baseStep+step,'train_loss',lossValue.toFixed(4),'validation_loss',val.toFixed(4));
  }
  if(step%saveEvery===0||step===steps)await save(step);
 }
 model.dispose();opt.dispose();console.log('TRAINING COMPLETE');
}
main().catch(e=>{console.error('TRAINING FAILED:',e);process.exit(1);});
