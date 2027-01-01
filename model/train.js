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
 for(const f of fs.readdirSync(DATA).filter(x=>x.endsWith('.json')).sort()){
  const d=JSON.parse(fs.readFileSync(path.join(DATA,f),'utf8')),rows=Array.isArray(d)?d:(d.items||[]);
  for(const r of rows)if(r&&typeof r.q==='string'&&typeof r.a==='string'&&r.q.trim()&&r.a.trim())out.push('Пользователь: '+r.q.trim()+'\nCracken: '+r.a.trim()+'\n');
 }
 for(const [lang,pack] of Object.entries(skills.packs))for(const x of pack.instructions||[])out.push('Пользователь: Объясни '+lang+' '+x.topic+'.\nCracken: '+x.instruction+' Пример: '+x.example+'\n');
 for(let n=0;n<6;n++)for(const [q,a] of CHAT)out.push('Пользователь: '+q+'\nCracken: '+a+'\n');
 return out;
}
function shuffle(a){const b=a.slice();for(let i=b.length-1;i>0;i--){const j=Math.floor(Math.random()*(i+1));[b[i],b[j]]=[b[j],b[i]];}return b;}
function sample(rows,ctx){const r=rows[Math.floor(Math.random()*rows.length)],start=Math.floor(Math.random()*Math.max(1,r.length-ctx));const x=r.slice(start,start+ctx),y=r.slice(start+1,start+ctx+1);while(x.length<ctx)x.push(0);while(y.length<ctx)y.push(0);return [x,y];}
async function main(){
 await tf.setBackend('cpu');await tf.ready();
 const data=corpus();if(data.length<100)throw Error('Недостаточно обучающих примеров: '+data.length);
 const resume=process.env.CRACKEN_RESUME==='1'&&fs.existsSync(WEIGHTS)&&fs.existsSync(TOK);
 let tokenizer,previous=null;
 if(resume){tokenizer=Tokenizer.load(TOK);previous=JSON.parse(fs.readFileSync(WEIGHTS,'utf8'));console.log('Resume checkpoint',previous.step||0);}
 else{tokenizer=Tokenizer.train(data,Number(process.env.CRACKEN_VOCAB)||4096);tokenizer.save(TOK);}
 const seq=shuffle(data.map(s=>tokenizer.encode(s,{bos:true,eos:true})).filter(s=>s.length>3));
 const ctx=previous?.config?.context||Number(process.env.CRACKEN_CONTEXT)||96;
 const config=previous?.config||{vocabSize:tokenizer.vocabSize,context:ctx,dim:128,heads:4,layers:4,ff:384};
 if(config.vocabSize!==tokenizer.vocabSize)throw Error('Tokenizer and checkpoint vocab mismatch; disable CRACKEN_RESUME.');
 const cut=Math.max(1,Math.floor(seq.length*.95)),train=seq.slice(0,cut),valid=seq.slice(cut);
 const model=new GPT(config);if(previous)model.import(previous);
 const opt=tf.train.adam(Number(process.env.CRACKEN_LR)||0.0002),batch=Number(process.env.CRACKEN_BATCH)||4,steps=Number(process.env.CRACKEN_STEPS)||1200,baseStep=previous?.step||0;
 console.log('Cracken training',JSON.stringify(config),'examples',train.length,'validation',valid.length,'steps',steps);
 function save(step){const p=model.export();p.version=3;p.step=baseStep+step;p.tokenizer='bpe';const tmp=WEIGHTS+'.tmp';fs.writeFileSync(tmp,JSON.stringify(p));fs.renameSync(tmp,WEIGHTS);console.log('CHECKPOINT',step,'saved');}
 for(let step=1;step<=steps;step++){
  const xs=[],ys=[];for(let b=0;b<batch;b++){const [x,y]=sample(train,ctx);xs.push(x);ys.push(y);}
  const x=tf.tensor2d(xs,[batch,ctx],'int32'),y=tf.tensor2d(ys,[batch,ctx],'int32');
  const loss=opt.minimize(()=>model.loss(x,y),true),trainLoss=loss?loss.dataSync()[0]:NaN;x.dispose();y.dispose();if(loss)loss.dispose();
  if(step%50===0){const [vx,vy]=sample(valid.length?valid:train,ctx);const val=tf.tidy(()=>{const a=tf.tensor2d([vx],[1,ctx],'int32'),b=tf.tensor2d([vy],[1,ctx],'int32');return model.loss(a,b).dataSync()[0];});console.log('STEP',(baseStep+step)+' (+'+step+'/'+steps+')','train_loss',trainLoss.toFixed(4),'validation_loss',val.toFixed(4));}
  if(step%100===0||step===steps)save(step);
 }
 model.dispose();opt.dispose();console.log('TRAINING COMPLETE');
}
main().catch(e=>{console.error('TRAINING FAILED:',e);process.exit(1);});
