'use strict';
const fs=require('node:fs'),path=require('node:path');
const tf=require('@tensorflow/tfjs');
const {Tokenizer}=require('./tokenizer');
const {GPT}=require('./gpt');
const codeSkills=require('../code-skills');
const ROOT=path.join(__dirname,'..'),DATA=path.join(ROOT,'data'),OUT=path.join(__dirname,'weights.json');
function readCorpus(){
 const lines=[];
 for(const file of fs.readdirSync(DATA).filter(x=>x.endsWith('.json'))){
  try{const parsed=JSON.parse(fs.readFileSync(path.join(DATA,file),'utf8'));const rows=Array.isArray(parsed)?parsed:(parsed.items||[]);
   for(const r of rows){if(r.q&&r.a)lines.push('Пользователь: '+r.q+'\nCracken: '+r.a+'\n\n');}
  }catch(e){console.warn('Пропущен',file,e.message);}
 }
 for(const [language,pack] of Object.entries(codeSkills.packs)){
  for(const item of pack.instructions){
   lines.push('Пользователь: Объясни '+language+' '+item.topic+'. '+item.keywords+'\\nCracken: '+item.instruction+' Пример: '+item.example+'\\n\\n');
  }
 }
 return lines;
}
async function main(){
 await tf.setBackend('cpu');await tf.ready();
 const corpus=readCorpus();if(!corpus.length)throw Error('Нет обучающих текстов в data/*.json');
 const tokenizer=Tokenizer.fromTexts(corpus),ids=corpus.flatMap(t=>tokenizer.encode(t,{eos:true}));
 const context=Number(process.env.CRACKEN_CONTEXT)||64;
 const config={vocabSize:tokenizer.vocabSize,context,dim:96,heads:4,layers:3,ff:192};
 const model=new GPT(config),optimizer=tf.train.adam(Number(process.env.CRACKEN_LR)||0.001);
 const batch=Number(process.env.CRACKEN_BATCH)||8,steps=Number(process.env.CRACKEN_STEPS)||1200;
 console.log('Cracken JS GPT training',JSON.stringify(config),'tokens:',ids.length,'steps:',steps);
 for(let step=1;step<=steps;step++){
  const xs=[],ys=[];
  for(let b=0;b<batch;b++){
   const start=Math.floor(Math.random()*(ids.length-context-1));
   xs.push(ids.slice(start,start+context));ys.push(ids.slice(start+1,start+context+1));
  }
  const input=tf.tensor2d(xs,[batch,context],'int32'),target=tf.tensor2d(ys,[batch,context],'int32');
  const result=optimizer.minimize(()=>model.loss(input,target),true);
  input.dispose();target.dispose();if(result)result.dispose();
  if(step%100===0){const probe=tf.tidy(()=>{const a=tf.tensor2d([ids.slice(0,context)],[1,context],'int32'),b=tf.tensor2d([ids.slice(1,context+1)],[1,context],'int32');return model.loss(a,b).dataSync()[0];});console.log('step',step,'loss',probe.toFixed(4));}
 }
 const payload=model.export();payload.version=1;tokenizer.save(path.join(__dirname,'tokenizer.json'));
 fs.writeFileSync(OUT,JSON.stringify(payload));
 console.log('Saved',OUT,'parameters',Object.values(payload.weights).reduce((n,a)=>n+a.length,0));
 model.dispose();optimizer.dispose();
}
main().catch(e=>{console.error(e);process.exit(1);});
