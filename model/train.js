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
  const parsed=JSON.parse(fs.readFileSync(path.join(DATA,file),'utf8'));
  const rows=Array.isArray(parsed)?parsed:(parsed.items||[]);
  for(const r of rows)if(r.q&&r.a)lines.push('Пользователь: '+r.q+'\nCracken: '+r.a+'\n');
 }
 for(const [language,pack] of Object.entries(codeSkills.packs))for(const item of pack.instructions||[])
  lines.push('Пользователь: Объясни '+language+' '+item.topic+'.\nCracken: '+item.instruction+' Пример: '+item.example+'\n');
 return lines;
}
async function main(){
 await tf.setBackend('cpu');await tf.ready();
 const corpus=readCorpus();if(corpus.length<100)throw Error('Недостаточно обучающих примеров');
 const vocab=Number(process.env.CRACKEN_VOCAB)||4096;
 console.log('Training BPE tokenizer; examples:',corpus.length,'vocab target:',vocab);
 const tokenizer=Tokenizer.train(corpus,vocab);
 const sequences=corpus.map(t=>tokenizer.encode(t,{bos:true,eos:true})).filter(x=>x.length>3);
 const all=sequences.flat();
 const context=Number(process.env.CRACKEN_CONTEXT)||96;
 const config={vocabSize:tokenizer.vocabSize,context,dim:128,heads:4,layers:4,ff:384};
 const model=new GPT(config),optimizer=tf.train.adam(Number(process.env.CRACKEN_LR)||0.0003);
 const batch=Number(process.env.CRACKEN_BATCH)||8,steps=Number(process.env.CRACKEN_STEPS)||1000;
 const split=Math.max(1,Math.floor(sequences.length*.95)),trainSeq=sequences.slice(0,split),validSeq=sequences.slice(split);
 const sample=rows=>{const row=rows[Math.floor(Math.random()*rows.length)];const start=Math.floor(Math.random()*Math.max(1,row.length-context-1));const x=row.slice(start,start+context);while(x.length<context)x.push(0);const y=row.slice(start+1,start+context+1);while(y.length<context)y.push(0);return [x,y];};
 console.log('Cracken 1.0 BPE GPT',JSON.stringify(config),'sequences:',sequences.length,'tokens:',all.length,'steps:',steps);
 tokenizer.save(path.join(__dirname,'tokenizer.json'));
 for(let step=1;step<=steps;step++){
  const xs=[],ys=[];for(let b=0;b<batch;b++){const [x,y]=sample(trainSeq);xs.push(x);ys.push(y);}
  const input=tf.tensor2d(xs,[batch,context],'int32'),target=tf.tensor2d(ys,[batch,context],'int32');
  const loss=optimizer.minimize(()=>model.loss(input,target),true);input.dispose();target.dispose();if(loss)loss.dispose();
  if(step%100===0){
   const [vx,vy]=sample(validSeq.length?validSeq:trainSeq);
   const value=tf.tidy(()=>{const a=tf.tensor2d([vx],[1,context],'int32'),b=tf.tensor2d([vy],[1,context],'int32');return model.loss(a,b).dataSync()[0];});
   console.log('step',step,'validation_loss',value.toFixed(4));
  }
  if(step%250===0||step===steps){
   const payload=model.export();payload.version=2;payload.tokenizer='bpe';
   const tmp=OUT+'.tmp';fs.writeFileSync(tmp,JSON.stringify(payload));fs.renameSync(tmp,OUT);
   console.log('Checkpoint saved',step,'parameters',Object.values(payload.weights).reduce((n,a)=>n+a.length,0));
  }
 }
 model.dispose();optimizer.dispose();
 console.log('Training complete.');
}
main().catch(e=>{console.error(e);process.exit(1);});
