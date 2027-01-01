'use strict';
const fs=require('node:fs'),path=require('node:path');
const tf=require('@tensorflow/tfjs');
const {Tokenizer}=require('./tokenizer');
const {GPT}=require('./gpt');
const DIR=__dirname,WEIGHTS=path.join(DIR,'weights.json'),TOK=path.join(DIR,'tokenizer.json');
let instance=null;
async function load(){
 if(instance)return instance;
 if(!fs.existsSync(WEIGHTS)||!fs.existsSync(TOK))return null;
 await tf.setBackend('cpu');await tf.ready();
 const tokenizer=Tokenizer.load(TOK),payload=JSON.parse(fs.readFileSync(WEIGHTS,'utf8'));
 const model=new GPT(payload.config);model.import(payload);
 instance={tokenizer,model};return instance;
}
function makeContext(prompt,history,contextSize){
 const context=(Array.isArray(history)?history:[]).filter(x=>x&&['user','assistant'].includes(x.role)).slice(-8).map(x=>(x.role==='user'?'Пользователь: ':'Cracken: ')+String(x.content||'')).join('\n')+'\nПользователь: '+prompt+'\nCracken:';
 return context;
}
function choose(next,temperature,topK){
 const ranked=Array.from(next,(v,id)=>({id,score:v/temperature})).sort((a,b)=>b.score-a.score).slice(0,topK);
 const maxScore=ranked[0].score,probs=ranked.map(x=>Math.exp(x.score-maxScore)),sum=probs.reduce((a,b)=>a+b,0);
 let pick=Math.random()*sum,chosen=ranked[ranked.length-1].id;
 for(let j=0;j<ranked.length;j++){pick-=probs[j];if(pick<=0){chosen=ranked[j].id;break;}}
 return chosen;
}
function nextToken(model,ids){
 const padded=ids.slice(-model.config.context),input=tf.tensor2d([padded],[1,padded.length],'int32');
 try{return tf.tidy(()=>{const logits=model.forward(input);return logits.slice([0,padded.length-1,0],[1,1,model.config.vocabSize]).reshape([model.config.vocabSize]).dataSync();});}
 finally{input.dispose();}
}
async function generate(prompt,history=[],options={}){
 const state=await load();if(!state)return null;
 const {tokenizer,model}=state,ids=tokenizer.encode(makeContext(prompt,history,model.config.context)).slice(-model.config.context),out=[];
 const max=options.maxTokens||180,temp=options.temperature||0.85,topK=options.topK||24;
 for(let i=0;i<max;i++){
  const chosen=choose(nextToken(model,ids),temp,topK);
  if(chosen===2)break;
  ids.push(chosen);out.push(chosen);
 }
 return tokenizer.decode(out).trim();
}
async function* generateStream(prompt,history=[],options={}){
 const state=await load();if(!state)return;
 const {tokenizer,model}=state,ids=tokenizer.encode(makeContext(prompt,history,model.config.context)).slice(-model.config.context);
 const max=options.maxTokens||180,temp=options.temperature||0.85,topK=options.topK||24;
 for(let i=0;i<max;i++){
  const chosen=choose(nextToken(model,ids),temp,topK);
  if(chosen===2)break;
  ids.push(chosen);
  const piece=tokenizer.decode([chosen]);
  if(piece)yield piece;
  // Give Node.js and the HTTP response a chance to flush each generated token.
  await new Promise(resolve=>setImmediate(resolve));
 }
}
module.exports={load,generate,generateStream};
