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
async function generate(prompt,history=[],options={}){
 const state=await load();if(!state)return null;
 const {tokenizer,model}=state,c=model.config.context;
 const context=history.filter(x=>x&&['user','assistant'].includes(x.role)).slice(-8).map(x=>(x.role==='user'?'Пользователь: ':'Cracken: ')+x.content).join('\n')+'\nПользователь: '+prompt+'\nCracken:';
 let ids=tokenizer.encode(context).slice(-c),out=[],max=options.maxTokens||180;
 for(let i=0;i<max;i++){
  const padded=ids.slice(-c),input=tf.tensor2d([padded],[1,padded.length],'int32');
  const next=tf.tidy(()=>{const logits=model.forward(input);return logits.slice([0,padded.length-1,0],[1,1,model.config.vocabSize]).reshape([model.config.vocabSize]).dataSync();});
  input.dispose();
  const temp=options.temperature||0.85,topK=options.topK||24;
  const ranked=Array.from(next,(v,id)=>({id,score:v/temp})).sort((a,b)=>b.score-a.score).slice(0,topK);
  const maxScore=ranked[0].score,probs=ranked.map(x=>Math.exp(x.score-maxScore)),sum=probs.reduce((a,b)=>a+b,0);
  let pick=Math.random()*sum,chosen=ranked[ranked.length-1].id;
  for(let j=0;j<ranked.length;j++){pick-=probs[j];if(pick<=0){chosen=ranked[j].id;break;}}
  if(chosen===2)break;ids.push(chosen);out.push(chosen);
 }
 return tokenizer.decode(out).trim();
}
module.exports={load,generate};
