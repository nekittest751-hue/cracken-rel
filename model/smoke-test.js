'use strict';
const fs=require('node:fs');
const path=require('node:path');
const tf=require('@tensorflow/tfjs');
const {Tokenizer}=require('./tokenizer');
const {GPT}=require('./gpt');

async function main(){
 const source='Привет, Cracken! Hello 2027.';
 const tokenizer=Tokenizer.train([source,'Привет, мир! Hello world.'],256);
 const decoded=tokenizer.decode(tokenizer.encode(source));
 if(decoded!==source)throw new Error('BPE round-trip failed: '+JSON.stringify(decoded));
 await tf.setBackend('cpu');await tf.ready();
 const model=new GPT({vocabSize:tokenizer.vocabSize,context:8,dim:16,heads:4,layers:1,ff:32});
 const input=tf.tensor2d([[1,4,5,0,0,0,0,0]],[1,8],'int32');
 const target=tf.tensor2d([[4,5,2,0,0,0,0,0]],[1,8],'int32');
 const optimizer=tf.train.adam(0.0002);
 const result=tf.variableGrads(()=>model.loss(input,target),Object.values(model.vars));
 const names=Object.keys(result.grads),original=names.map(n=>result.grads[n]);
 const norm=tf.tidy(()=>tf.sqrt(tf.addN(original.map(t=>t.square().sum()))).dataSync()[0]);
 const scale=Math.min(1,1.0/(norm+1e-6)),clipped=names.map(n=>tf.tidy(()=>result.grads[n].mul(scale))),grads={};
 names.forEach((name,i)=>grads[name]=clipped[i]);
 optimizer.applyGradients(grads);
 const value=result.value.dataSync()[0];
 if(!Number.isFinite(value))throw new Error('GPT loss is not finite');
 result.value.dispose();Object.values(result.grads).forEach(t=>t.dispose());clipped.forEach(t=>t.dispose());
 const state=await optimizer.getWeights();
 if(!state.length)throw new Error('Adam optimizer state was not created');
 const serialized=state.map(w=>({name:w.name,shape:w.tensor.shape,dtype:w.tensor.dtype,values:Array.from(w.tensor.dataSync())}));
 state.forEach(w=>w.tensor.dispose());
 const restored=tf.train.adam(0.0002),restore=serialized.map(w=>({name:w.name,tensor:tf.tensor(w.values,w.shape,w.dtype||'float32')}));
 await restored.setWeights(restore);restore.forEach(w=>w.tensor.dispose());
 restored.dispose();optimizer.dispose();
 input.dispose();target.dispose();model.dispose();
 const weights=path.join(__dirname,'weights.json');
 if(fs.existsSync(weights)){
  const payload=JSON.parse(fs.readFileSync(weights,'utf8'));
  if(!payload.config||!payload.weights||!payload.step)throw new Error('Checkpoint metadata is incomplete');
  console.log('Checkpoint found at step',payload.step);
 }else console.log('No trained checkpoint yet; model training is required during build.');
 console.log('SMOKE TEST PASSED; tokenizer round-trip and GPT loss are valid.');
}
main().catch(error=>{console.error(error);process.exit(1);});
