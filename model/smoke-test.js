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
 if(!tokenizer.tokens.includes('П'))throw new Error('BPE lost uppercase characters');
 await tf.setBackend('cpu');await tf.ready();
 const model=new GPT({vocabSize:tokenizer.vocabSize,context:8,dim:16,heads:4,layers:1,ff:32});
 const input=tf.tensor2d([[1,4,5,0,0,0,0,0]],[1,8],'int32');
 const target=tf.tensor2d([[4,5,2,0,0,0,0,0]],[1,8],'int32');
 const value=model.loss(input,target).dataSync()[0];
 if(!Number.isFinite(value))throw new Error('GPT loss is not finite');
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
