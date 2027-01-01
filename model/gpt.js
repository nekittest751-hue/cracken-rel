'use strict';
const tf=require('@tensorflow/tfjs');

function layerNorm(x,scale,bias){const m=x.mean(-1,true),v=x.sub(m).square().mean(-1,true);return x.sub(m).div(v.add(1e-5).sqrt()).mul(scale).add(bias);}
// Flatten leading dimensions before multiplying by a 2D parameter matrix.
// This avoids tfjs BatchMatMul gradient broadcasting mismatches.
function linear(x,w,outDim){
 const shape=x.shape,flat=tf.reshape(x,[-1,shape[shape.length-1]]);
 const y=tf.matMul(flat,w);
 return tf.reshape(y,shape.slice(0,-1).concat([outDim]));
}
class GPT{
 constructor(config={}){
  this.config={vocabSize:config.vocabSize||300,context:config.context||96,dim:config.dim||96,heads:config.heads||4,layers:config.layers||2,ff:config.ff||192};
  const c=this.config,d=c.dim;
  if(d%c.heads!==0)throw new Error('dim must be divisible by heads');
  this.vars={};
  const add=(name,shape,sd)=>{this.vars[name]=tf.variable(tf.randomNormal(shape,0,sd||0.02,'float32'));};
  add('tokenEmbedding',[c.vocabSize,d]);add('positionEmbedding',[c.context,d]);
  for(let i=0;i<c.layers;i++){
   const p='b'+i+'_';
   for(const n of ['q','k','v','o'])add(p+n,[d,d],1/Math.sqrt(d));
   add(p+'ff1',[d,c.ff],1/Math.sqrt(d));add(p+'ff2',[c.ff,d],1/Math.sqrt(c.ff));
   this.vars[p+'n1s']=tf.variable(tf.ones([d]));this.vars[p+'n1b']=tf.variable(tf.zeros([d]));
   this.vars[p+'n2s']=tf.variable(tf.ones([d]));this.vars[p+'n2b']=tf.variable(tf.zeros([d]));
  }
  this.vars.finalS=tf.variable(tf.ones([d]));this.vars.finalB=tf.variable(tf.zeros([d]));
  add('head',[d,c.vocabSize],1/Math.sqrt(d));this.vars.headB=tf.variable(tf.zeros([c.vocabSize]));
 }
 forward(ids){
  const c=this.config,T=ids.shape[1],d=c.dim;
  if(T>c.context)throw new Error('Input sequence exceeds model context');
  return tf.tidy(()=>{
   const tokenIds=ids.toInt(),positions=tf.range(0,T,1,'int32');
   let x=tf.gather(this.vars.tokenEmbedding,tokenIds).add(tf.gather(this.vars.positionEmbedding,positions).expandDims(0));
   for(let i=0;i<c.layers;i++){
    const p='b'+i+'_',n=layerNorm(x,this.vars[p+'n1s'],this.vars[p+'n1b']);
    const split=z=>tf.transpose(tf.reshape(linear(n,this.vars[p+z],d),[-1,T,c.heads,d/c.heads]),[0,2,1,3]);
    const q=split('q'),k=split('k'),v=split('v');
    let scores=tf.matMul(q,k,false,true).div(Math.sqrt(d/c.heads));
    const mask=tf.linalg.bandPart(tf.ones([T,T]),-1,0).reshape([1,1,T,T]).tile([ids.shape[0],c.heads,1,1]);
    scores=tf.where(mask.greater(0),scores,tf.fill(scores.shape,-1e9));
    const a=tf.matMul(tf.softmax(scores,-1),v);
    const merged=tf.reshape(tf.transpose(a,[0,2,1,3]),[-1,T,d]);
    x=x.add(linear(merged,this.vars[p+'o'],d));
    const n2=layerNorm(x,this.vars[p+'n2s'],this.vars[p+'n2b']);
    const h=linear(n2,this.vars[p+'ff1'],c.ff).relu();
    x=x.add(linear(h,this.vars[p+'ff2'],d));
   }
   x=layerNorm(x,this.vars.finalS,this.vars.finalB);
   return linear(x,this.vars.head,c.vocabSize).add(this.vars.headB);
  });
 }
 loss(input,target){
  return tf.tidy(()=>{
   const logits=this.forward(input),flat=tf.reshape(logits,[-1,this.config.vocabSize]);
   const labels=tf.reshape(target,[-1]).toInt(),mask=labels.greater(0).toFloat();
   const one=tf.oneHot(labels,this.config.vocabSize);
   const tokenLoss=tf.neg(tf.sum(tf.logSoftmax(flat).mul(one),-1));
   return tf.sum(tokenLoss.mul(mask)).div(tf.maximum(tf.sum(mask),1));
  });
 }
 export(){const out={config:this.config,weights:{}};for(const [k,v] of Object.entries(this.vars))out.weights[k]=Array.from(v.dataSync());return out;}
 import(data){
  if(!data||!data.weights)throw new Error('Checkpoint has no weights');
  for(const [name,variable] of Object.entries(this.vars)){
   const values=data.weights[name];
   if(!Array.isArray(values)||values.length!==variable.size)throw new Error('Invalid or missing checkpoint tensor: '+name);
   const tensor=tf.tensor(values,variable.shape,'float32');
   try{variable.assign(tensor);}finally{tensor.dispose();}
  }
 }
 dispose(){Object.values(this.vars).forEach(v=>v.dispose());}
}
module.exports={GPT};
