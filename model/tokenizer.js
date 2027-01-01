'use strict';
const fs=require('node:fs');
const RESERVED=['<pad>','<bos>','<eos>','<unk>'];
const WORD_RE=/\s+|[\p{L}\p{N}_]+|[^\s]/gu;
class Tokenizer{
 constructor(tokens=RESERVED,merges=[]){this.tokens=[...RESERVED,...tokens.filter(x=>!RESERVED.includes(x))];this.merges=merges;this.map=new Map(this.tokens.map((x,i)=>[x,i]));}
 static train(texts,limit=4096){
  const freq=new Map();
  for(const text of texts)for(const p of String(text).match(WORD_RE)||[])freq.set(p,(freq.get(p)||0)+1);
  const words=[...freq].map(([word,count])=>({parts:Array.from(word),count}));
  const vocab=new Set(words.flatMap(w=>w.parts)),merges=[];
  const rounds=Math.min(Math.max(0,limit-RESERVED.length-vocab.size),1200);
  for(let n=0;n<rounds;n++){
   const counts=new Map();
   for(const w of words)for(let i=0;i<w.parts.length-1;i++){const k=w.parts[i]+'\u0000'+w.parts[i+1];counts.set(k,(counts.get(k)||0)+w.count);}
   let best=null,max=1;for(const [k,v] of counts)if(v>max){best=k;max=v;}
   if(!best)break;
   const [a,b]=best.split('\u0000'),joined=a+b;merges.push([a,b]);vocab.add(joined);
   for(const w of words){const out=[];for(let i=0;i<w.parts.length;i++){if(i+1<w.parts.length&&w.parts[i]===a&&w.parts[i+1]===b){out.push(joined);i++;}else out.push(w.parts[i]);}w.parts=out;}
  }
  return new Tokenizer([...vocab],merges);
 }
 encode(text,opts={}){const ids=opts.bos?[1]:[];for(const p of String(text).match(WORD_RE)||[]){let parts=Array.from(p);for(const [a,b] of this.merges){const out=[];for(let i=0;i<parts.length;i++){if(i+1<parts.length&&parts[i]===a&&parts[i+1]===b){out.push(a+b);i++;}else out.push(parts[i]);}parts=out;}for(const x of parts)ids.push(this.map.get(x)??3);}if(opts.eos)ids.push(2);return ids;}
 decode(ids){return ids.map(i=>i>3?(this.tokens[i]||''):'').join('');}
 save(file){fs.writeFileSync(file,JSON.stringify({version:3,type:'bpe',tokens:this.tokens,merges:this.merges}));}
 static load(file){const x=JSON.parse(fs.readFileSync(file,'utf8'));if(!Array.isArray(x.tokens)||!Array.isArray(x.merges))throw Error('Invalid BPE tokenizer');return new Tokenizer(x.tokens.slice(4),x.merges);}
 get vocabSize(){return this.tokens.length;}
}
module.exports={Tokenizer};
