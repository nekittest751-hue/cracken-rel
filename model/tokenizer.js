'use strict';
const fs=require('node:fs');
const RESERVED=['<pad>','<bos>','<eos>','<unk>'];
const WORD_RE=/\\s+|[\\p{L}\\p{N}_]+|[^\\s]/gu;
class Tokenizer{
 constructor(tokens=RESERVED,merges=[]){
  this.tokens=[...RESERVED,...tokens.filter(x=>!RESERVED.includes(x))];
  this.merges=merges;
  this.map=new Map(this.tokens.map((x,i)=>[x,i]));
  this.mergeRank=new Map(merges.map((p,i)=>[p[0]+'\u0000'+p[1],i]));
 }
 static train(texts,limit=4096){
  const freq=new Map();
  for(const text of texts)for(const word of String(text).toLowerCase().match(WORD_RE)||[])freq.set(word,(freq.get(word)||0)+1);
  let words=[...freq].map(([word,count])=>({parts:Array.from(word),count}));
  const vocab=new Set(words.flatMap(w=>w.parts));
  const merges=[];
  const maxMerges=Math.max(0,limit-RESERVED.length-vocab.size);
  for(let step=0;step<maxMerges;step++){
   const pairs=new Map();
   for(const w of words)for(let i=0;i<w.parts.length-1;i++){
    const key=w.parts[i]+'\u0000'+w.parts[i+1];pairs.set(key,(pairs.get(key)||0)+w.count);
   }
   let best=null,bestCount=1;
   for(const [key,count] of pairs)if(count>bestCount){best=key;bestCount=count;}
   if(!best)break;
   const [a,b]=best.split('\u0000'),merged=a+b;
   merges.push([a,b]);vocab.add(merged);
   for(const w of words){const next=[];for(let i=0;i<w.parts.length;i++){if(i<w.parts.length-1&&w.parts[i]===a&&w.parts[i+1]===b){next.push(merged);i++;}else next.push(w.parts[i]);}w.parts=next;}
  }
  return new Tokenizer([...vocab],merges);
 }
 encode(text,{bos=false,eos=false}={}){
  const ids=bos?[1]:[];
  for(const word of String(text).toLowerCase().match(WORD_RE)||[]){
   let parts=Array.from(word);
   for(const [a,b] of this.merges){const next=[];for(let i=0;i<parts.length;i++){if(i<parts.length-1&&parts[i]===a&&parts[i+1]===b){next.push(a+b);i++;}else next.push(parts[i]);}parts=next;}
   for(const p of parts)ids.push(this.map.get(p)??3);
  }
  if(eos)ids.push(2);return ids;
 }
 decode(ids){return ids.map(i=>i>3?(this.tokens[i]||''): '').join('');}
 save(file){fs.writeFileSync(file,JSON.stringify({version:2,type:'bpe',tokens:this.tokens,merges:this.merges}));}
 static load(file){const x=JSON.parse(fs.readFileSync(file,'utf8'));return new Tokenizer(x.tokens.slice(4),x.merges||[]);}
 get vocabSize(){return this.tokens.length;}
}
module.exports={Tokenizer};
