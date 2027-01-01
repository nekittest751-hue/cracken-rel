'use strict';
const fs=require('node:fs');
const RESERVED=['<pad>','<bos>','<eos>','<unk>'];
class Tokenizer{
 constructor(chars=[]){this.chars=[...new Set(chars)].filter(x=>!RESERVED.includes(x));this.tokens=[...RESERVED,...this.chars];this.map=new Map(this.tokens.map((x,i)=>[x,i]));}
 static fromTexts(texts){return new Tokenizer([...new Set(texts.join('').split(''))]);}
 encode(text,{bos=false,eos=false}={}){const ids=[...(bos?[1]:[])];for(const c of String(text))ids.push(this.map.get(c)??3);if(eos)ids.push(2);return ids;}
 decode(ids){return ids.map(i=>this.tokens[i]&&i>3?this.tokens[i]:'').join('');}
 save(file){fs.writeFileSync(file,JSON.stringify({version:1,tokens:this.tokens},null,2));}
 static load(file){const x=JSON.parse(fs.readFileSync(file,'utf8'));return new Tokenizer(x.tokens.slice(4));}
 get vocabSize(){return this.tokens.length;}
}
module.exports={Tokenizer};
