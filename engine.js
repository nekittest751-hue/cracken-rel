'use strict';
const STOP=new Set('и в во на не что это как а но или для по с со к от до из за ли же бы ты вы мы они он она оно я мне меня тебе ваш наш'.split(' '));
const KB=[
[/\\b(привет|здравствуй|хай|hello|hi)\\b/i,'Привет! Я Cracken. Что хочешь разобрать?'],
[/\\b(кто ты|что ты такое|представься)\\b/i,'Я Cracken 1.0 — экспериментальная русскоязычная JS-модель. Я анализирую запрос, собираю план ответа и формирую текст из языковых шаблонов и базы знаний.'],
[/\\b(спасибо|благодарю|пасиб)\\b/i,'Пожалуйста! Если появится следующий вопрос — разберём его.'],
[/\\b(пока|до свидания)\\b/i,'До встречи!'],
[/\\b(что такое|объясни|расскажи про)\\b/i,'explain'],
[/\\b(как|каким образом|способ)\\b/i,'how'],
[/\\b(почему|зачем|из-за чего)\\b/i,'why'],
[/\\b(сравни|разница между)\\b/i,'compare'],
[/\\b(придумай|сгенерируй|напиши|составь)\\b/i,'create']
];
function words(s){return (s.toLowerCase().match(/[а-яёa-z0-9_+-]{2,}/g)||[]).filter(x=>!STOP.has(x));}
function titleFor(s){const w=s.trim().replace(/\s+/g,' ');return w.length>38?w.slice(0,35)+'…':w||'Новый чат';}
function plan(prompt,history=[]){
 const p=prompt.trim(), tokens=words(p), lower=p.toLowerCase();
 let intent='general';for(const [re,v] of KB){if(re.test(lower)){intent=typeof v==='string'?v:'general';break;}}
 if(/\\b(код|javascript|python|html|css|функци|массив|переменн|ошибк)\\b/i.test(lower))intent='programming';
 if(/\\b(сравни|разница)\\b/i.test(lower))intent='compare';
 const complexity=tokens.length>13||/подробно|пошагово|план|проект|почему именно|проанализируй/i.test(lower);
 return {intent,complexity,topic:tokens.slice(0,7),steps:['Определить, что именно спрашивает пользователь','Выделить ключевые понятия и ограничения','Собрать логичную структуру ответа','Сформулировать ответ и проверить связность']};
}
function retrieve(prompt,db=[]){
 const q=new Set(words(prompt));return db.map(row=>{const t=words((row.q||'')+' '+(row.a||''));let n=0;for(const w of t)if(q.has(w))n++;return {row,score:n/(Math.sqrt(q.size*t.length)||1)};}).filter(x=>x.score>.08).sort((a,b)=>b.score-a.score).slice(0,4).map(x=>x.row);
}
function explain(prompt){
 const subject=prompt.replace(/^(что такое|объясни|расскажи про)\\s*/i,'').replace(/[?!.]+$/,'').trim();
 return subject?subject[0].toUpperCase()+subject.slice(1)+' — это понятие, которое нужно рассматривать в контексте задачи. В общем случае полезно определить его назначение, основные свойства и то, как оно связано с другими элементами. Если приведёшь конкретный пример или область применения, объясню точнее.':'Уточни, какое именно понятие нужно объяснить.';
}
function compose(prompt,history,db){
 const p=plan(prompt,history), hits=retrieve(prompt,db);
 if(!prompt.trim())return {plan:p,text:'Напиши вопрос — я разберу его и подготовлю ответ.'};
 for(const [re,v] of KB){if(re.test(prompt)&&typeof v==='string')return {plan:p,text:v};}
 let text='';
 if(p.intent==='explain')text=explain(prompt);
 else if(p.intent==='how')text='Чтобы это сделать, удобно идти по шагам:\n\n1. Сначала уточни цель и ожидаемый результат.\n2. Подготовь необходимые данные или инструменты.\n3. Выполни основное действие небольшими проверяемыми этапами.\n4. Проверь результат и исправь то, что не совпадает с целью.\n\nЕсли укажешь конкретную задачу, я смогу дать точную инструкцию.';
 else if(p.intent==='why')text='Причину лучше разбирать через цепочку факторов: что произошло сначала, какие условия повлияли на ситуацию и какой механизм привёл к результату. Сам вопрос пока слишком общий — назови событие или явление, и я разберу причины по порядку.';
 else if(p.intent==='compare')text='Для корректного сравнения нужно смотреть на несколько критериев: назначение, сильные стороны, ограничения, стоимость ресурсов и удобство использования. Напиши, какие именно варианты сравнить, и я составлю предметное сравнение.';
 else if(p.intent==='create')text='Могу подготовить это. Чтобы результат был полезным, я сначала выделю цель, затем соберу структуру, после чего сформирую цельный вариант и проверю его на соответствие запросу.\n\nУточни формат или ограничения, если они важны.';
 else if(p.intent==='programming')text='Разберём техническую задачу. Важны три вещи: ожидаемое поведение, входные данные и среда, в которой это запускается. Пришли конкретный фрагмент или опиши результат, который нужен, — подготовлю решение с объяснением.';
 else text='Я понял запрос как: «'+prompt.trim()+'».\n\nЧтобы ответить содержательно, выделю главную задачу и важные условия. '+(p.complexity?'Здесь есть несколько аспектов, поэтому полезно разделить их и рассмотреть последовательно. ':'')+'Сейчас в моей локальной базе недостаточно точных сведений для уверенного конкретного ответа. Добавь контекст, пример или желаемый результат — это позволит дать более точный ответ.';
 if(hits.length){const best=hits[0];if(best.a&&best.a.length>text.length)text=best.a;}
 return {plan:p,text};
}
function generate(prompt,history=[],db=[]){const result=compose(prompt,history,db);return {...result,title:titleFor(prompt)};}
async function* stream(prompt,history=[],db=[]){const r=generate(prompt,history,db);const parts=r.text.match(/\\S+\\s*/g)||[r.text];for(const part of parts){yield {token:part,plan:r.plan,title:r.title};}}
module.exports={generate,stream,plan,retrieve,titleFor};
