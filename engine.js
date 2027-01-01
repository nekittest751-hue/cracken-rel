'use strict';

/*
 * Cracken conversational engine.
 * This is a lightweight JS language engine, not a neural LLM.
 * The "Secret Agent" layer validates each emitted chunk against the
 * prepared answer and formatting rules before it is sent to the client.
 */
const codeSkills = require('./code-skills');
const STOP = new Set('и в во на не что это как а но или для по с со к от до из за ли же бы ты вы мы они он она оно я мне меня тебе ваш наш'.split(' '));
const DAILY = [
  [/^(привет|приветик|здарова|здравствуй|хай|йо|hello|hi)\b/i, ['Привет! Как ты? Что сегодня интересного происходит?', 'О, привет! Чем займёмся?']],
  [/^(доброе утро|с добрым утром)\b/i, ['Доброе утро! Надеюсь, день начнётся спокойно и удачно. Что у тебя сегодня по планам?']],
  [/^(добрый вечер|вечер добрый)\b/i, ['Добрый вечер! Как проходит день?']],
  [/^(спокойной ночи|доброй ночи)\b/i, ['Спокойной ночи. Пусть получится хорошо отдохнуть и отключиться от дневной суеты.']],
  [/^(как дела|как ты|как оно|чё как|что нового)\??$/i, ['Я на связи и готов включиться в разговор. А у тебя как дела?', 'Всё готово к разговору. Что у тебя нового?']],
  [/^(норм|нормально|хорошо|отлично|круто|супер)[!. ]*$/i, ['Вот и отлично. Есть что-нибудь интересное на сегодня?', 'Хорошо! Что дальше делаем?']],
  [/^(плохо|не очень|грустно|устал|устала)[!. ]*$/i, ['Понимаю. Не буду закидывать тебя дежурными советами. Хочешь рассказать, что случилось, или лучше отвлечёмся на что-нибудь?']],
  [/^(ахах|ахаха|хаха|лол|кек)[!?. ]*$/i, ['Ахах, понял 😄 Что там дальше?', 'Хах, засчитано.']],
  [/^(спасибо|благодарю|пасиб|спс)[!. ]*$/i, ['Пожалуйста! Рад, что пригодилось.', 'Всегда пожалуйста.']],
  [/^(пока|до встречи|увидимся)[!. ]*$/i, ['Давай, до встречи!']],
  [/^(ты тут|есть кто|ау)[?!. ]*$/i, ['Да, я здесь. Слушаю.']],
  [/^(мне скучно|скучно)[!. ]*$/i, ['Тогда давай найдём занятие. Можем придумать странную идею, обсудить игру или устроить маленький мозговой штурм.']],
  [/^(я не знаю|не знаю)[!. ]*$/i, ['Бывает. Можем спокойно перебрать варианты — не обязательно сразу знать ответ.']],
  [/^(поздравь|поздравляю себя)/i, ['Ура! Это отличный повод отметить момент. Поздравляю!']],
  [/^(что делаешь|чем занят)[?!. ]*$/i, ['Сейчас читаю твоё сообщение и готов помочь или просто поболтать.']],
  [/^(расскажи шутку|анекдот)[?!. ]*$/i, ['Программист заходит в магазин: «Мне пакет нужен». Продавец: «Пакет платный». Программист: «Тогда верните мне null».']]
];
const INTENTS = [
  [/\b(кто ты|что ты такое|представься)\b/i,'identity'],
  [/\b(что такое|объясни|расскажи про)\b/i,'explain'],
  [/\b(как|каким образом|способ)\b/i,'how'],
  [/\b(почему|зачем|из-за чего)\b/i,'why'],
  [/\b(сравни|разница между)\b/i,'compare'],
  [/\b(придумай|сгенерируй|напиши|составь)\b/i,'create']
];
function words(s){return (String(s).toLowerCase().match(/[а-яёa-z0-9_+-]{2,}/g)||[]).filter(x=>!STOP.has(x));}
function titleFor(s){const w=String(s).trim().replace(/\s+/g,' ');return w.length>38?w.slice(0,35)+'…':w||'Новый чат';}
function pick(list,seed){let n=0;for(let i=0;i<seed.length;i++)n=(n*31+seed.charCodeAt(i))>>>0;return list[n%list.length];}
function plan(prompt,history=[]){
 const p=String(prompt).trim(), lower=p.toLowerCase(), tokens=words(p);
 let intent='daily';for(const [re,name] of INTENTS){if(re.test(lower)){intent=name;break;}}
 if(/\b(код|javascript|python|html|css|функци|массив|переменн|ошибк|сайт|приложени)\b/i.test(lower))intent='programming';
 const complexity=tokens.length>13||/подробно|пошагово|план|проект|проанализируй/i.test(lower);
 return {category:intent==='daily'?'everyday':intent,intent,complexity,topic:tokens.slice(0,7),steps:['Понять намерение и контекст','Учесть предыдущие реплики','Подготовить связный ответ','Проверить формулировку перед выводом']};
}
function retrieve(prompt,db=[]){
 const q=new Set(words(prompt));return db.map(row=>{const t=words((row.q||'')+' '+(row.a||''));let n=0;for(const w of t)if(q.has(w))n++;return {row,score:n/(Math.sqrt(q.size*t.length)||1)};}).filter(x=>x.score>.08).sort((a,b)=>b.score-a.score).slice(0,3).map(x=>x.row);
}
function conversational(prompt,history){
 const p=prompt.trim(),lower=p.toLowerCase();
 for(const [re,replies] of DAILY)if(re.test(p))return pick(replies,p);
 const prev=history.filter(x=>x&&x.role==='user').slice(-1)[0];
 if(/^(да|ага|угу|точно|именно|вот|ну да)[!. ]*$/i.test(p))return prev?'Понял. Продолжай — я учитываю предыдущую мысль.':'Понял. Что именно хочешь добавить?';
 if(/^(нет|неа|не)[!. ]*$/i.test(p))return 'Окей, значит я не так понял. Поправь меня — подстрою ответ под твою мысль.';
 if(/\b(мне кажется|я думаю|по-моему|я считаю)\b/i.test(lower))return 'Интересная мысль. Раскрой, почему ты так считаешь — разберём её без спешки.';
 if(/\b(устал|устала|тяжёлый день|сложный день)\b/i.test(lower))return 'Похоже, день выдался непростым. Можем просто поговорить или переключиться на что-то лёгкое.';
 if(/\b(не работает|сломалось|баг|ошибка)\b/i.test(lower))return 'Давай поймаем проблему. Что именно должно было произойти, что произошло вместо этого и где ты это запускаешь?';
 if(/\b(идея|придумать|проект)\b/i.test(lower))return 'Давай разовьём идею. Я бы начал с главного: какую проблему или желание должен закрывать проект? Потом подберём функции и сделаем план.';
 if(/\b(молодец|получилось|сделал|сработало|запустил)\b/i.test(lower))return 'Отлично, вот это уже результат! Что получилось в итоге?';
 if(/\b(помоги|можешь|сможешь)\b/i.test(lower))return 'Да, давай разберёмся. Опиши, какой результат хочешь получить — помогу довести до конкретного решения.';
 return '';
}
function compose(prompt,history,db){
 const p=plan(prompt,history),hits=retrieve(prompt,db),s=String(prompt).trim();
 if(!s)return {plan:p,text:'Напиши что-нибудь — начнём.'};
 const daily=conversational(s,history);if(daily)return {plan:p,text:daily};
 let text='';
 if(p.intent==='identity')text='Я Cracken — экспериментальная русскоязычная модель. Моя задача — не только отвечать на вопросы, но и нормально поддерживать разговор, помогать с идеями и разбирать задачи.';
 else if(p.intent==='explain'){const subject=s.replace(/^(что такое|объясни|расскажи про)\s*/i,'').replace(/[?!.]+$/,'').trim();text=subject?'Если коротко, «'+subject+'» — это тема, которую лучше разобрать через определение, принцип работы и простой пример. Давай начнём с сути: '+subject+' нужно рассматривать в контексте того, где и зачем это используется.':'Что именно объяснить?'}
 else if(p.intent==='how')text='Давай разложим задачу на понятные шаги. Сначала определим, какой результат нужен. Затем выберем подход, выполним его и проверим, что всё работает. Напиши, что именно хочешь сделать, и я составлю конкретный порядок действий.';
 else if(p.intent==='why')text='Тут важно понять не только сам факт, но и причины за ним. Обычно полезно разделить исходные условия, ключевые события и последствия. О чём именно спрашиваешь? Тогда разберём настоящие причины, а не будем гадать.';
 else if(p.intent==='compare')text='Сравним по делу: для чего подходит каждый вариант, в чём его преимущества, какие есть ограничения и насколько удобно им пользоваться. Какие именно варианты сравниваем?';
 else if(p.intent==='create')text='Давай сделаем. Я сначала определю цель и ограничения, потом соберу цельный вариант, а не набор случайных заготовок. Какой формат результата тебе нужен?';
 else if(p.intent==='programming'){
  const skills=codeSkills.search(s,6), language=codeSkills.detectLanguage(s);
  const primary=skills[0];
  const codeMatch=s.match(/\b(print\s*\(|console\.log\s*\(|System\.out\.println\s*\(|echo\s+)/i);
  if(codeMatch&&primary){
   text='Для '+(language||'выбранного языка')+' важно: '+primary.instruction+'\\n\\nПример:\\n'+primary.example+'\\n\\nЭто стартовый пример; если покажешь конкретную задачу, подберу реализацию под неё.';
  }else if(primary){
   text='Для этой задачи полезны такие правила '+(language||'языка программирования')+':\\n\\n'+skills.slice(0,4).map((x,i)=>(i+1)+'. '+x.instruction+'\\nПример: '+x.example).join('\\n\\n')+'\\n\\nТеперь можно перейти к конкретной реализации. Уточни, что программа должна делать.';
  }else{
   text='Давай разберём техническую часть по существу. Важны ожидаемое поведение, текущий результат и среда запуска. Пришли код или опиши задачу — предложу конкретное решение, учитывая уже сказанное.';
  }
 }
 else text='Я уловил тему: «'+s+'». Могу обсудить её, помочь с решением или вместе развить мысль. Сейчас мне не хватает одного кусочка контекста, чтобы не выдумывать детали: что для тебя здесь самое важное?';
 if(hits.length&&hits[0].a&&p.intent!=='daily'&&p.intent!=='programming')text=hits[0].a;
 return {plan:p,text,codeSkills:p.intent==='programming'?codeSkills.search(s,6):[]};
}
function generate(prompt,history=[],db=[]){const result=compose(prompt,history,db);return {...result,title:titleFor(prompt)};}
function validateToken(token,previous,remaining){
 if(typeof token!=='string'||!token.length)return false;
 if(/\u0000/.test(token))return false;
 if(remaining.slice(0,token.length)!==token)return false;
 if(previous&&previous.slice(-1)===' '&&token[0]===' ')return false;
 return true;
}
async function* stream(prompt,history=[],db=[]){
 const r=generate(prompt,history,db),full=r.text,parts=full.match(/\S+\s*/g)||[full];let emitted='';
 for(const candidate of parts){
  // Secret Agent: validate the exact next chunk before releasing it.
  if(!validateToken(candidate,emitted,full.slice(emitted.length)))continue;
  emitted+=candidate;
  yield {token:candidate,title:r.title,agent:{checked:true,stage:'token-validation'}};
 }
}
module.exports={generate,stream,plan,retrieve,titleFor,validateToken};
