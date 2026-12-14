class DCLogic{constructor(p){this.props=p||{};this.state={};}setState(s){Object.assign(this.state,typeof s==='function'?s(this.state):s);}forceUpdate(){}}
window.addEventListener('DOMContentLoaded',()=>{
 const x=document.querySelector('x-dc'); const h=x.querySelector('helmet');
 if(h){[...h.children].forEach(c=>document.head.appendChild(c)); h.remove();}
 const sc=document.querySelector('script[data-dc-script]');
 const C=new Function('DCLogic',sc.textContent+';return Component;')(DCLogic);
 const vals=new C({}).renderVals();
 const get=(p,s)=>{p=p.trim(); if(p==='true')return true; if(p==='false')return false; if(/^-?\d/.test(p))return Number(p); return p.split('.').reduce((o,k)=>o==null?undefined:o[k],s);};
 const has=t=>t.indexOf('{{')>=0;
 const interp=(t,s)=>t.replace(/\{\{([^}]+)\}\}/g,(_,p)=>{const v=get(p,s);return v==null?'':String(v);});
 const bare=v=>v.replace(/[{}]/g,'');
 function walk(node,scope){
  for(const ch of [...node.childNodes]){
   if(ch.nodeType===3){ if(has(ch.textContent)) ch.textContent=interp(ch.textContent,scope); continue;}
   if(ch.nodeType!==1)continue;
   const tag=ch.tagName.toLowerCase();
   if(tag==='sc-for'){ const list=get(bare(ch.getAttribute('list')),scope)||[]; const as=ch.getAttribute('as'); const frag=document.createDocumentFragment();
     list.forEach((it,i)=>{ const w=document.createElement('div'); w.innerHTML=ch.innerHTML; const s=Object.assign(Object.create(scope),{[as]:it,$index:i}); walk(w,s); while(w.firstChild)frag.appendChild(w.firstChild);});
     ch.replaceWith(frag); continue;}
   if(tag==='sc-if'){ if(get(bare(ch.getAttribute('value')),scope)){walk(ch,scope); ch.replaceWith(...ch.childNodes);} else ch.remove(); continue;}
   for(const a of [...ch.attributes]){ if(has(a.value)){ if(/^on/.test(a.name)){ch.removeAttribute(a.name);continue;} ch.setAttribute(a.name,interp(a.value,scope)); } }
   walk(ch,scope);
  }
 }
 walk(x,vals); document.body.dataset.ready='1';
});
