const assert=require('node:assert/strict'),vm=require('node:vm'),fs=require('node:fs'),path=require('node:path');
class Element{
 constructor(tag='div'){this.tag=tag;this.children=[];this.textContent='';this.hidden=true;this.disabled=false;this.value='30';this.checked=false;this.attrs={};this.listeners={};this.classList={add(){},remove(){}};}
 addEventListener(t,f){this.listeners[t]=f;}
 append(...items){this.children.push(...items);}
 replaceChildren(...items){this.children=[...items];}
 setAttribute(k,v){this.attrs[k]=v;}
 async click(){return this.listeners.click?.({});}
}
const finding={id:1,class:'colored_background',rule:'SI 1.2',title:'Colored background',message:'Use a plain background.',evidence:'Detected plot region.',confidence:.6,box:[20,30,200,120],rule_url:'https://www.ibcs.com/standards/page/3/#:~:text=SI%201.2'};
const response={width:900,height:480,findings:[finding],detections:[{}],text_regions:13,summary:'1 potential issue to review',warnings:['Review suggestions.']};
async function setup({url='https://example.com/dashboard',stored={},fail=false}={}){
 const elements=new Map(),calls={capture:0,analyse:0,opened:0,closed:0};
 const get=s=>{if(!elements.has(s))elements.set(s,new Element());return elements.get(s);};
 const chrome={tabs:{query:async()=>[{url,windowId:7}],captureVisibleTab:async()=>{calls.capture++;return 'data:image/png;base64,ABC';},create:()=>{calls.opened++;throw Error('Must never open a checker tab');}},storage:{session:{get:async key=>({[key]:stored[key]}),set:async obj=>Object.assign(stored,obj)}}};
 const document={querySelector:get,querySelectorAll:()=>get('#results').children,createElement:t=>new Element(t),createElementNS:(_,t)=>new Element(t)};
 const fetch=async(u,options)=>{if(u.endsWith('/health'))return{ok:true,json:async()=>({mode:'local',detector_configured:true})};calls.analyse++;const body=JSON.parse(options.body);assert.equal(body.image,'data:image/png;base64,ABC');assert.equal(body.confidence,.3);return{ok:!fail,json:async()=>fail?{error:'Detector unavailable'}:response};};
 vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../extension/panel.js'),'utf8'),{chrome,document,fetch,AbortSignal,Date,URL,window:{close:()=>calls.closed++}});
 await new Promise(setImmediate);return{get,calls,stored};
}
(async()=>{
 let t=await setup();assert.equal(t.calls.capture,0,'No capture before consent');assert.equal(t.calls.analyse,0,'No analysis before consent');await t.get('#capture').click();assert.equal(t.calls.capture,1);assert.equal(t.calls.analyse,1,'Approval automatically captures and analyses');assert.equal(t.get('#preview').hidden,false);assert.equal(t.calls.opened,0);assert.equal(t.calls.closed,0);assert.equal(t.get('#feedback').hidden,false);assert.equal(t.get('#results').children.length,1);assert.equal(t.get('#overlay').children.length,2);assert.match(t.get('#summary').textContent,/1 potential/);assert.equal(t.get('#analyse').disabled,false);assert.equal(t.get('#imageDetails').open,false);await t.get('#results').children[0].click();assert.equal(t.get('#imageDetails').open,true);assert.equal(t.get('#overlay').children[0].attrs.fill,'#f4770b22');
 const restored=await setup({stored:t.stored});assert.equal(restored.get('#feedback').hidden,false);assert.equal(restored.calls.analyse,0,'Reopening restores results without resending');
 t=await setup({url:'chrome://settings'});await t.get('#capture').click();assert.equal(t.calls.capture,0);assert.match(t.get('#error').textContent,/ordinary dashboard/);
 t=await setup({fail:true});await t.get('#capture').click();await t.get('#analyse').click();assert.equal(t.get('#feedback').hidden,true);assert.equal(t.get('#analyse').disabled,false);assert.match(t.get('#error').textContent,/Detector unavailable/);
 t=await setup({stored:{ibcsPopup:{image:'old',result:response,created:0}}});assert.equal(t.get('#feedback').hidden,true);
 const manifest=JSON.parse(fs.readFileSync(path.join(__dirname,'../extension/manifest.json')));assert.equal(manifest.action.default_popup,'panel.html');assert.ok(!fs.existsSync(path.join(__dirname,'../extension/review.html')));
 console.log('Popup checks passed: inline analysis, no checker tab, overlays, restore, restricted pages, errors, expiration.');
})();
