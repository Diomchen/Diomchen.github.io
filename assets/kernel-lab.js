/* A deterministic teaching simulation, not a GPU implementation or timing model. */
(() => {
 'use strict';
 const K=[[1,0],[0,1],[1,1],[1,-1]],V=[[1,0],[0,2],[2,1],[1,3]],Q=[[1,0],[0,1],[1,1],[1,0]];
 const positionColors=['#9FC5E5','#B5C4E5','#ACCF9C','#F6C4A3'];
 const starts={decode:3,prefill:0,prefix:2},labels=['本轮输入','算写入地址','写 K/V','取回 K/V','算分数','归一化','汇总输出'],groups=[0,1,2,3,7,8,9];
 const fmt=x=>Number(x).toFixed(4),vec=a=>'['+a.join(', ')+']',sub=i=>'₀₁₂₃'[i];
 function model(mode='decode',query=3,relocate=false){
  const table=relocate?[1,4]:[3,0],start=starts[mode],positions=Array.from({length:4-start},(_,i)=>start+i);
  const slots=Array.from({length:4},(_,t)=>table[Math.floor(t/2)]*2+t%2);
  const scores=K.map((k,t)=>t>query?-Infinity:k.reduce((n,v,d)=>n+v*Q[query][d],0)/Math.sqrt(2));
  const max=Math.max(...scores),exp=scores.map(x=>Math.exp(x-max)),z=exp.reduce((a,b)=>a+b,0),weights=exp.map(x=>x/z);
  const output=[0,1].map(d=>weights.reduce((n,a,t)=>n+a*V[t][d],0));
  return {table,start,positions,slots,slotMapping:positions.map(t=>slots[t]),scores,weights,output,query,q:Q[query],k:K,v:V};
 }
 window.KernelWalkthrough={model};
 document.querySelectorAll('[data-kernel-lab]').forEach((root,index)=>{
  const state={mode:'decode',query:3,relocate:false,frame:0,playing:false,speed:2400};let timer=null;
  const motion=matchMedia('(prefers-reduced-motion: reduce)'),prefix='kernel-'+index;
  root.innerHTML=`<div class="kernel-options"><label>选择输入情境<select name="kernel-mode"><option value="decode">已有3份KV，只来位置3（decode）</option><option value="prefill">没有缓存，一次来0–3（prefill）</option><option value="prefix">已有0、1，只来2、3（复用前缀）</option></select></label><label>追踪哪一个 Q<select name="kernel-query"><option value="3">位置 3 的 Q</option></select></label></div>
  <div class="kernel-controls"><button type="button" data-action="prev">← 上一步</button><button type="button" data-action="play" aria-pressed="false">播放过程</button><button type="button" data-action="next">下一步 →</button><button type="button" data-action="reset">重置</button><span class="kernel-count"></span></div>
  <div class="kernel-steps" aria-label="跳到某个计算阶段">${labels.map((x,i)=>`<button type="button" data-group="${i}">${i+1} · ${x}</button>`).join('')}</div>
  <div class="kernel-narration" role="status" aria-live="polite" aria-atomic="true"></div>
  <div class="kernel-diagram"><div class="kernel-top"><div class="kernel-node" data-node="q"></div><div class="kernel-node" data-node="kv"></div></div><div class="kernel-address"></div><div class="kernel-cache-title"><b>本层 KV Cache · 本请求用到的物理块</b><span>其余块省略 · 每格 = 一行 K + 对应的一行 V</span></div><div class="kernel-cache"></div><svg class="kernel-wire" aria-hidden="true"></svg></div><div class="kernel-readout"></div>
  <div class="kernel-math"></div><details class="kernel-debug"><summary>更多实验：换地址、看形状、调整播放速度</summary><div class="kernel-options"><label>物理块表<select name="kernel-layout"><option value="original">[3,0] → 位置0–3放在槽6,7,0,1</option><option value="relocated">[1,4] → 位置0–3放在槽2,3,8,9</option></select></label><label>每帧停留<select name="kernel-speed"><option value="2400">2.4 秒</option><option value="4000">4 秒</option><option value="1200">1.2 秒</option></select></label></div><div class="kernel-metadata"></div><p class="kernel-note">数值和物理块均为合成示意。表中四位小数只用于展示；单步和播放采用同一组状态，不表示 GPU 串行执行。</p></details>`;
  const one=s=>root.querySelector(s),button=name=>one('[data-action='+name+']');
  function group(){return state.frame<3?state.frame:state.frame<7?3:state.frame<9?state.frame-3:6;}
  function stop(){clearTimeout(timer);timer=null;state.playing=false;button('play').textContent='播放过程';button('play').setAttribute('aria-pressed','false');}
  function schedule(){clearTimeout(timer);if(state.playing)timer=setTimeout(()=>{if(state.frame===10){stop();return;}state.frame++;render();if(state.frame===10)stop();else schedule();},state.speed);}
  function narration(m){
   const q='Q'+sub(state.query),row=state.query-m.start,slots=m.slotMapping.join(', '),cold=state.mode==='prefill';
   if(state.frame===0)return ['先只认本轮新来的行',`${state.mode==='decode'?'缓存已有位置0、1、2。本轮只有位置3这一行。':state.mode==='prefix'?'缓存已有位置0、1，本轮新算位置2、3两行。':'还没有历史缓存，本轮同时新算位置0、1、2、3。'}选中的 ${q}=${vec(m.q)}。${q} 用来提问；对应 K/V 要保存，旧 Q 不放进 KV Cache。`];
   if(state.frame===1)return ['输入第 '+row+' 行，为什么要写到 slot '+m.slots[state.query]+'？',`先用请求内位置 ${state.query} 算逻辑块与偏移，再查块表 ${vec(m.table)}。本轮 slot_mapping=${vec(m.slotMapping)}；第 ${row} 个元素告诉第 ${row} 行 K/V 的写入地址。`];
   if(state.frame===2)return ['把新 K/V 写进去，旧 K/V 留在原地',`本轮位置 ${m.positions.join('、')} 的 K/V 写入槽 ${slots}。颜色沿用上方分图，固定表示位置0、1、2、3；加粗边框标出本轮新写的行，移动点追踪位置 ${state.query}。${cold?'注意：这次 cold prefill 虽然写缓存，但马上做 attention 时仍直接读本轮 K/V。':'接下来从已经包含新行的缓存读取。'}`];
   if(state.frame<7){
    const t=state.frame-3;
    if(t>state.query)return ['位置 '+t+' 在未来，不能参与这个 Q 的汇总',`选中的 query 在位置 ${state.query}，位置 ${t} 晚于它。因果 mask 将该项排除，最终权重为0。它可能已为别的 query 写入缓存，但不能因此变成当前 query 可见的历史。`];
    return ['读第 '+(t+1)+' 份：时间位置 '+t+' 的 K/V',cold?`本轮 packed K/V 的第 ${t} 行就是位置 ${t}。cold prefill 不经块表读缓存；拿 K${sub(t)} 与 ${q} 比较，保留 V${sub(t)} 供后面加权。`:`按位置 ${t} 查块表：物理块 ${m.table[Math.floor(t/2)]}，偏移 ${t%2}，找到 slot ${m.slots[t]}。取出 K${sub(t)}=${vec(K[t])}、V${sub(t)}=${vec(V[t])}。读取的是时间顺序，不是物理槽号从小到大。`];
   }
   if(state.frame===7)return ['把“匹配程度”算成分数',`${q} 与每份可见 K 做点积，再除以 √2（本例 head_dim=2）。收缩掉的是2维特征，留下每个 key 位置的1个分数；还不是概率。`];
   if(state.frame===8)return ['只沿可见位置做 softmax',`将分数转成非负权重，权重总和为1。位置 ${state.query} 之后的项被 mask，权重固定为0；不能拿另一条请求的 K 来凑这一行。`];
   if(state.frame===9)return ['同一组权重，分别乘到 V 的两个通道',`每份 V 是两个数。第0通道做一次加权和，第1通道也做一次，结果得到 O${sub(state.query)}≈${vec(m.output.map(fmt))}。权重不是把某一份 V 整行选走。`];
   return ['Attention 完成：输出仍然是特征向量',`O${sub(state.query)}≈${vec(m.output.map(fmt))}，不是 token ID。还要走完本层与后续层，再经过最终 norm、LM head 和采样，才选出下一 token。现在换物理块表，正确输出应保持不变。`];
  }
  function drawWire(m){
   const svg=one('.kernel-wire'),diagram=one('.kernel-diagram'),r=diagram.getBoundingClientRect();svg.innerHTML='';
   if(!r.width||!(state.frame===2||(state.frame>=3&&state.frame<=6&&state.frame-3<=state.query)))return;
   svg.setAttribute('viewBox',`0 0 ${r.width} ${r.height}`);
   const rect=el=>{const a=el.getBoundingClientRect();return {left:a.left-r.left,right:a.right-r.left,top:a.top-r.top,bottom:a.bottom-r.top,x:(a.left+a.right)/2-r.left,y:(a.top+a.bottom)/2-r.top};};
   const q=rect(one('[data-node=q]')),kv=rect(one('[data-node=kv]'));let d,type;
   if(state.frame===2){const dest=rect(one('[data-slot="'+m.slots[state.query]+'"]'));d=`M ${kv.right} ${kv.y} H ${r.width-8} V ${dest.bottom+12} H ${dest.x} V ${dest.bottom+2}`;type='write';}
   else if(state.mode==='prefill'){d=`M ${kv.right} ${kv.y} H ${r.width-8} V ${q.y} H ${q.right+2}`;type='read';}
   else{const from=rect(one('[data-slot="'+m.slots[state.frame-3]+'"]'));d=`M ${from.x} ${from.bottom+2} V ${from.bottom+12} H 8 V ${q.y} H ${q.left-2}`;type='read';}
   const color=type==='write'?'#a63a2a':'#245c78',id=prefix+'-arrow';
   svg.innerHTML=`<defs><marker id="${id}" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0 0L7 3.5L0 7Z" style="fill:${color};stroke:none"/></marker></defs><path class="${type}" d="${d}" marker-end="url(#${id})"/>`;
   if(!motion.matches){const ns='http://www.w3.org/2000/svg',circle=document.createElementNS(ns,'circle'),anim=document.createElementNS(ns,'animateMotion');circle.setAttribute('r','4');circle.setAttribute('fill',color);anim.setAttribute('path',d);anim.setAttribute('dur',Math.min(state.speed*.65,1400)+'ms');anim.setAttribute('fill','freeze');circle.appendChild(anim);svg.appendChild(circle);anim.beginElement();}
  }
  function render(){
   const m=model(state.mode,state.query,state.relocate),currentGroup=group(),read=state.frame>=3&&state.frame<=6?state.frame-3:-1;
   root.dataset.frame=state.frame;root.dataset.mode=state.mode;
   one('.kernel-count').textContent=`${state.frame+1} / 11 帧`;
   button('prev').disabled=state.frame===0;button('next').disabled=state.frame===10;
   root.querySelectorAll('[data-group]').forEach(b=>{if(+b.dataset.group===currentGroup)b.setAttribute('aria-current','step');else b.removeAttribute('aria-current');});
   const [title,description]=narration(m);one('.kernel-narration').innerHTML='<h4>'+title+'</h4><p>'+description+'</p>';
   one('[data-node=q]').innerHTML=`<strong>正在追踪 Q${sub(state.query)} · 请求内位置 ${state.query}</strong><span class="kernel-values">${vec(m.q)}</span><br>它在本轮输入的第 ${state.query-m.start} 行`;
   one('[data-node=q]').style.background=positionColors[state.query];
   const displayed=state.mode==='prefill'&&read>=0&&read<=state.query?read:state.query;
   one('[data-node=kv]').innerHTML=`<strong>本轮新 K/V · ${m.positions.length} 行</strong>位置 ${m.positions.join('、')} · 当前展示位置 ${displayed}<br><span class="kernel-values">K${sub(displayed)}=${vec(K[displayed])}<br>V${sub(displayed)}=${vec(V[displayed])}</span>`;
   one('[data-node=kv]').style.background=positionColors[displayed];
   one('.kernel-address').innerHTML=state.frame===0?'先分清“本轮输入”与“历史缓存”；下一步再算地址。':`位置 <b>${state.query}</b> ÷ 块长2 → 逻辑块 <b>${Math.floor(state.query/2)}</b>、偏移 <b>${state.query%2}</b><br>table[${Math.floor(state.query/2)}]=<b>${m.table[Math.floor(state.query/2)]}</b> → slot=<b>${m.slots[state.query]}</b>`;
   let blocks='';for(const block of [...m.table].sort((a,b)=>a-b)){
    let cells='';for(let offset=0;offset<2;offset++){
     const slot=block*2+offset,t=m.slots.indexOf(slot),exists=t>=0&&(t<m.start||state.frame>=2),isNew=exists&&t>=m.start;
     const cls=[exists?'has-kv':'',isNew?'is-new':'',state.frame===2&&t===state.query?'is-target':'',read>=0&&read===t&&t<=state.query&&state.mode!=='prefill'?'is-read':''].join(' ');
     cells+=`<div class="kernel-slot ${cls}" data-slot="${slot}" style="--position-color:${positionColors[t]}"><small>槽 ${slot}</small>${exists?`<b>K${sub(t)}/V${sub(t)}</b><span>位置 ${t}</span>`:'<b>空</b>'}</div>`;
    }
    blocks+=`<div class="kernel-block"><div class="kernel-block-head">物理块 ${block}</div><div class="kernel-slots">${cells}</div></div>`;
   }one('.kernel-cache').innerHTML=blocks;
   const showScore=state.frame>=7,showWeight=state.frame>=8;
   one('.kernel-diagram').hidden=showScore;one('.kernel-math').hidden=!showScore;
   one('.kernel-readout').hidden=read<0;
   one('.kernel-readout').innerHTML=read>=0?`<strong>当前取回的位置 ${read}</strong><p>${read>state.query?'未来位置被排除，不送入这个Q的汇总。':`K${sub(read)}=${vec(K[read])}，V${sub(read)}=${vec(V[read])} → 交给 Q${sub(state.query)}=${vec(m.q)}`}</p>`:'';
   one('.kernel-math').innerHTML=`<p class="kernel-math-caption"><strong>Q${sub(state.query)}=${vec(m.q)} · 按时间排回来的计算表</strong><br>${state.mode==='prefill'?'K/V直接来自本轮 packed 输入':'K/V来自分页缓存'} · 小屏可左右滑动表格</p><div class="table-scroll"><table><thead><tr><th>位置</th><th>K</th><th>V</th><th>分数（含mask）</th><th>权重</th></tr></thead><tbody>${K.map((k,t)=>`<tr class="${read===t?'is-current ':''}${t>state.query?'is-future':''}" data-key="${t}"><td>${t}${t>state.query?' · 未来':''}</td><td>${vec(k)}</td><td>${vec(V[t])}</td><td data-score>${showScore?(Number.isFinite(m.scores[t])?fmt(m.scores[t]):'−∞'):'待算'}</td><td data-weight>${showWeight?fmt(m.weights[t]):'待算'}</td></tr>`).join('')}</tbody></table></div>${state.frame>=9?`<div class="kernel-output"><strong>O${sub(state.query)} ≈ ${vec(m.output.map(fmt))}</strong><p>通道0：${m.weights.map((a,t)=>`${fmt(a)}×${V[t][0]}`).join(' + ')} ≈ ${fmt(m.output[0])}<br>通道1：${m.weights.map((a,t)=>`${fmt(a)}×${V[t][1]}`).join(' + ')} ≈ ${fmt(m.output[1])}</p></div>`:'<p class="kernel-note">先算分数，再归一化；“待算”项会在后续步骤填入。</p>'}`;
   const n=m.positions.length;
   one('.kernel-metadata').innerHTML=`本轮 positions = ${vec(m.positions)}<br>slot_mapping = ${vec(m.slotMapping)}<br>block_table = ${vec(m.table)}<br>本轮 Q / K / V：每份 [${n},1,2]（行,head,通道）<br>${state.mode==='decode'?'Q.unsqueeze(1) → [1,1,1,2]；context_lens=[4]':`cu_seqlens_q=[0,${n}]；cu_seqlens_k=[0,4]`}<br>每份 K cache / V cache：[5,2,1,2]（物理块,块内槽,head,通道）`;
   requestAnimationFrame(()=>drawWire(m));
  }
  root.addEventListener('click',e=>{
   const b=e.target.closest('button');if(!b||!root.contains(b))return;
   if(b.dataset.action==='play'){if(state.playing)stop();else{if(state.frame===10)state.frame=0;state.playing=true;button('play').textContent='暂停';button('play').setAttribute('aria-pressed','true');render();schedule();}return;}
   stop();if(b.dataset.group!==undefined)state.frame=groups[+b.dataset.group];
   if(b.dataset.action==='next')state.frame=Math.min(10,state.frame+1);
   if(b.dataset.action==='prev')state.frame=Math.max(0,state.frame-1);
   if(b.dataset.action==='reset')state.frame=0;render();
  });
  root.addEventListener('change',e=>{
   stop();const name=e.target.name;
   if(name==='kernel-mode'){state.mode=e.target.value;state.query=3;one('[name=kernel-query]').innerHTML=Array.from({length:4-starts[state.mode]},(_,i)=>i+starts[state.mode]).map(t=>`<option value="${t}" ${t===3?'selected':''}>位置 ${t} 的 Q</option>`).join('');state.frame=0;}
   if(name==='kernel-query'){state.query=+e.target.value;state.frame=0;}
   if(name==='kernel-layout'){state.relocate=e.target.value==='relocated';state.frame=0;}
   if(name==='kernel-speed')state.speed=+e.target.value;render();
  });
  document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
  window.addEventListener('pagehide',stop);motion.addEventListener('change',()=>{stop();render();});
  new ResizeObserver(()=>drawWire(model(state.mode,state.query,state.relocate))).observe(one('.kernel-diagram'));
  render();
 });
})();
