/* Progressive enhancement. All numerical results were computed by Python. */
(function(){'use strict';
 const payload=document.getElementById('workshop-data');
 const report=payload?JSON.parse(payload.textContent):null;
 const questions={
  layout:['目标shape相同，元素就相同',['成立','不成立'],1,'转置改变轴的顺序；reshape只按当前顺序重新分组。'],
  cache:['过去已有4个token，新chunk第1行应看见多少个key？',['1个','5个'],1,'绝对query位置为4，允许key位置0–4。'],
  online:['独立tile的softmax输出直接平均，通常等价吗？',['等价','不等价'],1,'每个tile的分母不同；必须在统一最大值下合并加权和与分母。'],
  gqa:['8个Q、2个KV，Q头5属于哪组？',['KV 0','KV 1'],1,'连续分组：5 // (8/2) = 1。'],
  rope:['Q/K位置同时加7，相对位移如何变化？',['保持不变','增加14'],0,'(n+7)−(m+7)=n−m。这只验证数学性质。'],
  quant:['4bit权重的总存储只有payload吗？',['只有payload','还要scale等'],1,'量化的数值范围和scale粒度决定额外元数据。'],
  moe:['两个专家的输出可以省掉gate权重直接相加吗？',['不能省略','可以省略'],0,'combine需要把每个token按自己的路由权重加权并归位。'],
  scheduler:['模拟迭代数能当真实TTFT毫秒吗？',['可以','不可以'],1,'一轮没有固定毫秒定义；真实延迟还需要计时与明确边界。']
 };
 document.querySelectorAll('[data-predict]').forEach(el=>{
  const q=questions[el.dataset.predict];if(!q)return;
  const title=document.createElement('p');title.textContent=q[0];el.append(title);
  const feedback=document.createElement('p');feedback.className='workshop-live';feedback.setAttribute('role','status');
  q[1].forEach((label,i)=>{const b=document.createElement('button');b.type='button';b.textContent=label;b.setAttribute('aria-pressed','false');b.addEventListener('click',()=>{el.querySelectorAll('button').forEach(x=>x.setAttribute('aria-pressed','false'));b.setAttribute('aria-pressed','true');feedback.textContent=(i===q[2]?'判断正确。':'再检查一次。')+q[3];});el.append(b);});el.append(feedback);
 });
 document.querySelectorAll('[data-note]').forEach(el=>{
  const key='workshop-note-v1-'+location.pathname+'-'+el.dataset.note,status=el.parentElement.querySelector('[role=status]');
  try{el.value=localStorage.getItem(key)||'';}catch{}
  el.addEventListener('change',()=>{try{localStorage.setItem(key,el.value);status.textContent='已保存到当前浏览器。';}catch{status.textContent='当前浏览器不允许本地保存，请手动复制文字。';}});
 });
 if(!report)return;
 document.querySelectorAll('[data-trace]').forEach(el=>{
  const exp=report.experiments.find(e=>e.id===el.dataset.trace),frames=exp.trace;let index=0;
  el.querySelector('.workshop-static-trace').hidden=true;
  const controls=el.querySelector('.workshop-trace-controls'),state=el.querySelector('.workshop-trace-state');
  const label=document.createElement('label');label.textContent='选择追踪步骤';const range=document.createElement('input');range.type='range';range.min='0';range.max=String(frames.length-1);range.value='0';label.append(range);
  const previous=document.createElement('button'),next=document.createElement('button');previous.type=next.type='button';previous.textContent='上一步';next.textContent='下一步';controls.append(label,previous,next);
  function render(){const f=frames[index];state.replaceChildren();const title=document.createElement('p');title.className='workshop-step-title';title.textContent='步骤 '+(index+1)+' / '+frames.length;state.append(title);
   if(exp.id==='cache'){
    const explanation=document.createElement('p');explanation.textContent='新chunk第'+f.local_row+'行，对应绝对query位置'+f.query_position+'。格内数字是key位置；着色格参与attention。';state.append(explanation);
    [['正确mask','correct_mask','visible'],['漏past偏移','wrong_mask','wrong-visible']].forEach(([name,key,cls])=>{const p=document.createElement('p');p.textContent=name;const row=document.createElement('div');row.className='mask-row';f[key].forEach((on,k)=>{const cell=document.createElement('span');cell.className='mask-cell'+(on?' '+cls:'');cell.textContent=String(k);cell.setAttribute('aria-label','key '+k+(on?'可见':'不可见'));row.append(cell);});state.append(p,row);});
   }
   const number=n=>n===null?'−∞':Number(n).toPrecision(5);
   if(exp.id==='online'){
    const panels=document.createElement('div');panels.className='workshop-panels';
    const info=[['(a) 旧状态','m = '+number(f.old_max)+'；l = '+number(f.old_denominator),'旧分母先乘 α = '+number(f.old_rescale)],['(b) 当前 tile：位置 '+f.tile_start+'–'+(f.tile_end_exclusive-1),'mᵦ = '+number(f.tile_max)+'；lᵦ = '+number(f.tile_denominator),'当前分母先乘 β = '+number(f.tile_rescale)],['(c) 统一最大值后合并','m′ = '+number(f.new_max)+'；l′ = '+number(f.denominator),'l′ = α × l + β × lᵦ']];
    info.forEach(([name,a,b])=>{const panel=document.createElement('div');panel.className='workshop-panel';const h=document.createElement('h3');h.textContent=name;const p=document.createElement('p');p.className='workshop-state';p.textContent=a;const note=document.createElement('p');note.textContent=b;panel.append(h,p,note);panels.append(panel);});state.append(panels);
    const p=document.createElement('p');p.textContent='加权和同样重缩放。当前 O = o′ / l′ = ['+f.output_so_far.map(number).join(', ')+']。到最后一个tile才是整行结果。';state.append(p);
   }
   if(exp.id==='cache'){const p=document.createElement('p');p.className='workshop-state';p.textContent='这一行logits误差：正确 '+number(f.correct_error)+' / 错mask '+number(f.wrong_mask_error)+' / 错RoPE位置 '+number(f.wrong_position_error);state.append(p);}
   const detail=document.createElement('details'),summary=document.createElement('summary'),pre=document.createElement('pre');summary.textContent='展开本步原始数据';pre.textContent=JSON.stringify(f,null,2);detail.append(summary,pre);state.append(detail);previous.disabled=index===0;next.disabled=index===frames.length-1;range.value=String(index);el.dataset.step=String(index);
  }
  range.addEventListener('input',()=>{index=Number(range.value);render();});previous.addEventListener('click',()=>{index=Math.max(0,index-1);render();});next.addEventListener('click',()=>{index=Math.min(frames.length-1,index+1);render();});render();
 });
})();
