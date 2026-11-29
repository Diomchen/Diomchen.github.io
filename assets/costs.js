/* Analytical counts only. No hardware timing or backend traffic prediction. */
(() => {
  'use strict';
  const models={qwen:{h:1024,hq:16,hkv:8,d:128,f:3072,l:28,v:151936,gated:true},toy:{h:4,hq:2,hkv:2,d:2,f:8,l:1,v:8,gated:false}};
  function ledger(m,b,t,s,mode,causal=false,all=false,bytes=2){
    const q=m.hq*m.d,k=m.hkv*m.d,n=mode==='prefill'?b*t:b;
    const pairs=mode==='prefill'?b*(causal?t*(t+1)/2:t*t):b*s;
    const rows=all?n:b;
    const stages={qkv:2*n*m.h*(q+2*k)*m.l,qk:2*pairs*q*m.l,av:2*pairs*q*m.l,output:2*n*q*m.h*m.l,ffn:(m.gated?6:4)*n*m.h*m.f*m.l,lm_head:2*rows*m.h*m.v};
    const weights=(m.l*(m.h*(q+2*k)+q*m.h+(m.gated?3:2)*m.h*m.f)+m.h*m.v)*bytes;
    const kv=2*m.l*b*(mode==='prefill'?t:s)*k*bytes;
    const score=b*m.hq*(mode==='prefill'?t*t:s)*bytes;
    return {stages,total:Object.values(stages).reduce((a,v)=>a+v,0),weights,kv,score};
  }
  const count=x=>x>=1e9?(x/1e9).toFixed(3)+' GFLOPs':x>=1e6?(x/1e6).toFixed(3)+' MFLOPs':x.toLocaleString('en-US')+' FLOPs';
  const memory=x=>x>=1024**3?(x/1024**3).toFixed(3)+' GiB':x>=1024**2?(x/1024**2).toFixed(3)+' MiB':x.toLocaleString('en-US')+' B';
  let number=0;
  document.querySelectorAll('[data-cost-calculator]').forEach(root=>{
    const id='cost-'+(++number);
    root.innerHTML=`<h3>改变长度与批量，看哪笔账增加</h3><div class="cost-controls">
    <label>模型<select name="model"><option value="qwen">Qwen3-0.6B（28层）</option><option value="toy">微型算例（1层 ReLU）</option></select></label>
    <label>本轮阶段<select name="mode"><option value="prefill">Prefill：处理整段输入</option><option value="decode">Decode：每请求1个新token</option></select></label>
    <label><span data-length-label>输入长度 T</span><input name="length" type="number" min="1" max="32768" step="1" value="1024"></label>
    <label>请求数 B<input name="batch" type="number" min="1" max="64" step="1" value="1"></label></div>
    <details><summary>计数口径：配对范围与词表输出行</summary><div class="cost-controls">
    <label>Prefill 配对数<select name="pairs"><option value="square">全方阵比较基线 T²</option><option value="causal">理想因果有效配对 T(T+1)/2</option></select></label>
    <label>LM head 输出<select name="head"><option value="last">每请求最后1行（生成）</option><option value="all">本轮所有行（如训练前向）</option></select></label></div><p class="cost-note">所有容量使用每元素2B。选择因果有效配对不代表某backend正好执行这些FLOPs。若物化稠密分数张量，mask并不使分配减半。</p></details>
    <p class="cost-error" role="alert"></p><div class="cost-results" id="${id}" aria-live="polite"></div>`;
    const get=name=>root.querySelector('[name="'+name+'"]');
    function draw(){
      const length=Number(get('length').value),b=Number(get('batch').value),mode=get('mode').value;
      root.querySelector('[data-length-label]').textContent=mode==='prefill'?'输入长度 T':'当前 KV 长度 S（含新token）';
      get('pairs').disabled=mode==='decode';
      const err=root.querySelector('.cost-error'),out=root.querySelector('.cost-results');
      if(!Number.isInteger(length)||length<1||length>32768||!Number.isInteger(b)||b<1||b>64){err.textContent='长度需为1–32768的整数，请求数需为1–64的整数。';out.innerHTML='';return;}
      err.textContent='';const m=models[get('model').value],causal=get('pairs').value==='causal';
      const x=ledger(m,b,length,length,mode,causal,get('head').value==='all');
      const rows=[['QKV 投影',x.stages.qkv],['QKᵀ + AV',x.stages.qk+x.stages.av],['FFN',x.stages.ffn],['O 投影',x.stages.output],['LM head',x.stages.lm_head]];
      const maximum=Math.max(...rows.map(r=>r[1]));
      out.innerHTML='<p><strong>本次主矩阵工作量：'+count(x.total)+'</strong> · '+(mode==='prefill'?(causal?'理想因果配对':'全方阵基线'):'一次 decode 前向')+'</p><div class="cost-chart" role="img" aria-label="各步骤FLOPs。条长按最大项归一化，不代表耗时比例。">'+rows.map(([label,value])=>'<div class="cost-bar"><span>'+label+'</span><div class="cost-track"><div class="cost-fill" style="width:'+100*value/maximum+'%"></div></div><output>'+count(value)+'</output></div>').join('')+'</div><p class="cost-note">条长表示运算次数，不表示实测耗时。Norm、RoPE、softmax、残差、采样和CPU开销另计。</p><div class="table-scroll"><table class="cost-memory"><tr><th>元素容量（不等于峰值）</th><th>估算</th></tr><tr><td>主矩阵权重，tied词表计一次</td><td data-weight>'+memory(x.weights)+'</td></tr><tr><td>全部层、全部请求的标准KV</td><td data-kv>'+memory(x.kv)+'</td></tr><tr><td>若物化，一层的一份稠密分数张量</td><td data-score>'+memory(x.score)+'</td></tr></table></div><p class="cost-note">FlashAttention通常不物化这份完整分数张量；分数/统计量的实际dtype也可能不同。权重+KV未包含workspace、图池、分配器和碎片。</p><p class="cost-note">H='+m.h+'，Q='+m.hq*m.d+'，K='+m.hkv*m.d+'，F='+m.f+'，L='+m.l+'。'+(mode==='decode'?'加大B可复用同一份模型权重；每请求的KV仍增长。':'T翻倍：全方阵attention变4倍，逐token投影/FFN变2倍；理想因果项比值略小于4。')+'</p>';
    }
    root.addEventListener('input',draw);root.addEventListener('change',draw);draw();
  });
  window.CourseCost={ledger,models};
  // Print native detail content without changing the learner's reading state.
  let opened=[];
  addEventListener('beforeprint',()=>{opened=[...document.querySelectorAll('.cost-walk details')].filter(d=>!d.open);document.querySelectorAll('.cost-walk details').forEach(d=>d.removeAttribute('name'));opened.forEach(d=>d.open=true);});
  addEventListener('afterprint',()=>{opened.forEach(d=>d.open=false);document.querySelectorAll('.cost-walk details').forEach(d=>d.setAttribute('name','forward-step'));});
})();
