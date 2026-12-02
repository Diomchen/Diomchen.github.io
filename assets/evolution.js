/* Independent analytical ledgers, mirrored by labs/evolution_lab.py. */
(function(){
  'use strict';
  function ledger(c){
    const defaults={tokens:4096,heads:32,kv_heads:8,layers:32,head_dim:128,batch:1,element_bytes:2,hidden:768,relu_width:3072,gate_width:2048,experts:8,top_k:2};
    c=Object.assign({},defaults,c);
    for(const [key,value] of Object.entries(c))if(!Number.isSafeInteger(value)||value<1)throw new RangeError(key+' must be a positive integer');
    if(c.heads%c.kv_heads!==0)throw new RangeError('kv_heads must divide heads');
    if(c.top_k>c.experts)throw new RangeError('top_k must not exceed experts');
    const perHead=2*c.layers*c.batch*c.tokens*c.head_dim*c.element_bytes;
    const relu=2*c.hidden*c.relu_width,gate=3*c.hidden*c.gate_width;
    return {config:c,kv:{mha_bytes:perHead*c.heads,gqa_bytes:perHead*c.kv_heads,mqa_bytes:perHead,mha_to_gqa_capacity_ratio:c.heads/c.kv_heads,decode_qk_av_flops:4*c.batch*c.tokens*c.heads*c.head_dim,causal_prefill_qk_av_flops:4*c.batch*(c.tokens*(c.tokens+1)/2)*c.heads*c.head_dim},ffn:{relu_parameters:relu,swiglu_parameters:gate,relu_matmul_flops_per_token:2*relu,swiglu_matmul_flops_per_token:2*gate,swiglu_to_relu_ratio:gate/relu},moe:{all_expert_parameters:c.experts*gate,selected_expert_parameters_per_token:c.top_k*gate,selected_expert_matmul_flops_per_token:2*c.top_k*gate,shared_parameters_included:false},scope:'Analytical element capacity and main matmul work only; bias, elementwise operations, padding, routing, communication, framework overhead and GPU time excluded',gpu_measured:false};
  }
  // A small public calculation interface also enables browser/Python parity checks.
  if(typeof window!=='undefined')window.TransformerEvolution=Object.freeze({ledger});
  function bytes(n){if(n>=2**30)return (n/2**30).toLocaleString('zh-CN',{maximumFractionDigits:2})+' GiB';return (n/2**20).toLocaleString('zh-CN',{maximumFractionDigits:2})+' MiB';}
  function num(n){return n.toLocaleString('zh-CN');}
  document.querySelectorAll('[data-evolution-lab]').forEach((el,index)=>{
    const id='evolution-'+index;
    function select(key,title,options){return '<label for="'+id+'-'+key+'">'+title+'<select id="'+id+'-'+key+'" data-field="'+key+'">'+options.map(([v,s])=>'<option value="'+v+'">'+s+'</option>').join('')+'</select></label>';}
    el.insertAdjacentHTML('beforeend','<div class="evolution-controls">'+select('profile','账本配置',[['toy','独立教学算例'],['qwen','课程 Qwen3-0.6B']])+select('tokens','上下文长度 S',[[4096,'4096 token'],[1024,'1024 token'],[8192,'8192 token'],[16384,'16384 token']])+select('kv_heads','KV 头数 G',[[8,'8 组 KV'],[32,'32 组 KV'],[16,'16 组 KV'],[4,'4 组 KV'],[2,'2 组 KV'],[1,'1 组 KV']])+select('width','FFN 的比较条件',[['matched','配平主矩阵参数'],['same','保持相同中间宽度']])+select('top_k','8 个专家，每 token 选几个',[[2,'选 2 个'],[1,'选 1 个'],[4,'选 4 个'],[8,'选全部 8 个']])+'</div><p class="evolution-context" data-context></p><div class="evolution-bars" aria-label="三种头共享程度的逻辑KV容量"></div><div class="evolution-results" aria-live="polite" aria-atomic="true"></div><p class="source-note">仅为解析容量与主矩阵算量：不含分页、allocator、激活、workspace、scale、路由通信与逐元素成本。不是实测毫秒、吞吐或峰值显存；16K 选项也不证明长上下文质量。</p>');
    const field=key=>el.querySelector('[data-field="'+key+'"]');
    const result=el.querySelector('.evolution-results');
    function render(event){
      const qwen=field('profile').value==='qwen';
      if(event&&event.target===field('profile')){
        const groups=qwen?[16,8,4,2,1]:[32,16,8,4,2,1];
        field('kv_heads').innerHTML=groups.map(g=>'<option value="'+g+'">'+g+' 组 KV</option>').join('');field('kv_heads').value='8';
      }
      // Qwen actual gate=3072. The ReLU F=4608 comparator is hypothetical.
      const c={tokens:+field('tokens').value,heads:qwen?16:32,kv_heads:+field('kv_heads').value,layers:qwen?28:32,head_dim:128,hidden:qwen?1024:768,relu_width:qwen?4608:3072,gate_width:field('width').value==='same'?(qwen?4608:3072):(qwen?3072:2048),top_k:+field('top_k').value};
      const r=ledger(c),cfg=r.config;
      el.querySelector('[data-context]').textContent='KV：L='+cfg.layers+'，Hq='+cfg.heads+'，G='+cfg.kv_heads+'，d=128，B=1，BF16。FFN：H='+cfg.hidden+'，ReLU F='+cfg.relu_width+'，SwiGLU G='+cfg.gate_width+'。'+(qwen?'KV采用固定Qwen配置；配平时SwiGLU为真实宽3072，ReLU宽4608是人为对照；MoE是额外假设，不是该dense模型的实际结构。':'KV与FFN是两个独立教学算例；MoE也是假设专家账本。');
      const b=[['MHA',r.kv.mha_bytes],['所选 G',r.kv.gqa_bytes],['MQA',r.kv.mqa_bytes]];
      el.querySelector('.evolution-bars').innerHTML=b.map(([label,n])=>'<div class="evolution-bar"><span>'+label+'</span><span class="evolution-bar-track"><span class="evolution-bar-fill" style="width:'+n/r.kv.mha_bytes*100+'%"></span></span><span>'+bytes(n)+'</span></div>').join('');
      const card=(title,value,note)=>'<div class="evolution-result"><span>'+title+'</span><strong>'+value+'</strong><small>'+note+'</small></div>';
      result.innerHTML=card('所选 G 的全层逻辑 KV',bytes(r.kv.gqa_bytes),'同 Hq 的 MHA / 所选 G = '+r.kv.mha_to_gqa_capacity_ratio+'；这只是容量比。')+card('单层、单步 decode 的 QK + AV',num(r.kv.decode_qk_av_flops)+' FLOPs','每个 Q 仍读取 '+num(cfg.tokens)+' 个位置；改变 G 不改变这项逻辑算量。')+card('ReLU / SwiGLU 主矩阵参数',num(r.ffn.relu_parameters)+' / '+num(r.ffn.swiglu_parameters),'SwiGLU / ReLU = '+r.ffn.swiglu_to_relu_ratio+'；主矩阵 FLOPs 每 token 约为参数数的 2 倍。')+card('假设 MoE：总 / 激活专家参数',num(r.moe.all_expert_parameters)+' / '+num(r.moe.selected_expert_parameters_per_token),'8 个同宽 SwiGLU 专家选 '+cfg.top_k+' 个；还未计 attention、router 与 shared experts。');
      el.dataset.config=JSON.stringify(cfg);el.dataset.result=JSON.stringify(r);
    }
    el.addEventListener('change',render);render();
  });
})();
