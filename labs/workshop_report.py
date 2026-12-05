"""Portable report renderer: static tables first, progressive trace controls second."""
import csv
from html import escape as E
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def fmt(value):
    if isinstance(value,float):return f'{value:.3e}' if value and (abs(value)<.001 or abs(value)>1e6) else f'{value:.6f}'.rstrip('0').rstrip('.')
    if isinstance(value,(list,dict)):return json.dumps(value,ensure_ascii=False)
    return str(value)
def table(experiment):
    columns=experiment['columns'];rows=experiment['rows']
    return '<div class="table-scroll"><table class="workshop-table"><thead><tr>'+''.join('<th scope="col">'+E(label)+'</th>' for _,label in columns)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+E(fmt(row.get(key,'')))+'</td>' for key,_ in columns)+'</tr>' for row in rows)+'</tbody></table></div>'
def bars(plot):
    if not plot:return ''
    rows=plot['rows'];maxval=max(v for _,v in rows) or 1.
    body='<p class="workshop-axis">横轴：0 → '+E(fmt(maxval))+' '+E(plot['unit'])+'</p>'
    for name,value in rows:
        body+='<div class="workshop-bar-row"><span>'+E(str(name))+'</span><span class="workshop-bar-track" aria-hidden="true"><span style="width:'+str(100*value/maxval)+'%"></span></span><strong>'+E(fmt(value))+'</strong></div>'
    return '<figure class="workshop-plot">'+body+'<figcaption>'+E(plot['label'])+'。所有柱从0起算；数值来自本次运行，完整对照见表格。</figcaption></figure>'
def experiment_html(e):
    ident=e['id'];checks='<ul class="workshop-checks">'+''.join('<li>✓ '+E(c['label'])+'</li>' for c in e['checks'])+'</ul>'
    trace=''
    if e['trace']:
        trace='<section class="workshop-trace" data-trace="'+ident+'"><h3>逐步追踪</h3><p>下方初始状态即使禁用脚本也可读；启用脚本后逐步比较每一行。</p><pre class="workshop-static-trace">'+E(json.dumps(e['trace'][0],ensure_ascii=False,indent=2))+'</pre><div class="workshop-trace-controls"></div><div class="workshop-trace-state" aria-live="polite"></div></section>'
    return f'<section class="workshop-experiment" id="{ident}"><h2>{E(e["title"])}</h2><p class="workshop-question"><strong>先预测：</strong>{E(e["question"])}</p><div class="workshop-predict" data-predict="{ident}"></div>{table(e)}{bars(e["plot"])}<p class="workshop-verdict"><strong>如何读结果：</strong>{E(e["verdict"])}</p>{trace}{checks}<details><summary>展开输入、映射与中间值</summary><pre>{E(json.dumps(e["details"],ensure_ascii=False,indent=2))}</pre></details><label class="workshop-note" for="note-{ident}"><strong>我的解释与下一次对照</strong><span>写下：预测 / 实际观察 / 原因 / 下一次只改什么。仅保存在当前浏览器。</span><textarea id="note-{ident}" data-note="{ident}" placeholder="例如：把chunk从3改为2，预计误差不变，因为绝对位置仍正确。"></textarea><span class="workshop-live" role="status"></span></label></section>'
def save(report,directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    (directory/'workshop-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    flat=[dict(experiment=e['id'],**row) for e in report['experiments'] for row in e['rows']]
    fields=list(dict.fromkeys(k for row in flat for k in row))
    with (directory/'workshop-results.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(flat)
    css='\n'.join((ROOT/'assets'/x).read_text(encoding='utf-8') for x in ['course.css','deep-dive.css','workshop.css'])
    js=(ROOT/'assets/workshop.js').read_text(encoding='utf-8')
    body='<header><p class="kicker">LAB WORKSHOP / 已执行的CPU结果</p><h1>从预测到定位错误：实验报告</h1><p class="dek">这份报告由Python实际运行生成。包含数值计算与明确简化的调度模拟，未执行GPU性能测试。</p></header><p>配置：seed='+str(report['config']['seed'])+'，tokens='+str(report['config']['tokens'])+'，Python '+E(report['config']['python'])+'。layout与scheduler使用固定案例，tokens/seed不改变它们；online至少9个位置，避免退化为单块。</p><p><a href="workshop-report.json" download>下载完整JSON</a> · <a href="workshop-results.csv" download>下载比较CSV</a></p><nav class="lesson-toc" aria-label="实验目录">'+''.join('<a href="#'+e['id']+'">'+E(e['title'])+'</a>' for e in report['experiments'])+'</nav>'
    body+=''.join(experiment_html(e) for e in report['experiments'])
    page='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Transformer实验工作台报告</title><style>'+css+'</style></head><body><main class="page workshop-page">'+body+'</main><script id="workshop-data" type="application/json">'+json.dumps(report,ensure_ascii=False,allow_nan=False).replace('</',r'<\/')+'</script><script>'+js+'</script></body></html>'
    (directory/'workshop-report.html').write_text(page,encoding='utf-8')
