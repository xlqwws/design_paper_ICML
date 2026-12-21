# coding: utf-8
"""Render a standalone Chinese research report directly from completed experiment tables."""
from pathlib import Path
from collections import defaultdict
import argparse
import html
import json
import statistics as st

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True);p.add_argument('--html',type=Path,required=True)
    c=p.parse_args()
    def load(name):return json.loads((c.out/(name+'.json')).read_text(encoding='utf-8'))
    def val(x):return f'{x:.4f}' if x is not None else '—'
    def pct(x):return f'{100*x:.2f}%' if x is not None else '—'
    def avg(rows,name):return st.mean(r[name] for r in rows)
    def table(headers,rows):
        tags=['<table><thead><tr>'+''.join('<th>'+html.escape(x)+'</th>' for x in headers)+'</tr></thead><tbody>']
        tags.extend('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in line)+'</tr>' for line in rows)
        return '<div class="scroll">'+''.join(tags)+'</tbody></table></div>'
    report=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>DL-VAE 低误报跨域验证</title><style>
    body{margin:0;background:#ebeff1;color:#193148;font:16px/1.75 "Microsoft YaHei",sans-serif}main{max-width:1080px;margin:auto;padding:5% 6%;background:white}h1{font-size:34px;color:#132d46;line-height:1.22}h2{margin-top:2em;color:#174754;border-bottom:2px solid #b7d2d5}h3{margin-top:1.4em}header{border-top:6px solid #127473;padding-top:1rem}small{color:#436877}aside{padding:.8em 1.2em;margin:1em 0;background:#eef8f6;border-left:4px solid #127473}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap;font-size:14px}th,td{text-align:right;padding:6px 9px;border-bottom:1px solid #dce9eb}td:first-child,th:first-child{text-align:left}th{background:#edf4f5}tr:nth-child(even){background:#f8fafb}a{color:#087172}code{overflow-wrap:anywhere}@media print{body{background:#fff}main{padding:0}tr,aside{break-inside:avoid}h2{break-after:avoid}}</style><body><main><header>
    <small>2026-12-10 · ICML 2027 投稿准备</small><h1>液态 DL-VAE 在不规则采样、HOIC 及跨域检测中的表现</h1></header>
    <aside>在 CSE-CIC-IDS2018 中，基于预测误差的双尾评分恢复了一部分 HOIC 检出。真实记录带有效正时间间隔时，液态网络的预测评分优于同参数 GRU。目标良性支持可以改善部分迁移，效果随数据集方向而变。外部 HIKARI 本地副本上的有效校准数量仍然不足。</aside>
    <h2>模型与数据</h2><p>将上一版的单步状态衰减改成事件更新与间隔松弛。观测到事件时按门控更新状态，随后按 exp(−λΔt) 衰减。冻结事件后的 λ 时，连续两段无观测间隔的衰减乘积等于合并间隔的衰减。λ 由该次观测与前一状态生成。预测 VAE 先验只用历史，后验可用下一条流量。训练结合 Student-t 预测损失和重建损失，以先验均值代入推断。GRU 接受相同观测与间隔输入。固定时间常数保留真实间隔与同形状的参数张量，其中生成逐样本 λ 的部分权重没有参与计算。忽略间隔和仅用边缘分布为其余消融。</p>
    <p>旧数据使用原始文件八行块。训练和验证保持原有留出。另在目标域良性记录中一次划分支持、参考与最终阈值三段，按整窗特征去除跨段重复。参考段估计各统计量的保守双尾秩分，最终阈值段做 1% split conformal。跨域主表采用 16 个兼容的包计数及负载统计量，IoT 仅用四个包长度统计量。HIKARI 本地文件对应不同的流量提取器，包负载与包长语义可能不一致。首轮按文件末尾划分只出现两条阳性，检查标签覆盖后将最早 8.5% 用作开启阶段。HIKARI 属于新语料上的探索性检查。</p>
    <p>源阈值模式沿用源参考及阈值，只换目标阈值模式使用分开的目标良性阈值。目标秩模式在阈值之外使用良性支持计算逐字段中秩和近邻，在独立良性参考段建立证据的双尾评分。不使用目标异常标签拟合评分或阈值。源参考阈值是按良性数组前后两半划分，同域时与目标模式可以共享正常记录，因此只作各自模式的比较。</p>
    <p>实际模型将有效秒差转换为 log₂(1+Δ秒) 并截断到 8。上面的乘积性质只对应模型内部时间尺度，物理秒数直接相加不具备这一性质。六通道为末条与整窗近邻距离、相邻变动幅度、相邻特征相等比例，以及末条和整窗预测损失。完整分数令四组证据等权，分开报告纯 VAE、纯重复性、无 VAE 与高尾评分。n&lt;99 时，非随机 1% 共形判决没有可达 p 值，阈值为正无穷。随采集分布变化，实际误报取决于交换性。</p>
    <h2>液态网络的独立贡献</h2>''']
    sy=load('synthetic_summary');tm=load('timing');pair=load('paired')
    report.append(table(['模型','匹配时间范围 AP','较宽时间范围 AP','较宽范围良性 NLL','2018 正间隔窗口 AP','参数'],
       [[k,val(next(r['ap'] for r in sy if r['kind']==k and r['test']=='matched')),
         val(next(r['ap'] for r in sy if r['kind']==k and r['test']=='wide')),
         val(next(r['mean_benign_nll'] for r in sy if r['kind']==k and r['test']=='wide')),
         val(next(r['ap'] for r in tm['summary'] if r['kind']==k and r['mode']=='model_only' and r['subset']=='usable_positive_gap')),
         next(r['params'] for r in tm['speed'] if r['kind']==k)] for k in ('liquid','static','unit','gru','point')]))
    r=next(r for r in pair if r['src']==r['target']=='c18' and r['mode']=='model_only' and r['against']=='gru')
    report.append(f"<p>2018 同域完整窗口只比较预测模型时，液态模型相对 GRU 的 AP 配对差是 {r['delta']:+.4f}，文件内 512 行分块条件重采样区间为 [{r['lo']:+.4f}, {r['hi']:+.4f}]。主模型推理 P50 批延迟为 {tm['speed'][0]['p50_ms']:.2f} ms，批大小 256，输入已在 GPU，未计入秩变换或 KNN。模拟数据刻意包含依赖事件的衰减机制，主要回答模型是否会利用时长。2018 时间戳缺 AM/PM，实验只在窗口内保留非递减、不跨 60 秒的差值。没有恢复完整绝对时钟。</p>")
    clean=load('validation_sensitivity')
    report.append(table(['2018 验证去重后重训','全量 AP','全量召回','全量误报','正间隔 AP'],
        [[k,val(st.mean(r['all']['ap'] for r in rows)),pct(st.mean(r['all']['recall'] for r in rows)),
          pct(st.mean(r['all']['far'] for r in rows)),val(st.mean(r['timed']['ap'] for r in rows))]
         for k in ('liquid','gru') for rows in [[r for r in clean if r['kind']==k]]]))
    report.append('<p>主矩阵沿用原源验证折，后期审计发现存在与训练重复的特征窗口。附加重训在无重复的 4,661 个 2018 验证窗口上早停，保留原目标域校准和测试。其他语料延续原早停分区，因此液态对照的直接验证以 2018 为主。</p>')
    report.append('<h2>HOIC 漏检复测</h2>')
    reserve=load('reserve_hoic')
    report.append(table(['同日未抽样窗口','阳性数','AP','召回','同文件误报','经验 ROC 1% 召回†'],
        [[k,rr[0]['n_pos'],val(avg(rr,'ap')),pct(avg(rr,'recall')),pct(avg(rr,'far')),
          pct(avg(rr,'empirical_recall_fpr01'))] for k in ['both','model_only','concentration','no_model','upper']
         for rr in [[r for r in reserve['rows'] if r['mode']==k]]]))
    report.append('''<p>† 经验 ROC 操作点读自本批标签，用于衡量可分性。实际报警使用 2 月 15 日的良性阈值，2018 年 2 月 21 日 HOIC 文件仅测试。额外窗口与主样本行号不重合，仍共享采集日，同时采用新特征集合和去重规则。上一轮 83,063 个 HOIC 的零召回是背景，不能据窗口数直接做配对比较。</p>
    <p>重复性单独评分的召回更高，误报也超过预算。以其他采集日已知攻击训练的分类器将 HOIC 排在本文件良性样本之前，但跨日阈值仍漏检。在回顾性同日校准子集中，检查通过保留的测试末段，已知攻击监督版可以恢复检出。在文件前五分之一只有约 11–12 个经过核验的良性完整窗口，无法用当前判决形式达到 1%。回顾性结果有同日早晚信息，不能外推成可部署的前瞻结果。</p>''')
    d=load('hoic_diagnostics')
    report.append(table(['监督方式','阈值参考','校准窗口','测试召回','测试误报'],
        [[source,name,f"{avg(z,'n_cal'):.0f}",pct(avg(z,'recall')),pct(avg(z,'far'))] for source in ('c17','c18')
         for name in ('external_day','verified_prefix','same_day_retrospective')
         for z in [[r for r in d if r['source']==source and r['calibration']==name and r['method']=='known']]]))
    report.append('<h2>跨域泛化</h2>')
    s=load('summary')
    primary=[r for r in s if r['kind']=='liquid' and r['mode']=='both' and r['transform']=='rank']
    means={(r['src'],r['target'],r['regime']):r for r in primary}
    report.append(table(['方向','源阈值下误报','目标阈值 AP','目标阈值召回 / 误报','目标秩 AP','目标秩召回 / 误报','目标校准数'],
        [[r['src']+' → '+r['target'],pct(r['far']),val(th['ap']),pct(th['recall'])+' / '+pct(th['far']),
          val(ad['ap']),pct(ad['recall'])+' / '+pct(ad['far']),int(ad['n_cal'])]
         for r in primary if r['regime']=='source_only' and r['src']!=r['target']
         for th in [means[r['src'],r['target'],'threshold_only']]
         for ad in [means[r['src'],r['target'],'target_rank']]]))
    ens=load('ensemble_summary')
    report.append(table(['跨来源平均','只换目标阈值 AP','目标秩 AP','目标秩召回','目标秩误报','共同校准数'],
         [[r['target'],val(next(a['ap'] for a in ens if a['target']==r['target'] and a['method']=='mean' and a['regime']=='threshold_only')),
           val(r['ap']),pct(r['recall']),pct(r['far']),int(r['n_cal'])]
          for r in ens if r['regime']=='target_rank' and r['method']=='mean']))
    report.append('''<p>均值、最小值、最大值集成都对齐各源的共同测试与阈值窗口，同一数据上可公平比较。附加实验按回应方向与前向负载为阈值分组。组样本不足时会增加漏检，结果见 conditional_summary.json。目标排序风险和报警阈值分别检验。只换阈值不会改变 AP。跨域合并不能消除采集器语义、文件分组及类别比例差异。</p>
    <h2>复现与投稿范围</h2><p>运行 scripts/reproduce_shift.ps1 可完整重跑，沿用 pytorchgpu11.7。查阅 audit_manifest.json 核对环境、输入和代码哈希、折间分离及 GPU 权重复算。代码中的 c17、c18、unsw、hikari、iot 为数据标识。五个训练种子共享采集数据，分块区间条件于现有文件和正常样本，未校正所有探索性比较。2018 的又一次检验使用原数据，不能替代独立站点前瞻验证。</p>
    <p>ICML 主会建议继续按 Application-driven 准备。可主张事件间衰减在受控间隔外推及当前 2018 分布上有贡献，同时报告其对同文件误报和跨域筛查的实际限制。方法构件有闭式连续时间网络与共形异常检测先例。完成外部站点及固定误报预算复核后再提出更广的泛化主张。作者须验证实验和披露生成式 AI 对问题设计、代码、统计及写作的协助。</p>
    <p><a href="https://icml.cc/Conferences/2027/ContributionTypes">ICML 2027 贡献类型</a> · <a href="https://www.nature.com/articles/s42256-022-00556-7">Hasani 等，闭式连续时间网络</a> · <a href="https://arxiv.org/abs/2402.10974">跨数据集流量检测研究</a> · <a href="https://zenodo.org/records/5111946">HIKARI 原始数据说明</a></p></main></body></html>''')
    c.html.write_text('\n'.join(report),encoding='utf-8')

if __name__=='__main__':main()

