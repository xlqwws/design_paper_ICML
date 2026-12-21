# coding: utf-8
"""Render the protocol, outcomes and limitations into a self-contained report."""
from pathlib import Path
import argparse,html,json
import numpy as np

def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{html.escape(str(x))}</th>' for x in headers)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join(f'<td>{html.escape(str(x))}</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'

def limit(x):return '—' if x is None else f'{x:.4f}'
def pct(x):return '—' if x is None else f'{100*x:.2f}%'
def ci(r,k):return '–'.join(pct(v) for v in r[k+'_ci']) if k+'_ci' in r else '—'

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True);p.add_argument('--input',type=Path,required=True)
    p.add_argument('--html',type=Path,required=True)
    a=p.parse_args()
    def load(s):return json.loads((a.out/(s+'.json')).read_text(encoding='utf-8'))
    cfg=load('frozen')
    commission=load('commissioned')
    audit=load('audit')
    base=load('results')
    tail=load('tail_results')
    flow=load('flow_budget_results')
    feedback=load('feedback_results')
    normal=load('iscx_normal_day')
    screen=load('hoic_flow_screen')
    def pick(rows,**kw):return [r for r in rows if all(r[k]==v for k,v in kw.items())]
    h=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>DL-VAE 前瞻回放与 1% 误报预算</title>
    <style>body{background:#edf2f3;margin:0;color:#142e40;font:16px/1.75 "Microsoft YaHei",sans-serif}main{max-width:1050px;background:white;margin:auto;padding:5% 6%}header{border-top:6px solid #00756c;padding-top:1em}h1{font-size:34px;line-height:1.2}h2{margin-top:2em;border-bottom:2px solid #bdd2d7;color:#17555c}aside{background:#fff3e5;border-left:4px solid #b65a2e;padding:.8em 1em}table{width:100%;border-collapse:collapse;font:14px/1.6 inherit;white-space:nowrap}.scroll{overflow-x:auto}td,th{text-align:right;padding:7px 10px;border-bottom:1px solid #dce8e9}th{background:#eef5f5}td:first-child,th:first-child{text-align:left}tr:nth-child(even){background:#f7fafb}a,strong{color:#06665d}code{overflow-wrap:anywhere}@media print{body{background:#fff}main{padding:0}h2{break-after:avoid}tr,aside{break-inside:avoid}}</style>
    <body><main><header><small>2026-12-10 · DL-VAE · 冻结验证</small><h1>1% 误报预算下的 HOIC 与跨采集回放</h1></header>
    <aside><strong>投稿评估</strong>　本轮冻结主方案没有同时达到实际 1% 误报和预设召回目标。跨域测试揭示凌晨良性样本不能代表白天。HOIC 复测揭示纯良性区间上的低误报会隐含大量混合区间内的良性流告警。</aside>
    <h2>可用的独立时间语料</h2>
    <p>ISCX IDS 2012 来自与 2018 不同的采集。当地本机副本含起止日期至秒，标签审计发现仅 2010-06-14 文件保留逐流 Normal/Attack。该文件包含 HTTP DoS 场景和正常背景。按已结束流的时刻排序，以 00:00–02:00 较早正常数据构建支持和参考，02:00–04:00 正常数据锁定阈值，04:00 后做时间留出。输入不含地址、端口、载荷、绝对时间或任何工作日指示。此为历史数据的前瞻式回放。6 月 16 日官方标为全天正常，选择本机能同时恢复起止时钟的两个分片，作为独立日误报审计。6 月 16 日没有用来估计召回。其他缺标签分片未用于计算二分类指标。<a href="https://www.unb.ca/cic/datasets/ids.html">UNB ISCX 2012 数据目录</a></p>
    <p>本机 HIKARI 缺绝对时间，BCCC-Darknet 时间格式混合且标签是网络类型，CIC-EncryptedTraffic 本地标签是应用类别。这些文件不能直接提供所需的攻击检测前瞻验收。CSE-CIC-IDS2018 HOIC 标签齐全，但本机导出时钟缺上午和下午。以 12 小时时钟折叠重建，并按日期留出。去掉超出折叠钟面边界的结束记录。HOIC 日期在前两轮已经研究过，这里用于固定方案的同档案跨日复测。该文件不能确认真实日内次序或延迟。<a href="https://www.unb.ca/cic/datasets/ids-2018.html">UNB 2018 采集日期与场景</a></p>
    <h2>模型和锁定过程</h2>
    <p>对已结束记录按 10 秒分桶，计算流数、包数、字节数、单向比例和流时长分布。液态 VAE 读取此前七个区间预测当前区间，区间内的空时段保留在序列。三尺度活动证据只使用当前与此前 20 和 70 秒。源日 2 月 14 日拟合，2 月 15 日按不重叠三段验证、估计证据参考及校准阈值。源日采用折叠钟面分段，同日三段的物理时间先后无法确认。独立 ISCX 依真实时钟先校准后验证。将两个采集器的包和字节统计视作可比较的低级字段，字段定义差异仍可能影响结果。组合平均活动与预测证据。在外部测试标签加入之前冻结代码、源权重和策略，将各日的分数与告警先写入记录。</p>
    <p>主操作点是 α=0.005 的保守 split conformal，预留到 1% 实际预算的余量。α=0.01 作并列比较。最小 p 值不支持目标时不报警。另一预先锁定操作点取相同区间阈值与正常流权重经验分位数的较大者。时序偏移下按实测误报判断。区间级误报使用完全良性的活跃区间，流级误报包括混合区间内每条正常流。模型向整个区间发出的告警会继承到该区间的全部流。两者分别报告。</p>''']
    h.append(table(['阈值参考','拟合支持区间','证据参考区间','最终阈值区间'],
         [[k,z['fit'],z['reference'],z['calibration']] for k,z in commission.items()]))
    h.append('<h2>冻结主结果</h2>')
    cols=['活跃区间','阳性区间','区间 AP','区间误报','区间召回','流误报','流召回','HOIC 流召回']
    h.append(table(['时间留出','参考','操作点']+cols,
        [[r['day'],r['commission'],r['policy'],r['active'],r['positive'],limit(r.get('ap')),pct(r['far']),pct(r['recall']),
          pct(r['flow_far']),pct(r['flow_recall']),pct(r['hoic_recall'])] for r in base if r['method']=='liquid_activity']))
    ir=pick(base,day='iscx',commission='source',method='liquid_activity',policy='nominal')[0]
    roc=pick(base,day='21-02-2018',commission='source',method='liquid_activity',policy='nominal')[0]
    h.append(f"<p>源阈值下 ISCX 的区间召回仅 {pct(ir['recall'])}，流召回 {pct(ir['flow_recall'])}，由一个阳性区间贡献。区间召回的 95% 十分钟块重采样区间为 {ci(ir,'recall')}。HOIC 日组合方案的区间 AP 为 {limit(roc['ap'])}，活动基线 AP 为 {limit(pick(base,day='21-02-2018',commission='source',method='activity',policy='nominal')[0]['ap'])}。HOIC 的组合名义 1% 操作点实际区间误报为 {pct(roc['far'])}，95% 区间为 {ci(roc,'far')}。稀有事件与少量采集日限制外推。区间块重采样不刻画跨站点不确定性。</p>")
    h.append(table(['α=0.005 对照','2018 HOIC AP','HOIC 流召回','ISCX 目标 AP','ISCX 目标区间误报','ISCX 目标流误报'],
      [[m,limit(hh[0]['ap']),pct(hh[0]['hoic_recall']),limit(ii[0]['ap']),pct(ii[0]['far']),pct(ii[0]['flow_far'])]
       for m in ['liquid_activity','liquid','gru','point','activity']
       for hh in [pick(base,day='21-02-2018',method=m,policy='conservative')]
       for ii in [pick(base,day='iscx',commission='target',method=m,policy='conservative')]]))
    h.append('<h2>阈值可迁移性与混合区间</h2>')
    h.append(table(['附加锁定流预算','参考','区间误报','流误报','区间召回','HOIC 流召回'],
       [[r['day'],r['commission'],pct(r['far']),pct(r['flow_far']),pct(r['recall']),pct(r['hoic_recall'])]
        for r in flow if r['day'] in ('iscx','21-02-2018') and r['method']=='liquid_activity']))
    h.append(table(['ISCX 6 月 16 日，α=0.005','参考','活跃区间','区间误报','流误报'],
      [[r['method'],r['commission'],r['active'],pct(r['far']),pct(r['flow_far'])] for r in normal['results']
       if r['method'] in ('liquid_activity','liquid','activity') and r['policy']=='conservative']))
    h.append('''<p>冻结后识别到秩证据饱和，出现大量极端值打平。随后保留权重，用仅在正常参考上拟合的上 10% 指数尾外推，作为探索性修正。HOIC 的高召回出现在混合区间，不能记作逐流低误报突破。以下所有修改使用了已看过冻结结果的档案，尚无独立验收。</p>''')
    h.append(table(['探索性尾部外推','参考','方法','区间 AP','区间误报','流误报','区间召回','HOIC 流召回'],
       [[r['day'],r['commission'],r['method'],limit(r['ap']),pct(r['far']),pct(r['flow_far']),pct(r['recall']),pct(r['hoic_recall'])]
        for r in tail if r['day'] in ('iscx','21-02-2018') and r['method'] in ('liquid_activity','activity') and r['policy']=='nominal']))
    h.append(table(['HOIC 逐流探索性筛查','名义 α','实际流误报','HOIC 流召回','HOIC AP','同测试流误报≤1% ROC 召回†'],
       [[r['method'],r['alpha'],pct(r['far']),pct(r['hoic_recall']),limit(r['ap_hoic']),pct(r['hoic_oracle_recall'])]
        for r in screen['results']]))
    h.append('<p>逐流筛查复用上一轮的已知攻击监督 MLP，以 2 月 15 日确认良性流校准。2 月 21 日共有 1,048,575 条可用流，含 686,012 条 HOIC。等权组合在 α=0.005 时有高召回，但是将 α 改为 0.01 后误报跳变到 78.59%。结果依赖于阈值位置与饱和、重复分数的相互作用，需要新的时间序列验收。† 经验 ROC 用测试标签读取，只提供事后可分性参考。</p>')
    h.append(table(['ISCX 延迟良性复核','延迟分钟','区间误报','区间召回','流误报','流召回'],
       [[r['method'],r['delay_minutes'],pct(r['far']),pct(r['recall']),pct(r['flow_far']),pct(r['flow_recall'])]
        for r in feedback if r['score']=='finite' and r['method'] in ('liquid_activity','activity')]))
    h.append(f'''<p>模拟完美人工复核后，30 或 60 分钟前的正常标签每 10 分钟更新阈值，回看 2 小时。低于 200 样本回退凌晨阈值。该条件依赖能确认所有历史正常区间的流程，现场反馈和成本尚未验证。</p>
    <h2>ICML 2027 判断与复现</h2>
    <p>冻结门槛要求实际误报≤1%，HOIC 流召回≥20%，外部有至少 50 个阳性区间，且区间召回比同阈值预算的活动基线高至少 5 个百分点。外部样本量达标。冻结主方案没有通过性能门槛。本轮证据支持以采集偏移、校准时段和告警单位为核心的应用驱动研究。还需要未见站点验证和强逐流基线，才能主张可部署的低误报改进。<a href="https://icml.cc/Conferences/2027/ContributionTypes">ICML 2027 贡献类型</a></p>
    <p>已有 RTX 3060 Laptop GPU、PyTorch 1.13.1、CUDA 11.7。固定训练 15 份权重，重放 {audit['replayed_score_ledgers']} 组核心分数与判决，最大误差 {audit['max_abs_error']:.3g}。完整实验入口为 scripts/reproduce_prospective.ps1。审计报告保存代码、模型、输入与预处理哈希。需在投稿中据实披露生成式 AI 辅助设计、编码、运行、统计和报告，并由作者审核。不要上传本机可识别文件路径和原始数据。</p></main></body></html>''')
    a.html.write_text('\n'.join(h),encoding='utf-8')
if __name__=='__main__':main()

