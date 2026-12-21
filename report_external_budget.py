# coding: utf-8
"""Standalone Chinese research report for the locked and exploratory experiments."""
import argparse
import html
import json
from pathlib import Path
import statistics as st

def table(h,rows):
    def cells(r,t):return ''.join(f'<{t}>{html.escape(str(x))}</{t}>' for x in r)
    return '<div class="scroll"><table><thead><tr>'+cells(h,'th')+'</tr></thead><tbody>'+''.join('<tr>'+cells(r,'td')+'</tr>' for r in rows)+'</tbody></table></div>'

def pct(x,digits=2):return '—' if x is None else f'{100*x:.{digits}f}%'
def number(x):return '—' if x is None else f'{x:.4f}'
def ci(a):return '–'.join(pct(x) for x in a)
def select(rows,**kw):return [r for r in rows if all(r[k]==v for k,v in kw.items())]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--external',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--lock',type=Path,required=True);ap.add_argument('--html',type=Path,required=True)
    a=ap.parse_args()
    def load(root,name):return json.loads((root/(name+'.json')).read_text(encoding='utf8'))
    frozen=load(a.external,'frozen_results')
    compare=load(a.out,'summary')
    paired=load(a.out,'paired')
    sensitivity=load(a.external,'clock_sensitivity')
    feedback=load(a.external,'feedback')
    replay=load(a.out,'context_replay')
    oneclass=load(a.out/'oneclass','results')
    audit=load(a.out,'budget_audit')
    lock=load(a.lock,'freeze')
    names=dict(portmap='CIC-DDoS2019 Portmap',udplag='CIC-DDoS2019 UDP-Lag',insdn='UCD InSDN',
               **{'21-02-2018':'2018 HOIC','22-02-2018':'2018 02-22','28-02-2018':'2018 02-28'})
    ext=('portmap','insdn','udplag')
    models=['flow_bce','flow_tail','flow_tail_static','flow_tail_gru','flow_tail_context','flow_bce_context',
            'flow_tail_uncapped','boosted_flow_context','logistic_flow_context','current_rate']
    primary=[r for r in compare if r['dataset'] in ext and r['method']=='flow_tail_context' and r['policy']=='target_past']
    passed=all(r['within']==5 and r['recall']>=.2 for r in primary)
    h=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>DL-VAE 外部验证与流级误报</title>
<style>body{margin:0;background:#edf1f5;color:#183044;font:16px/1.75 "Microsoft YaHei",sans-serif}main{max-width:1120px;padding:4% 5%;margin:auto;background:white}header{border-top:6px solid #18786f;padding-top:1em}small{color:#4d686d}h1{font-size:34px;line-height:1.25}h2{border-bottom:2px solid #bed6db;padding-bottom:.2em;margin-top:2em;color:#174351}aside{background:#eef6f4;border-left:4px solid #18786f;padding:10px 18px}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}td,th{text-align:right;padding:7px 9px;border-bottom:1px solid #dce7ea}td:first-child,th:first-child{text-align:left}th{background:#eaf3f5}tr:nth-child(even){background:#f6f9fa}a{color:#075e59}summary{cursor:pointer;font-weight:bold}p a{margin-right:12px}@media print{body{background:white}main{padding:0}tr{break-inside:avoid}h2{break-after:avoid}}</style>
<body><main><header><small>2026-12-10 · ICML 2027 · 冻结外部验证</small><h1>逐流 DDoS 检测能否稳定控制 1% 误报？</h1></header>''']
    message='达到预设召回和误报门槛，仍需同访问条件基线优势及新的独立采集确认。' if passed else '冻结旧版与优化版均未证明在不同外部捕获中稳定达到预设低误报目标。'
    h.append(f'<aside><strong>投稿判断</strong>　{message} 应用驱动方向与问题相符。本文实验门槛是研究验收条件，录用仍由正式评审决定。</aside>')
    h.append('''<h2>独立捕获、时钟与固定策略</h2>
<p>本地 CICIDS2018 HOIC 已用于开发。未用的 CIC-DDoS2019 Portmap (反射类) 和 UDP-Lag (不同机制) 含完整、可排序的日期时钟和逐流标签，与 HOIC 共享 CIC 且仍是独立捕获。原 CSV 的 ISO 日期照原样保留，不从归档目录推断时区或真实日历。UCD InSDN 是跨实验室测试，含正常、OVS 和 Metasploitable 三个导出文件。绝大多数正常文件流的时间精度只有分钟。DDoS 与正常标签按文件分布，跨站点成绩可能利用采集流程差异。5G O-RAN 下载后核对到公开聚合表缺绝对流起止时钟，因而排除。<a href="https://www.unb.ca/cic/datasets/ddos-2019.html">CIC 原始说明</a><a href="https://huggingface.co/datasets/baalajimaestro/CICDDoS2019/tree/1b3677e/03-11">固定归档</a><a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC11253008/">InSDN 数据可用性</a><a href="https://zenodo.org/records/18923275">5G O-RAN 文件</a></p>
<p>冻结原有五个 MLP 及 16 维中秩特征，使用校准期的中位数和 IQR 对齐平均分类分数与完成流数证据，等权相加。保留原 α=0.005 阈值和严格大于判决。外部第一段取早 20% 持续时间，测试仅用后续良性和指定 DDoS 流。InSDN 用正常文件的起止范围确定公共日期切点。其他攻击标签保留于时间计数，但排除在主二分类分母之外。辅助目标校准只使用切点前已核实良性流，没有重训权重或重算中位数。</p>''')
    h.append(f'<p>开发日校准样本 {lock["n_cal"]:,} 条，阈值 {lock["threshold"]:.12f}。GPU 复算校准分数与存档逐元素一致。</p>')
    h.append(table(['捕获','校准时间边界（本地表时钟）','早期良性','后续良性','后续 DDoS','原始文件 SHA-256 前 12 位'],
        [[names[k],j['timestamp_cut_label'],j['benign_earlier'],j['benign_later'],j['ddos_later'],j['archive_sha256'][:12]]
         for k in ext for j in [load(a.external/'prepared',k+'_audit')]]))
    h.append('<h2>冻结模型的实际预算</h2>')
    h.append(table(['捕获','阈值来源','误报数','命中数','实测流级误报','实测召回','误报≤1%时已实现召回','测试 ROC 上限†'],
         [[names[r['dataset']],r['policy'],r['fp'],r['tp'],pct(r['far'],3),pct(r['recall']),pct(r['recall_at_budget']),
           pct(r['empirical_roc_at_fpr1'])] for r in frozen]))
    h.append('<p>† 用测试标签读取经验 ROC，只诊断排序潜力。实际报警不使用这条阈值。逐流标签在同一攻击会话内相关，按同文件 5 分钟块重采样。若正类仅集中于一两个块，召回区间会很宽，也无法据流数声称有大量独立事件。</p>')
    h.append(table(['捕获、源阈值','误报块区间','召回块区间','时间块数'],
        [[names[r['dataset']],ci(r['far_ci']),ci(r['recall_ci']),r['blocks']] for r in frozen if r['policy']=='source_lock']))
    h.append(table(['时钟与计数对照','分数','实际流级误报','召回','诊断上限'],
        [[names[r['dataset']],r['method'],pct(r['far'],3),pct(r['recall']),pct(r['empirical_roc_at_fpr1'])]
         for r in sensitivity]))
    h.append('<p>一分钟计数对照把每分钟总流数除以 6 以匹配 10 秒尺度。UCD 上单用计数即可取得接近冻结版的召回。标签分文件、时间聚合和流量强度因此是主要混杂。接近 100% 的召回可以作为该协议下的实测结果，无法归因为逐流识别能力。Portmap 的测试 ROC 在改成一分钟计数后显著变差，说明不能用统一粗粒度填补所有站点的时钟分辨率。跨采集器的时间策略应作为独立消融变量。</p>')
    h.append(table(['延时良性复核（假设）','分钟','实际流级误报','实际召回','达预算召回'],
        [[names[r['dataset']],r['delay_minutes'],pct(r['far']),pct(r['recall']),pct(r['recall_at_budget'])] for r in feedback]))
    h.append('''<h2>结构优化及可检验贡献</h2>
<p>将原来的固定等权流量加分改成有界时序修正。流级编码器输出逐流基准 logit b(x)。液态 VAE 用已结束的 60 秒区间预测当前区间，预测误差与当前、历史聚合量进入上下文支路 h(c)。最终分数为 b(x) + 0.75 sigmoid(g(x)) tanh(h(c))。固定流特征后，任意上下文最多改变 0.75 个 logit，两段上下文的分数差至多 1.5。若 |b−τ|&gt;0.75，任意上下文都无法改变固定阈值 τ 的判决。这由 sigmoid 值域 [0,1] 与 tanh 值域 [−1,1] 直接得到。它限定依赖性，误报控制还依赖阈值和分布。</p>
<p>另在二元交叉熵上加入正类与批内得分最高 5% 良性流的配对 softplus 损失。高尾配对优化是低误报排序的训练代理，已有部分 AUC 优化先例。训练仅使用 2018 年 2 月 14–15 日已标注流，排除 HOIC。2 月 16 日留出分段做验证与阈值。各目标同样校准窗口、相同信息访问、固定参数。2 月 21 日 HOIC 为开发诊断，22 日及 28 日仅作同语料检查。外部数据的冻结旧版结果已知，因此新结构的对比仍属探索性。<a href="https://proceedings.mlr.press/v28/narasimhan13.html">部分 AUC 训练先例</a><a href="https://escholarship.org/uc/item/2996c8m6">Neyman–Pearson 校准先例</a></p>''')
    h.append(table(['捕获','模型','阈值来源','通过1%种子','平均误报','平均召回','全种子达预算的召回','排序上限†'],
      [[names[r['dataset']],r['method'],r['policy'],f"{r['within']}/{r['seeds']}",pct(r['far']),pct(r['recall']),
        pct(r['recall_at_budget']),pct(r['empirical_roc_at_fpr1'])] for r in compare
       if r['dataset'] in ext and r['method'] in ['flow_tail_context','flow_tail','flow_tail_gru','boosted_flow_context','current_rate']]))
    h.append('<details><summary>各组件消融与所有操作点</summary>'+table(['捕获','模型','操作点','通过种子','平均误报','平均召回','预算内召回','排序上限'],
        [[names[r['dataset']],r['method'],r['policy'],f"{r['within']}/{r['seeds']}",pct(r['far']),pct(r['recall']),
          pct(r['recall_at_budget']),pct(r['empirical_roc_at_fpr1'])] for r in compare])+'</details>')
    h.append(table(['目标早期校准配对','对照','Δ误报与95%区间（百分点）','Δ召回与95%区间（百分点）','双方均满足预算','阳性/良性块'],
      [[names[r['dataset']],r['against'],' / '.join(f'{xi*100:+.2f}' for xi in r['far_diff']),
        ' / '.join(f'{xi*100:+.2f}' for xi in r['recall_diff']),str(r['both_under_budget']),
        str(r['positive_blocks'])+'/'+str(r['benign_blocks'])] for r in paired if r['policy']=='target_past']))
    h.append('<p>配对差为完整方案减去对照。同一时间块内对所有模型同步重采样。此处为条件 95% 区间，没有把五个训练种子计为五次独立采集，也没有对探索性比较作全局多重校正。若对照与完整模型实际误报不同，不能把召回差归因于同预算优势。逻辑回归达迭代上限，主要强基线是梯度提升树。60 秒上下文仅用切点前已结束的完整区间参与校准，UDP-Lag 因此额外排除 18 条校准流。</p>')
    h.append(table(['只用良性训练的额外对照','模型','校准方式','通过预算种子','平均误报','平均召回','诊断上限'],
        [[names[x],m,p,sum(r['far']<=.01 for r in rr),pct(st.mean(r['far'] for r in rr)),
          pct(st.mean(r['recall'] for r in rr)),pct(st.mean(r['empirical_roc_at_fpr1'] for r in rr))]
         for x in ext for p in ('source_only','target_past') for m in ('vae','knn','combined')
         for rr in [select(oneclass,dataset=x,method=m,policy=p)]]))
    h.append('<p>普通逐流 VAE 与 12 近邻证据只使用源良性训练。目标早期良性按 35%/29%/36% 分给参考坐标、评分尾部参考和阈值，三者按完成时间互斥。这个阶段属于看过冻结版及初始消融后追加的开放集诊断。</p>')
    h.append(table(['有界修正回放','上下文条件','实际误报','实际召回','判决可认证的比例'],
      [[names[x],k,pct(st.mean(r['far'] for r in sub)),pct(st.mean(r['recall'] for r in sub)),
        pct(st.mean(r['guaranteed_margin_fraction'] for r in sub))]
       for x in ext for k in ('observed','anchor','shuffled_context')
       for sub in [select(replay['results'],dataset=x,condition=k)]]))
    h.append(f'''<h2>复现与录用判断</h2><p>核验 {audit['frozen_results']} 个冻结操作点、{audit['trained_results']} 个训练模型操作点和 {audit['baselines']} 个经典基线操作点，另跑 {len(oneclass)} 个只用良性训练的对照操作点。模型权重复算最大分数差 {replay['max_replay_error']:.3g}。已有 PyTorch 1.13.1 与 CUDA 11.7 运行，GPU 为 RTX 3060 Laptop。独立粗时钟测试与同类新捕获已加入，未找到新的同工具 HOIC 且带完整时钟的独立捕获。独立站点仅有一处、正常与攻击采集分离，以及实验看到冻结旧版结果后才设计新结构，均限制主张。复现脚本为 scripts/reproduce_external_budget.ps1。逐流分数、阈值、标签分母和模型哈希保存在本机项目。</p>
<p>建议以新的混流站点和一次性阈值验收作为投稿前提，在固定 1% 实测误报范围内报告按站点及攻击族的差值，并优先对比计数和等信息访问的梯度提升树。作者需核对原始数据协议及证明，并按 ICML 规则披露生成式 AI 参与。<a href="https://icml.cc/Conferences/2027/ContributionTypes">ICML 2027 贡献类型</a><a href="https://icml.cc/Conferences/2027/CallForPapers">ICML 2027 征稿</a></p></main></body></html>''')
    a.html.write_text('\n'.join(h),encoding='utf8')
if __name__=='__main__':main()

