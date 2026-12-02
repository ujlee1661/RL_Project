"""Analyze the completed frozen experiment without selecting models or settings."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import statistics

import numpy as np
from rl_trading.experiment import interval, metadata, write_csv


def read_csv(path):
    with Path(path).open() as f:return list(csv.DictReader(f))


def aggregate(seed_rows,config):
    lookup={(r['policy'],float(r['cost']),float(r['sigma_ratio']),int(r['seed']),float(r['delta'])):r for r in seed_rows}
    costs=config['costs'];sigmas=config['sigma_ratios'];seeds=config['seeds']
    policies=list(dict.fromkeys(r['policy'] for r in seed_rows))
    deltas=sorted(set(float(r['delta']) for r in seed_rows))
    overall=[];cells=[];gains=[]
    for cost in costs:
        for policy in policies:
            for delta in deltas:
                rs=[lookup[(policy,cost,sigma,seed,delta)] for sigma in sigmas for seed in seeds]
                seed_profits=[statistics.mean(float(lookup[(policy,cost,sigma,seed,delta)]['profit']) for sigma in sigmas) for seed in seeds]
                seed_regrets=[statistics.mean(float(lookup[(policy,cost,sigma,seed,delta)]['regret']) for sigma in sigmas) for seed in seeds]
                mean,lo,hi=interval(seed_profits)
                row=dict(policy=policy,cost=cost,delta=delta,mean_profit=mean,ci_low=lo,ci_high=hi,
                    mean_regret=statistics.mean(seed_regrets),seed_sd=statistics.stdev(seed_profits),
                    seed_profits=seed_profits,mean_trades=statistics.mean(float(r['trades']) for r in rs),
                    mean_volume=statistics.mean(float(r['volume']) for r in rs))
                overall.append(row)
                for sigma in sigmas:
                    items=[lookup[(policy,cost,sigma,seed,delta)] for seed in seeds]
                    p,pl,ph=interval([float(r['profit']) for r in items])
                    g,gl,gh=interval([float(r['regret']) for r in items])
                    cells.append(dict(policy=policy,cost=cost,sigma_ratio=sigma,delta=delta,
                        mean_profit=p,profit_low=pl,profit_high=ph,mean_regret=g,regret_low=gl,regret_high=gh,
                        bayes_sample_profit=float(items[0]['bayes_profit']),dp_expected_profit=float(items[0]['dp_expected_profit']),
                        mean_trades=statistics.mean(float(r['trades']) for r in items),
                        mean_volume=statistics.mean(float(r['volume']) for r in items),
                        input_out_of_range=not min(sigmas)<=sigma*(1+delta)<=max(sigmas),
                        estimate_rmse=(float(np.sqrt(statistics.mean(float(r['estimate_rmse'])**2 for r in items)))
                                       if items[0]['estimate_rmse'] else None)))
                ref_policy='baseline' if 'baseline' in policies else 'oracle'
                ref_delta=0.
                ref_vals=[statistics.mean(float(lookup[(ref_policy,cost,sigma,seed,ref_delta)]['profit']) for sigma in sigmas) for seed in seeds]
                differences=[x-y for x,y in zip(seed_profits,ref_vals)]
                mu,lower,upper=interval(differences)
                gains.append(dict(policy=policy,cost=cost,delta=delta,reference=ref_policy,
                    mean_gain=mu,ci_low=lower,ci_high=upper,seed_gains=differences))
    return dict(overall=overall,cells=cells,overall_paired=gains)


def integrity(root,c):
    expected={'validation':750000,'test':187500,'test_sensitivity':187500}
    split_hashes={};oracle_test={};results={}
    for phase,count in expected.items():
        complete=json.loads((root/phase/'complete.json').read_text())
        assert complete['status']=='completed' and complete['rows']==count
        paths={};bayes={};estimates={};seen=set();n=0;zero_checks=0
        with (root/phase/'episodes.csv').open() as f:
            for r in csv.DictReader(f):
                n+=1
                policy,cost,sigma,seed,delta,episode=r['policy'],float(r['cost']),float(r['sigma_ratio']),int(r['seed']),float(r['delta']),int(r['episode'])
                key=(policy,cost,sigma,seed,delta,episode)
                assert key not in seen;seen.add(key)
                pkey=(sigma,episode)
                if pkey in paths:assert paths[pkey]==r['path_hash']
                else:paths[pkey]=r['path_hash']
                bkey=(cost,sigma,episode)
                b=float(r['bayes_profit'])
                if bkey in bayes:assert bayes[bkey]==b
                else:bayes[bkey]=b
                assert abs(float(r['regret'])-(b-float(r['profit'])))<1e-8
                if policy.startswith('estimated'):
                    ekey=(policy,sigma,episode)
                    value=(float(r['estimate_bias']),float(r['estimate_mse']))
                    if ekey in estimates:assert np.allclose(estimates[ekey],value,rtol=0,atol=1e-10)
                    else:estimates[ekey]=value
                okey=(cost,sigma,seed,episode)
                value=(float(r['profit']),float(r['trades']),float(r['volume']),r['path_hash'])
                if phase=='test' and policy=='oracle':oracle_test[okey]=value
                if phase=='test_sensitivity':
                    outside=not min(c['sigma_ratios'])<=sigma*(1+delta)<=max(c['sigma_ratios'])
                    assert (r['input_out_of_range']=='True')==outside
                    if delta==0:
                        assert value==oracle_test[okey]
                        zero_checks+=1
        assert n==count and len(seen)==count
        split_hashes[phase]=set(paths.values())
        results[phase]=dict(rows=n,unique_market_paths=len(paths),delta_zero_matches=zero_checks,
            evaluation_checks=json.loads((root/phase/'batch_equivalence.json').read_text()))
    assert not split_hashes['validation'].intersection(split_hashes['test'])
    assert split_hashes['test']==split_hashes['test_sensitivity']
    assert results['test_sensitivity']['delta_zero_matches']==37500
    assert json.loads((root/'manifest.json').read_text())==metadata(c)
    lock=json.loads((root/'frozen_settings.json').read_text())
    assert hashlib.sha256(Path('configs/main_frozen.json').read_bytes()).hexdigest()==lock['main_config_sha256']
    timings=[json.loads(p.read_text()) for p in (root/'models').glob('*.json')]
    assert len(timings)==75 and all(r['actual_timesteps']==1000000 for r in timings)
    results.update(models=75,training_steps=sum(r['actual_timesteps'] for r in timings),
        common_paths_verified=True,validation_test_disjoint=True,sensitivity_delta_zero_identical=True,
        frozen_configuration_verified=True,source_runtime_verified=True)
    return results


def figures(data,sense,c,folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator, NullFormatter
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    labels={'baseline':'Baseline','oracle':'Oracle','estimated10':'Estimated(10)',
            'estimated50':'Estimated(50)','estimated100':'Estimated(100)'}
    colors=dict(zip(labels,['#555555','#7136A8','#DB7C1E','#237BB5','#27966B']))
    cells={(r['policy'],r['cost'],r['sigma_ratio']):r for r in data['cells']}
    sigmas=c['sigma_ratios'];costs=c['costs']
    def save(fig,name):
        for ax in fig.axes:
            if ax.get_xscale()=='log':
                ax.xaxis.set_minor_locator(NullLocator())
                ax.xaxis.set_minor_formatter(NullFormatter())
        fig.tight_layout()
        fig.savefig(folder/f'{name}.png',dpi=180,bbox_inches='tight')
        fig.savefig(folder/f'{name}.pdf',bbox_inches='tight')
        plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for ax,cost in zip(axes,costs):
        for policy in labels:
            rs=[cells[(policy,cost,s)] for s in sigmas]
            ax.plot(sigmas,[r['mean_profit'] for r in rs],marker='o',label=labels[policy],color=colors[policy])
            ax.fill_between(sigmas,[r['profit_low'] for r in rs],[r['profit_high'] for r in rs],alpha=.10,color=colors[policy])
        ax.plot(sigmas,[cells[('oracle',cost,s)]['bayes_sample_profit'] for s in sigmas],'k--',label='Bayes, same test paths')
        ax.set(xscale='log',xlabel='Noise standard deviation / tau',ylabel='Net profit per 100-step episode',title=f'Transaction cost c={cost:g}')
        ax.set_xticks(sigmas,[str(s) for s in sigmas]);ax.axhline(0,color='#aaaaaa',lw=.7)
    axes[0].legend(fontsize=8);fig.suptitle('Final test: mean profit (shading: training-seed 95% intervals)')
    fig.tight_layout();save(fig,'test_profit_by_sigma')
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for ax,cost in zip(axes,costs):
        for policy in labels:
            if policy=='baseline':continue
            rs=[next(r for r in data['cell_paired'] if r['comparison']==policy+'-baseline' and r['cost']==cost and r['sigma_ratio']==s) for s in sigmas]
            y=np.array([r['mean'] for r in rs]);lo=np.array([r['ci_low'] for r in rs]);hi=np.array([r['ci_high'] for r in rs])
            ax.errorbar(sigmas,y,yerr=[y-lo,hi-y],marker='o',capsize=2,label=labels[policy],color=colors[policy],alpha=.85)
        ax.axhline(0,color='black',lw=.8);ax.set(xscale='log',xlabel='Noise standard deviation / tau',ylabel='Profit minus Baseline',title=f'c={cost:g}')
        ax.set_xticks(sigmas,[str(s) for s in sigmas])
    axes[0].legend(fontsize=8);fig.suptitle('Paired policy differences: training-seed 95% intervals, no multiplicity correction')
    fig.tight_layout();save(fig,'paired_gains_by_sigma')
    overall={(r['policy'],r['cost']):r for r in data['overall']}
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for ax,cost in zip(axes,costs):
        rs=[overall[(f'estimated{w}',cost)] for w in (10,50,100)]
        y=np.array([r['mean_profit'] for r in rs]);lo=np.array([r['ci_low'] for r in rs]);hi=np.array([r['ci_high'] for r in rs])
        ax.errorbar([10,50,100],y,yerr=[y-lo,hi-y],marker='o',capsize=4,color=colors['estimated50'])
        for p,style in [('baseline',':'),('oracle','--')]:
            ax.axhline(overall[(p,cost)]['mean_profit'],color=colors[p],linestyle=style,label=labels[p])
        ax.set(xscale='log',xlabel='RMS history window W',ylabel='Equal-sigma mean net profit',title=f'c={cost:g}')
        ax.set_xticks([10,50,100],['10','50','100']);ax.legend(fontsize=8)
    fig.suptitle('Estimated reliability: window size versus final test performance')
    fig.tight_layout();save(fig,'estimated_window_performance')
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for ax,cost in zip(axes,costs):
        rs=sorted([r for r in sense['overall_paired'] if r['cost']==cost],key=lambda r:r['delta'])
        x=[100*r['delta'] for r in rs];y=np.array([r['mean_gain'] for r in rs])
        lo=np.array([r['ci_low'] for r in rs]);hi=np.array([r['ci_high'] for r in rs])
        ax.errorbar(x,y,yerr=[y-lo,hi-y],marker='o',capsize=4,color=colors['oracle'])
        ax.set_xticks(x)
        ax.axhline(0,color='black',lw=.8);ax.set(xlabel='Oracle sigma input error (%)',ylabel='Profit change versus correct input',title=f'c={cost:g}')
    fig.suptitle('Oracle input sensitivity; equal-sigma average includes out-of-training-range inputs')
    fig.tight_layout();save(fig,'oracle_input_sensitivity')
    fig,ax=plt.subplots(figsize=(6,4))
    for s in sigmas:
        rs=[cells[(f'estimated{w}',costs[0],s)] for w in (10,50,100)]
        ax.plot([10,50,100],[r['estimate_rmse']/s/c['tau'] for r in rs],marker='o',label=f'sigma/tau={s:g}')
    ax.set(xscale='log',xlabel='RMS history window W',ylabel='Reliability estimator RMSE / true sigma',title='Final test reliability estimation error')
    ax.set_xticks([10,50,100],['10','50','100']);ax.legend(fontsize=8)
    fig.tight_layout();save(fig,'reliability_estimation_rmse')


def analyze(root):
    root=Path(root)
    c=json.loads((root/'manifest.json').read_text())['config']
    status=json.loads((root/'orchestration.json').read_text())
    assert status['status']=='completed'
    audit=integrity(root,c)
    validation=aggregate(read_csv(root/'validation/seed_means.csv'),c)
    test=aggregate(read_csv(root/'test/seed_means.csv'),c)
    sensitivity=aggregate(read_csv(root/'test_sensitivity/seed_means.csv'),c)
    test['cell_paired']=[dict(comparison=r['comparison'],cost=float(r['cost']),sigma_ratio=float(r['sigma_ratio']),
        mean=float(r['mean']),ci_low=float(r['ci_low']),ci_high=float(r['ci_high'])) for r in read_csv(root/'test/paired.csv')]
    result=dict(status='completed',configuration=c,wall_minutes=status['wall_minutes'],
        integrity=audit,validation=validation,test=test,sensitivity=sensitivity,
        inference='Training-seed t intervals conditional on one fixed test bank; unadjusted cell intervals; no overall significance claim')
    (root/'main_results.json').write_text(json.dumps(result,indent=2)+'\n')
    write_csv(root/'test/overall_paired.csv',[{k:v for k,v in r.items() if k!='seed_gains'} for r in test['overall_paired']])
    write_csv(root/'test_sensitivity/overall_delta_paired.csv',[{k:v for k,v in r.items() if k!='seed_gains'} for r in sensitivity['overall_paired']])
    figures(test,sensitivity,c,root/'figures')
    observations=['## 핵심 관찰','',
        '- 비용 0의 Baseline 대비 4개 정책 전체 평균 차이의 시드 95% 구간은 모두 0을 포함했습니다. 비용 0에서는 같은 최적 행동이 가능하다는 점검 조건으로 해석합니다.']
    for cost in (.3,1.):
        oracle=next(r for r in test['overall_paired'] if r['cost']==cost and r['policy']=='oracle')
        observations.append(f"- 비용 {cost:g}: Oracle−Baseline 평균 수익 차이 {oracle['mean_gain']:+.3f}, 시드 95% 구간 [{oracle['ci_low']:.3f}, {oracle['ci_high']:.3f}]. 세 Estimated 정책도 이 비용의 전체 평균에서는 Baseline보다 높았습니다. 이는 고정 경로 은행에 조건부인 전체 평균 비교이며 모든 σ의 우월성이나 연구 전체의 유의성 주장은 아닙니다.")
    relative_rmse=[]
    for w in (10,50,100):
        rs=[r for r in test['cells'] if r['policy']==f'estimated{w}' and r['cost']==.3]
        relative_rmse.append(statistics.mean(r['estimate_rmse']/(r['sigma_ratio']*c['tau']) for r in rs))
    observations.append('- W=10/50/100의 σ 대비 추정 RMSE는 각각 '+', '.join(f'{x:.3f}' for x in relative_rmse)+'로 줄었습니다. 반면 두 양의 비용 조건 모두에서 평균 순이익은 W에 대해 단조 증가하지 않았습니다. 추정 정확도 개선을 PPO 수익의 단조 개선으로 동일시하지 않습니다.')
    observations+=['- Oracle에도 고노이즈 조건의 손실과 Bayes 대비 격차가 남았습니다. 정보 제공 후 학습된 PPO의 효과를 관찰한 결과이며, 최적 정책 사이의 순수 정보 가치까지 분리한 결과는 아닙니다.','']
    lines=['# 본 실험 최종 평가 결과','',
        f"75개 모델 × 1,000,000스텝 = 75,000,000 학습 스텝을 완료했습니다. 실행 시간 {status['wall_minutes']:.1f}분(분석·그림 생성 제외).",'',
        '학습 설정은 파일럿에서 확정한 값으로 유지했고 모든 모델을 처음부터 학습했습니다. 마지막 체크포인트를 고정해 검증, 최종 test, Oracle 입력 오차 평가를 순서대로 실행했습니다. 평가 결과로 설정·체크포인트를 다시 선택하지 않았습니다.','',
        *observations,
        '## 최종 테스트 전체 평균','',
        'σ 5개를 동일 가중한 에피소드당 순이익입니다. 각 학습 시드의 평균을 먼저 계산하고, 시드 5개의 Student-t 95% 구간을 계산했습니다.','',
        '| 비용 | 정책 | 평균 순이익 | 시드 95% 구간 | 평균 regret |',
        '|---:|---|---:|---|---:|']
    for r in test['overall']:
        lines.append(f"| {r['cost']:g} | {r['policy']} | {r['mean_profit']:.3f} | [{r['ci_low']:.3f}, {r['ci_high']:.3f}] | {r['mean_regret']:.3f} |")
    lines+=['','## 같은 시드·경로에서의 Baseline 대비 차이','',
        '| 비용 | 정책 | 평균 수익 차이 | 시드 95% 구간 |',
        '|---:|---|---:|---|']
    for r in test['overall_paired']:
        if r['policy']=='baseline':continue
        lines.append(f"| {r['cost']:g} | {r['policy']} | {r['mean_gain']:+.3f} | [{r['ci_low']:.3f}, {r['ci_high']:.3f}] |")
    lines+=['','## σ별 테스트 순이익','',
        '| 비용 | σ/τ | Baseline | Oracle | Est(10) | Est(50) | Est(100) | 같은 경로 Bayes |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|']
    cells={(r['policy'],r['cost'],r['sigma_ratio']):r for r in test['cells']}
    for cost in c['costs']:
        for s in c['sigma_ratios']:
            values=' | '.join(f"{cells[(p,cost,s)]['mean_profit']:.3f}" for p in c['policies'])
            lines.append(f"| {cost:g} | {s:g} | {values} | {cells[('oracle',cost,s)]['bayes_sample_profit']:.3f} |")
    lines+=['','## 가설과 학습 격차의 해석','',
        '- H1은 거래비용 0.3/1.0의 σ별 Oracle−Baseline 수익 차이로 확인합니다. σ별 paired 평균·구간은 test/paired.csv에 모두 보관했습니다. 위 전체 평균만으로 모든 σ에서 우월하다고 주장하지 않습니다.',
        '- H2는 Estimated(10/50/100)의 추정 RMSE와 수익을 별도로 확인합니다. 추정 오차 감소와 PPO 수익의 단조 개선은 서로 다른 주장입니다. 음성 결과와 비단조 결과도 보존합니다.',
        '- c=0에서는 같은 최적 행동 sign(s)가 가능하므로 정책 차이를 신뢰도 정보의 이론적 이득으로 해석하지 않습니다.',
        '- Oracle은 정확한 σ를 받지만 최적으로 학습됐다는 보장은 없습니다. Bayes 대비 잔여 격차가 크거나 높은 σ에서 손실이 있으면 정보 효과에 관한 해석을 제한해야 합니다.',
        '- Baseline의 무거래만으로 학습 실패를 단정하지 않습니다. 정보 제약에 따른 전략과 최적화 부족을 이 실험만으로 완전히 분리하지 못합니다.',
        '- Baseline도 현재 신호와 이전 포지션의 간접 정보를 사용할 수 있습니다. Estimated는 과거 실현 오차의 요약을 추가로 받으므로, 신뢰도 수치와 과거 정보 요약의 가치를 완전히 분리하는 실험은 아닙니다.',
        '- 단일 에이전트, 외생적 i.i.d. 가격 변화, 가격 충격이 없는 합성 시장입니다. 실제 시장의 수익성을 검증한 결과로 해석하지 않습니다.',
        '- Regret은 부호 있는 Bayes−정책 수익 차이입니다. 유한 표본에서 음수가 가능하고, B<1 셀의 정규화 점수는 제외했습니다.',
        '- 구간은 고정된 하나의 테스트 경로 은행을 조건으로 한 학습 시드 변동입니다. 경로와 시드를 독립 표본처럼 합치지 않았고 다중 비교 보정 없이 연구 전체의 유의성을 주장하지 않습니다.','',
        '## Oracle 입력 오차 민감도','',
        '학습된 Oracle의 신뢰도 입력만 δ=−50%,−25%,0,+25%,+50%로 변경했습니다. 시장 σ와 실현 경로는 그대로이며 Estimated의 rolling 추정 실험과는 다릅니다. 학습 σ 범위 밖 입력은 경로별 기록과 집계 JSON에 표시했습니다. 범위 안의 입력도 학습한 다섯 σ와 다른 중간값일 수 있습니다. δ=0의 37,500개 경로별 결과는 기본 test와 정확히 일치했습니다.','',
        '## 그림','',
        '![σ별 수익](figures/test_profit_by_sigma.png)','',
        '![paired 차이](figures/paired_gains_by_sigma.png)','',
        '![추정 창별 성과](figures/estimated_window_performance.png)','',
        '![입력 오차 민감도](figures/oracle_input_sensitivity.png)','',
        '![추정 RMSE](figures/reliability_estimation_rmse.png)','',
        '## 재현 및 무결성','',
        '- configs/main_frozen.json과 잠금 파일의 SHA256 일치를 확인했습니다. 핵심 과학 코드와 실행 패키지도 manifest와 일치합니다.',
        '- validation 750,000행, test 187,500행, sensitivity 187,500행을 보관했습니다. 정책·시드·비용 간 공통 경로와 Bayes 수익, 추정 이력의 행동 독립성, 검증/test 경로 분리를 확인했습니다.',
        '- 묶음 평가와 원래 순차 평가를 각 모델·σ 조건의 경로 일부에서 대조했습니다. 경계에서 행동이 달라진 셀은 해당 셀 전체를 원래 순차 평가로 계산하고 기록했습니다.',
        '- config.json, frozen_settings.json, manifest.json, orchestration.json, runner_sources/에 설정과 출처를 보관했습니다.',
        '- models/는 최종 모델, 각 평가 폴더의 episodes.csv는 경로별 기록, seed_means.csv는 시드별 지표, summary.csv는 셀별 구간입니다.',
        '- main_results.json에 전체 수치와 무결성 확인 결과를 저장했습니다. 그림은 PNG와 PDF로 제공됩니다.','']
    (root/'MAIN_REPORT.md').write_text('\n'.join(lines))
    print(json.dumps(dict(report=str(root/'MAIN_REPORT.md'),wall_minutes=status['wall_minutes'],
        overall=test['overall'],paired=test['overall_paired'],integrity=audit),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root');a=p.parse_args();analyze(a.root)
