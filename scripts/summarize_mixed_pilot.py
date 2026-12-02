"""Summarize mixed-sigma validation, preserving training seeds as the independent unit."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import statistics
import sys
from rl_trading.experiment import interval, write_csv


def summarize_mixed(root):
    root=Path(root)
    c=json.loads((root/'manifest.json').read_text())['config']
    with (root/'validation/seed_means.csv').open() as f:
        seed_rows=list(csv.DictReader(f))
    lookup={(r['policy'],float(r['cost']),float(r['sigma_ratio']),int(r['seed'])):r for r in seed_rows}
    with (root/'validation/episodes.csv').open() as f:
        n=0
        hashes=defaultdict(set)
        bayes=defaultdict(set)
        estimated=defaultdict(set)
        for r in csv.DictReader(f):
            n+=1
            key=(float(r['sigma_ratio']),int(r['episode']))
            hashes[key].add(r['path_hash'])
            bayes[(float(r['cost']),*key)].add(float(r['bayes_profit']))
            assert abs(float(r['regret'])-(float(r['bayes_profit'])-float(r['profit'])))<1e-8
            if r['policy']=='estimated50':
                estimated[key].add((round(float(r['estimate_bias']),12),round(float(r['estimate_mse']),12)))
    expected=len(c['policies'])*len(c['costs'])*len(c['seeds'])*len(c['sigma_ratios'])*c['episodes']['validation']
    assert n==expected
    assert all(len(v)==1 for v in hashes.values())
    assert all(len(v)==1 for v in bayes.values())
    assert all(len(v)==1 for v in estimated.values())
    assert len(lookup)==len(c['policies'])*len(c['costs'])*len(c['sigma_ratios'])*len(c['seeds'])
    overall=[]
    for cost in c['costs']:
        for policy in c['policies']:
            profits=[]; regrets=[]; gains=[]; per_seed={}
            for seed in c['seeds']:
                rs=[lookup[(policy,cost,ratio,seed)] for ratio in c['sigma_ratios']]
                p=statistics.mean(float(r['profit']) for r in rs)
                b=statistics.mean(float(lookup[('baseline',cost,ratio,seed)]['profit']) for ratio in c['sigma_ratios'])
                profits.append(p)
                regrets.append(statistics.mean(float(r['regret']) for r in rs))
                gains.append(p-b)
                per_seed[str(seed)]=dict(mean_profit=p,mean_regret=regrets[-1],profit_minus_baseline=p-b)
            mean,lo,hi=interval(gains)
            overall.append(dict(cost=cost,policy=policy,mean_profit=statistics.mean(profits),
                mean_regret=statistics.mean(regrets),profit_minus_baseline=mean,
                gain_ci_low=lo,gain_ci_high=hi,per_seed=per_seed))
    cells=[]
    paired=[]
    for cost in c['costs']:
        for ratio in c['sigma_ratios']:
            row=dict(cost=cost,sigma_ratio=ratio)
            for policy in c['policies']:
                rs=[lookup[(policy,cost,ratio,seed)] for seed in c['seeds']]
                row[f'{policy}_profit']=statistics.mean(float(r['profit']) for r in rs)
                row[f'{policy}_regret']=statistics.mean(float(r['regret']) for r in rs)
                if policy!='baseline':
                    gains=[float(lookup[(policy,cost,ratio,seed)]['profit'])-
                           float(lookup[('baseline',cost,ratio,seed)]['profit']) for seed in c['seeds']]
                    mean,lo,hi=interval(gains)
                    paired.append(dict(cost=cost,sigma_ratio=ratio,comparison=policy+'-baseline',
                        mean=mean,ci_low=lo,ci_high=hi,per_seed_gains=gains))
            row['bayes_sample_profit']=float(rs[0]['bayes_profit'])
            row['dp_expected_profit']=float(rs[0]['dp_expected_profit'])
            cells.append(row)
    budget=[json.loads(p.read_text()) for p in (root/'models').glob('*.json')]
    assert len(budget)==len(c['policies'])*len(c['costs'])*len(c['seeds'])
    assert all(r['actual_timesteps']==c['total_timesteps'] for r in budget)
    orchestration=json.loads((root/'orchestration.json').read_text())
    assert orchestration['status']=='completed'
    result=dict(status='completed',kind='mixed-sigma validation pilot',models=len(budget),
        training_steps=sum(r['actual_timesteps'] for r in budget),evaluation_records=n,
        wall_minutes=orchestration['wall_minutes'],test_used=False,common_paths_verified=True,
        estimated_history_action_independence_verified=True,overall=overall,cells=cells,paired=paired)
    (root/'mixed_results.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# 혼합 파일럿 검증 결과','',
        f"정책 {list(c['policies'])}, 비용 {c['costs']}, 시드 {c['seeds']}, 모델당 {c['total_timesteps']:,} 학습 스텝.", '',
        f"모델 {len(budget)}개, 총 {result['training_steps']:,} 학습 스텝, 검증 {n:,}에피소드 기록. 실행 시간 약 {result['wall_minutes']:.1f}분. test 경로는 사용하지 않았습니다.", '',
        '## σ를 동일 가중한 전체 평균','',
        '| 비용 | 정책 | 평균 수익 | 평균 regret | Baseline 대비 수익 |',
        '|---:|---|---:|---:|---:|']
    for r in overall:
        lines.append(f"| {r['cost']:g} | {r['policy']} | {r['mean_profit']:.3f} | {r['mean_regret']:.3f} | {r['profit_minus_baseline']:+.3f} |")
    lines+=['','## σ별 평균 수익','',
        '| 비용 | σ/τ | Baseline | Oracle | Estimated(50) | 같은 경로의 Bayes |',
        '|---:|---:|---:|---:|---:|---:|']
    for r in cells:
        lines.append(f"| {r['cost']:g} | {r['sigma_ratio']:g} | {r['baseline_profit']:.3f} | {r['oracle_profit']:.3f} | {r['estimated50_profit']:.3f} | {r['bayes_sample_profit']:.3f} |")
    lines+=['','## 정책 차이와 시드 변동','',
        '각 시드에서 같은 경로의 정책−Baseline 수익 차이를 계산한 뒤 Student-t 95% 구간을 만들었습니다. 아래 전체 평균은 σ별 평균에 같은 가중치를 적용했습니다. 구간은 고정된 검증 경로 은행을 조건으로 한 학습 시드 변동이며, 경로 표본 불확실성까지 포함하지 않습니다. 시드가 2개뿐이므로 구간이 넓고 불안정할 수 있습니다.','',
        '| 비용 | 비교 | 시드 0 차이 | 시드 1 차이 | 평균 차이 | 시드 95% 구간 |',
        '|---:|---|---:|---:|---:|---|']
    for r in overall:
        if r['policy']=='baseline':continue
        vals=[r['per_seed'][str(seed)]['profit_minus_baseline'] for seed in c['seeds']]
        ci='계산 불가' if r['gain_ci_low'] is None else f"[{r['gain_ci_low']:.3f}, {r['gain_ci_high']:.3f}]"
        second=f'{vals[1]:+.3f}' if len(vals)>1 else '—'
        lines.append(f"| {r['cost']:g} | {r['policy']}-baseline | {vals[0]:+.3f} | {second} | {r['profit_minus_baseline']:+.3f} | {ci} |")
    lines+=['','## 추가로 확인할 점','']
    for cost in c['costs']:
        baseline_rows=[r for r in seed_rows if r['policy']=='baseline' and float(r['cost'])==cost]
        mean_trades=statistics.mean(float(r['trades']) for r in baseline_rows)
        if mean_trades<.01:
            lines.append(f'- 비용 {cost:g}의 Baseline은 에피소드당 평균 거래 {mean_trades:.6f}회로 거의 거래하지 않았습니다. 이 사실만으로 학습 실패를 단정할 수는 없습니다. 정보 제약에 따른 보수적 전략인지 잔여 학습 문제인지 추가 학습 및 대조 전략으로 구분해야 합니다.')
    for r in cells:
        if r['oracle_profit']<0:
            lines.append(f"- 비용 {r['cost']:g}, σ/τ={r['sigma_ratio']:g}: Oracle 수익 {r['oracle_profit']:.3f}, 같은 경로 Bayes 수익 {r['bayes_sample_profit']:.3f}. 정확한 σ를 제공해도 잔여 학습 격차가 남았습니다.")
    lines+=['- 최종 설정 확정 전에는 혼합 환경 Oracle의 잔여 격차와 시드 변동을 추가 점검하는 것이 적절합니다. 정책 차이를 유리하게 만드는 설정을 고르지 않고 공통 학습 예산과 설정을 적용해야 합니다.','',
        '## 해석 범위','',
        '- 이 결과는 학습 설정을 검토하는 validation 파일럿이며 최종 연구 결과가 아닙니다.',f'- Specialist 참고 실행은 한 σ에서 50만 스텝을 학습했습니다. 이번 혼합 모델은 {c["total_timesteps"]:,} 스텝을 {len(c["sigma_ratios"])}개 σ에 나눠 사용하므로 σ당 학습량은 평균적으로 약 {c["total_timesteps"]/len(c["sigma_ratios"]):,.0f} 스텝입니다. 두 과제의 학습 난이도와 σ별 경험량이 다릅니다.','- Oracle은 정확한 σ를 받지만 PPO 학습 오차가 남을 수 있습니다. Baseline·Estimated의 Bayes 대비 regret에는 정보 제약과 학습 오차가 함께 포함되므로, Specialist의 통과 기준을 모든 정책에 그대로 적용하지 않습니다.','- Estimated(50)은 과거 50개 실현 오차로 σ를 추정하며 현재·미래 오차는 받지 않습니다. 추정 RMSE와 bias는 validation/seed_means.csv 및 summary.csv에 기록했습니다.','- 같은 σ·에피소드의 경로 해시가 정책·비용·시드 전체에서 일치하고, Estimated의 추정 이력이 행동이나 비용에 의해 달라지지 않음을 확인했습니다.','- 여러 셀의 비교는 탐색적입니다. 다중 비교를 보정한 전체 유의성이나 H1/H2 확정을 주장하지 않습니다.','- 최종 test 데이터는 설정을 확정한 뒤 평가에만 사용해야 합니다.','',
        '## 재현과 파일','',
        f'`python scripts/run_mixed_pilot.py --config {root}/config.json --out <새_폴더> --jobs 3`','',
        '`python scripts/summarize_mixed_pilot.py <실행_폴더>`','',
        '- config.json / manifest.json: 설정과 소스·버전','- models/: 최종 체크포인트와 학습 시간','- workers/: 정책별 학습 로그와 manifest','- validation/: 경로별 수익, 시드별 지표, 셀별 paired 비교, 경로 은행 해시, 묶음 평가 대조','- mixed_results.json: 전체 집계와 시드별 정책 차이','']
    (root/'MIXED_PILOT_REPORT.md').write_text('\n'.join(lines))
    print(json.dumps(dict(models=len(budget),records=n,overall=overall,report=str(root/'MIXED_PILOT_REPORT.md')),indent=2))

if __name__=='__main__':
    summarize_mixed(sys.argv[1])
