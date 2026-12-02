"""Compare mixed pilots and freeze a common main configuration under saved rules.

No test paths are generated or evaluated. Does not start main training.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
from collections import defaultdict
from rl_trading.experiment import interval, load_config


def metrics(result):
    eligible=[r for r in result['cells'] if r['dp_expected_profit']>=1]
    low=[r for r in result['cells'] if r['dp_expected_profit']<1]
    primary=statistics.mean(max(r['oracle_regret'],0.)/max(.5,.1*r['dp_expected_profit']) for r in eligible)
    return dict(oracle_scaled_regret=primary,
        all_policy_macro_profit=statistics.mean(r['mean_profit'] for r in result['overall']),
        worst_low_profit_oracle_regret=max((r['oracle_regret'] for r in low),default=0.),
        oracle_regret_by_cell=[dict(cost=r['cost'],sigma_ratio=r['sigma_ratio'],regret=r['oracle_regret']) for r in result['cells']])


def choose(old,new,tolerance=.01,profit_margin=.5,low_margin=.5):
    primary_better=new['oracle_scaled_regret']<old['oracle_scaled_regret']-tolerance
    profit_ok=new['all_policy_macro_profit']>=old['all_policy_macro_profit']-profit_margin
    low_ok=new['worst_low_profit_oracle_regret']<=old['worst_low_profit_oracle_regret']+low_margin
    return ('1m' if primary_better and profit_ok and low_ok else '500k',
            dict(primary_improved=primary_better,macro_profit_guardrail=profit_ok,low_profit_guardrail=low_ok))


def episode_map(root):
    with (root/'validation/episodes.csv').open() as f:
        rows=list(csv.DictReader(f))
    lookup={(r['policy'],float(r['cost']),float(r['sigma_ratio']),int(r['seed']),int(r['episode'])):r for r in rows}
    assert len(lookup)==len(rows),'Duplicate episode rows'
    return lookup


def select(old_root,new_root,plan_path,main_path,output):
    old_root,new_root=Path(old_root),Path(new_root)
    plan=json.loads(Path(plan_path).read_text())
    # Reject silent changes to the declared operational selection thresholds.
    assert plan['practical_primary_tie_tolerance']==.01
    old_m=json.loads((old_root/'manifest.json').read_text())
    new_m=json.loads((new_root/'manifest.json').read_text())
    a,b=dict(old_m['config']),dict(new_m['config'])
    assert a.pop('total_timesteps')==500000 and b.pop('total_timesteps')==1000000
    assert a==b,'Training parameters other than budget differ'
    for key in ('source_sha256','packages','python','platform','git_commit'):
        assert old_m[key]==new_m[key],f'{key} differs'
    old_result=json.loads((old_root/'mixed_results.json').read_text())
    new_result=json.loads((new_root/'mixed_results.json').read_text())
    assert not old_result['test_used'] and not new_result['test_used']
    old_rows,new_rows=episode_map(old_root),episode_map(new_root)
    assert old_rows.keys()==new_rows.keys()
    assert len(new_rows)==new_result['evaluation_records']==120000
    changes=defaultdict(lambda:defaultdict(list))
    for key,n in new_rows.items():
        p=old_rows[key]
        assert n['path_hash']==p['path_hash']
        assert float(n['bayes_profit'])==float(p['bayes_profit'])
        changes[key[:3]][key[3]].append(float(n['profit'])-float(p['profit']))
    paired=[]
    for (policy,cost,sigma),per_seed in sorted(changes.items()):
        vals=[statistics.mean(ds) for _,ds in sorted(per_seed.items())]
        mean,lo,hi=interval(vals)
        paired.append(dict(policy=policy,cost=cost,sigma_ratio=sigma,mean_profit_gain=mean,
                           gain_ci_low=lo,gain_ci_high=hi,seed_gains=vals))
    old_metrics,new_metrics=metrics(old_result),metrics(new_result)
    selected,checks=choose(old_metrics,new_metrics)
    selected_root=new_root if selected=='1m' else old_root
    selected_m=new_m if selected=='1m' else old_m
    main_path=Path(main_path)
    proposed=load_config(main_path)
    # Common PPO settings and architecture must be the ones actually checked in pilots.
    for key in ('ppo','network','n_envs','torch_threads','horizon','tau','sigma_ratios','calibration','split_seeds'):
        assert proposed[key]==selected_m['config'][key],f'Main field {key} differs from evaluated settings'
    frozen=json.loads(json.dumps(proposed))
    frozen['total_timesteps']=selected_m['config']['total_timesteps']
    frozen['seeds']=plan['main_training_seeds']
    assert len(frozen['policies'])==5 and frozen['costs']==[0.,.3,1.]
    assert len(frozen['seeds'])==5
    output=Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output/'main.before_freeze.json').write_text(json.dumps(proposed,indent=2)+'\n')
    frozen_text=json.dumps(frozen,indent=2)+'\n'
    (output/'main.frozen.json').write_text(frozen_text)
    config_hash=hashlib.sha256(frozen_text.encode()).hexdigest()
    decision=dict(status='frozen',selected_budget=selected,selected_steps=frozen['total_timesteps'],
        selected_pilot=str(selected_root),scope='best eligible of two evaluated budgets at unchanged PPO settings',
        selection_plan=str(plan_path),selection_plan_sha256=hashlib.sha256(Path(plan_path).read_bytes()).hexdigest(),
        rules=plan,old_metrics=old_metrics,new_metrics=new_metrics,checks=checks,
        common_paths_verified=True,evaluation_records_per_candidate=len(new_rows),
        test_used=False,source_sha256=selected_m['source_sha256'],training_git_commit=selected_m['git_commit'],
        main_config=str(main_path),main_config_sha256=config_hash,main_model_count=75,
        main_total_training_steps=75*frozen['total_timesteps'],
        omitted_pilot_conditions=['cost=0 mixed policies','Estimated(10)','Estimated(100)','main seeds 2,3,4'],
        remaining_gaps='Report raw Oracle regret in all cells; freezing is not proof of convergence or global optimality.',
        paired_training_budget_changes=paired)
    (output/'selection.json').write_text(json.dumps(decision,indent=2)+'\n')
    old_over={(r['cost'],r['policy']):r for r in old_result['overall']}
    lines=['# 공통 학습 설정 확정','',
        f"선택: 모델당 {frozen['total_timesteps']:,} 스텝, 공통 PPO 설정 유지, 본 실험 시드 {frozen['seeds']}.",'',
        '검증한 두 학습량(50만·100만) 중 저장된 선택 규칙에 따른 최선의 후보를 선택했습니다. 학습률 등 다른 하이퍼파라미터 조합을 탐색한 결과나 전역 최적 설정이라는 뜻은 아닙니다.','',
        '## 50만 → 100만 스텝 비교','',
        '| 비용 | 정책 | 50만 수익 | 100만 수익 | 변화 |',
        '|---:|---|---:|---:|---:|']
    for n in new_result['overall']:
        p=old_over[(n['cost'],n['policy'])]
        lines.append(f"| {n['cost']:g} | {n['policy']} | {p['mean_profit']:.3f} | {n['mean_profit']:.3f} | {n['mean_profit']-p['mean_profit']:+.3f} |")
    lines+=['','## 시드 변동과 개별 정책 변화','',
        '| 비용 | 정책 | 50만 시드 표준편차 | 100만 시드 표준편차 | 각 시드의 수익 변화 |',
        '|---:|---|---:|---:|---|']
    for n in new_result['overall']:
        p=old_over[(n['cost'],n['policy'])]
        old_vals=[p['per_seed'][str(seed)]['mean_profit'] for seed in a['seeds']]
        new_vals=[n['per_seed'][str(seed)]['mean_profit'] for seed in a['seeds']]
        differences=', '.join(f'{seed}: {nv-ov:+.3f}' for seed,ov,nv in zip(a['seeds'],old_vals,new_vals))
        lines.append(f"| {n['cost']:g} | {n['policy']} | {statistics.stdev(old_vals):.3f} | {statistics.stdev(new_vals):.3f} | {differences} |")
    lines+=['','시드 표준편차는 두 개의 학습 시드에 근거한 탐색적 지표입니다. 일부 정책·시드가 악화되더라도 이를 숨기지 않으며, 평균 점수에 따른 예산 선택이 모든 정책·시드의 개선을 보장하지 않습니다.']
    lines+=['','## 선택 근거','',
        f"- Oracle의 평균 기준 대비 regret 점수: {old_metrics['oracle_scaled_regret']:.4f} → {new_metrics['oracle_scaled_regret']:.4f}. 낮을수록 좋습니다.",
        '- 정확한 DP 기대값 B≥1인 셀에서 max(평균 Oracle regret, 0)/max(0.5, 0.1B)를 계산하고 셀별로 동일 가중했습니다. 이는 설정 선택을 위한 운영 점수이며 통계 검정이 아닙니다.',
        f"- 전체 정책·비용·σ 동일 가중 평균 수익: {old_metrics['all_policy_macro_profit']:.3f} → {new_metrics['all_policy_macro_profit']:.3f}.",
        f"- B<1인 Oracle 셀 중 가장 큰 regret: {old_metrics['worst_low_profit_oracle_regret']:.3f} → {new_metrics['worst_low_profit_oracle_regret']:.3f}.",
        f'- 선택 규칙 충족 여부: {checks}.',
        '- 100만 스텝은 주 점수를 0.01보다 크게 개선하고, 전체 평균 수익 및 저수익 셀의 regret이 각각 0.5보다 크게 악화되지 않을 때만 채택합니다. 이 규칙은 100만 스텝 결과를 보기 전에 저장했습니다.',
        '- Oracle−Baseline 차이의 크기는 설정 선택 기준으로 사용하지 않았습니다.','',
        '## Oracle의 남은 학습 격차','',
        '| 비용 | σ/τ | 50만 regret | 100만 regret |',
        '|---:|---:|---:|---:|']
    old_cells={(r['cost'],r['sigma_ratio']):r for r in old_result['cells']}
    for r in new_result['cells']:
        p=old_cells[(r['cost'],r['sigma_ratio'])]
        lines.append(f"| {r['cost']:g} | {r['sigma_ratio']:g} | {p['oracle_regret']:.3f} | {r['oracle_regret']:.3f} |")
    lines+=['','## 확정한 본 실험','',
        '- 정책 5종: Baseline, Oracle, Estimated(10/50/100).',
        '- 비용 0, 0.3, 1.0 및 시드 0, 1, 2, 3, 4: 총 75개 모델.',
        f"- 공통 학습량 {frozen['total_timesteps']:,}스텝, 학습률 {frozen['ppo']['learning_rate']}, gamma={frozen['ppo']['gamma']}, GAE λ={frozen['ppo']['gae_lambda']}, entropy coefficient={frozen['ppo']['ent_coef']}.",
        f"- 은닉층 {frozen['network']}, 환경 {frozen['n_envs']}개, 환경당 rollout {frozen['ppo']['n_steps']}스텝, batch size {frozen['ppo']['batch_size']}, n_epochs={frozen['ppo']['n_epochs']}.",
        '- 마지막 체크포인트를 평가하고, 본 실험 모든 조건에 동일한 설정·학습량을 적용합니다.',
        f'- 설정 SHA256: `{config_hash}`.','',
        '## 한계와 다음 단계','',
        '- 파일럿 학습 시드는 2개뿐이며, 같은 검증 경로를 재사용해 선택했습니다. 구간은 설정 선택 후의 확증적 추론이 아닙니다.',
        '- 혼합 σ 환경의 잔여 학습 격차가 모두 없어졌다는 뜻은 아닙니다. 위 표의 격차와 시드 변동을 본 실험 보고서에도 명시해야 합니다.',
        '- 비용 0, Estimated(10/100), 추가 본 실험 시드 2/3/4는 이번 혼합 파일럿에서 별도 확인하지 않았습니다. 해당 조건에 선택한 공통 설정을 그대로 적용합니다.',
        '- 이 단계에서 추가 튜닝은 끝내고 공통 설정을 고정했습니다. 본 실험 학습과 최종 test는 실행하지 않았습니다.',
        '- 이후 본 실험을 학습하고 사전에 정한 고정 test 경로 은행에서 최종 평가합니다. test 결과로 설정이나 체크포인트를 다시 고르지 않습니다.','']
    (output/'COMMON_SETTINGS.md').write_text('\n'.join(lines))
    # Only mutate the active configuration after all comparisons and records succeed.
    main_path.write_text(frozen_text)
    Path('configs/main_frozen.json').write_text(frozen_text)
    Path('configs/main.freeze.json').write_text(json.dumps({k:decision[k] for k in (
        'status','selected_steps','selected_pilot','scope','selection_plan','selection_plan_sha256',
        'main_config_sha256','main_model_count','main_total_training_steps','source_sha256','test_used')},indent=2)+'\n')
    assert load_config(main_path)==frozen
    print(json.dumps(dict(selected_steps=frozen['total_timesteps'],checks=checks,
                         old_metrics=old_metrics,new_metrics=new_metrics,report=str(output/'COMMON_SETTINGS.md')),indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--old',required=True)
    p.add_argument('--new',required=True)
    p.add_argument('--plan',default='configs/common_settings_selection_plan.json')
    p.add_argument('--main',default='configs/main.json')
    p.add_argument('--out',default='docs/experiment_selection')
    a=p.parse_args()
    select(a.old,a.new,a.plan,a.main,a.out)

if __name__=='__main__':
    main()
