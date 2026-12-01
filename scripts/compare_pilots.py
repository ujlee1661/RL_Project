"""Compare two Specialist pilots on identical validation paths and training seeds."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
import statistics
import sys


def read_records(root):
    with (root/'validation/episodes.csv').open() as f:
        rows=list(csv.DictReader(f))
    records={(r['cost'],r['sigma_ratio'],r['seed'],r['episode']):r for r in rows}
    assert len(records)==len(rows), 'Duplicate evaluation records'
    return records


def compare(old_root, new_root):
    old_root,new_root=Path(old_root),Path(new_root)
    old_manifest=json.loads((old_root/'manifest.json').read_text())
    new_manifest=json.loads((new_root/'manifest.json').read_text())
    a,b=dict(old_manifest['config']),dict(new_manifest['config'])
    old_steps,new_steps=a.pop('total_timesteps'),b.pop('total_timesteps')
    assert a==b, 'Other experiment settings differ'
    for key in ('source_sha256','packages','python','platform'):
        assert old_manifest[key]==new_manifest[key], f'{key} differs'
    old,new=read_records(old_root),read_records(new_root)
    assert old.keys()==new.keys(), 'Evaluation cells/episodes/seeds differ'
    old_cells={(r['cost'],r['sigma_ratio']):r for r in json.loads((old_root/'cell_results.json').read_text())}
    new_cells={(r['cost'],r['sigma_ratio']):r for r in json.loads((new_root/'cell_results.json').read_text())}
    groups=defaultdict(list)
    for key,r in new.items():
        p=old[key]
        assert r['path_hash']==p['path_hash'], 'Paths differ'
        assert float(r['bayes_profit'])==float(p['bayes_profit']), 'Bayes comparison differs'
        groups[(float(r['cost']),float(r['sigma_ratio']))].append((r,p))
    comparisons=[]
    for cell, pairs in sorted(groups.items()):
        by_episode=defaultdict(list)
        by_seed=defaultdict(list)
        for r,p in pairs:
            delta=float(r['profit'])-float(p['profit'])
            by_episode[int(r['episode'])].append(delta)
            by_seed[int(r['seed'])].append(delta)
        path_deltas=[statistics.mean(ds) for ds in by_episode.values()]
        gain=statistics.mean(path_deltas)
        se=statistics.stdev(path_deltas)/math.sqrt(len(path_deltas))
        x,y=old_cells[cell],new_cells[cell]
        comparisons.append(dict(cost=cell[0],sigma_ratio=cell[1],
                                old_profit=x['profit'],new_profit=y['profit'],
                                profit_gain=gain,path_gain_se=se,
                                path_gain_low=gain-1.96*se,path_gain_high=gain+1.96*se,
                                seed_profit_gains={str(k):statistics.mean(ds) for k,ds in by_seed.items()},
                                old_regret=x['regret'],new_regret=y['regret'],threshold=y['threshold'],
                                old_status=x['point_status'],new_status=y['point_status'],
                                old_mc_status=x['mc_status'],new_mc_status=y['mc_status'],
                                old_volume=x['mean_volume'],new_volume=y['mean_volume']))
    report=new_root/'COMPARISON_REPORT.md'
    n_pass=sum(r['new_status']=='pass' for r in comparisons)
    n_eligible=sum(r['threshold'] is not None for r in comparisons)
    old_pass=sum(r['old_status']=='pass' for r in comparisons)
    improved=sum(r['profit_gain']>0 for r in comparisons)
    lines=['# 학습량별 파일럿 비교','',
           f'학습량만 {old_steps:,} → {new_steps:,} 스텝으로 변경했습니다. 두 실행은 각각 처음부터 학습했고, 다른 설정·소스·패키지 버전은 같습니다.', '',
           f'공통 validation 평가 기록 {len(new):,}행의 경로 해시와 Bayes 수익이 일치함을 확인했습니다. test 경로는 사용하지 않았습니다.', '',
           f'운영 기준 통과 셀: {old_pass}/{n_eligible} → {n_pass}/{n_eligible}. 전체 15셀 중 평균 수익이 증가한 셀은 {improved}개입니다.', '',
           '| 비용 c | σ/τ | 이전 regret | 새 regret | 허용 기준 | 수익 변화 | 이전 → 새 판정 |',
           '|---:|---:|---:|---:|---:|---:|---|']
    for r in comparisons:
        th='—' if r['threshold'] is None else f"{r['threshold']:.3f}"
        lines.append(f"| {r['cost']:g} | {r['sigma_ratio']:g} | {r['old_regret']:.3f} | {r['new_regret']:.3f} | {th} | {r['profit_gain']:+.3f} | {r['old_status']} → {r['new_status']} |")
    lines+=['','## 이전 미달 조건의 변화','']
    for r in comparisons:
        if r['old_status']=='fail':
            lines.append(f"- c={r['cost']:g}, σ/τ={r['sigma_ratio']:g}: regret {r['old_regret']:.3f} → {r['new_regret']:.3f}, 새 점추정 판정 {r['new_status']}, MC 불확실성 반영 판정 {r['new_mc_status']}.")
    lines+=['','## 해석과 다음 단계','',
            '수익 변화는 같은 검증 경로에서의 50만 스텝 모델 수익−20만 스텝 모델 수익입니다. 양수이면 개선입니다. 세부 JSON의 path_gain 구간은 학습된 모델들을 고정한 경로 표본 불확실성이고, 학습 시드 변동까지 포함하는 구간이 아닙니다. 시드별 수익 변화도 함께 저장했습니다. 학습 시드는 두 개뿐이므로 최종 연구 효과를 검정하는 실험으로 해석하지 않습니다.','']
    if n_pass<n_eligible:
        lines+=['아직 운영 기준에 미달한 셀이 남아 있습니다. 학습량 증가 효과와 잔여 격차를 구분해 기록하고, 본 실험 전 추가 학습 또는 제한된 공통 PPO 설정 비교가 필요합니다. 여기서 자동으로 본 실험을 시작하지 않았습니다.']
    else:
        lines+=['점추정 운영 기준은 모두 충족했습니다. MC 판정과 저수익 셀을 확인하고 혼합 σ 환경의 학습도 점검한 뒤 본 실험 설정을 확정해야 합니다. 여기서 자동으로 본 실험을 시작하지 않았습니다.']
    lines+=['','B<1 셀은 통과/미달 대신 저수익 조건으로 별도 검토합니다. 각 실행의 PILOT_REPORT.md와 validation/seed_means.csv에 상세 결과가 있습니다.','']
    report.write_text('\n'.join(lines))
    (new_root/'comparison.json').write_text(json.dumps(dict(old_steps=old_steps,new_steps=new_steps,
        old_pass=old_pass,new_pass=n_pass,eligible_cells=n_eligible,improved_cells=improved,
        common_paths_verified=True,records=len(new),cells=comparisons),indent=2)+'\n')
    print(json.dumps(dict(report=str(report),old_pass=old_pass,new_pass=n_pass,
                         eligible_cells=n_eligible,improved_cells=improved),indent=2))

if __name__=='__main__':
    compare(sys.argv[1],sys.argv[2])
