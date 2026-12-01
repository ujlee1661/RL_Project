"""Summarize completed specialist validation without using test data.

Usage: python scripts/summarize_pilot.py results/pilot_v1
"""
import csv
import json
import math
from collections import defaultdict, Counter
from pathlib import Path
import statistics
import sys


def summarize(root):
    root = Path(root)
    manifest = json.loads((root/'manifest.json').read_text())
    config = manifest['config']
    with (root/'validation/episodes.csv').open() as f:
        episodes = list(csv.DictReader(f))
    expected = len(config['sigma_ratios'])*len(config['costs'])*len(config['seeds'])*config['episodes']['validation']
    assert len(episodes) == expected, (len(episodes), expected)
    groups = defaultdict(list)
    for r in episodes:
        groups[(float(r['cost']), float(r['sigma_ratio']))].append(r)
    records = []
    for (cost, sigma), rs in sorted(groups.items()):
        by_episode = defaultdict(list)
        hashes = defaultdict(set)
        bayes_by_episode = defaultdict(set)
        seed_profits = defaultdict(list)
        for r in rs:
            by_episode[int(r['episode'])].append(float(r['regret']))
            hashes[int(r['episode'])].add(r['path_hash'])
            bayes_by_episode[int(r['episode'])].add(float(r['bayes_profit']))
            seed_profits[int(r['seed'])].append(float(r['profit']))
            assert abs(float(r['regret']) - (float(r['bayes_profit'])-float(r['profit']))) < 1e-8
        assert all(len(v) == len(config['seeds']) for v in by_episode.values())
        assert all(len(v) == 1 for v in hashes.values())
        assert all(len(v) == 1 for v in bayes_by_episode.values())
        paired_means = [statistics.mean(v) for v in by_episode.values()]
        regret = statistics.mean(paired_means)
        se = statistics.stdev(paired_means)/math.sqrt(len(paired_means))
        profit = statistics.mean(float(r['profit']) for r in rs)
        B = float(rs[0]['dp_expected_profit'])
        threshold = max(.5, .1*B) if B >= 1 else None
        point = 'low_profit_review' if B < 1 else 'pass' if regret <= threshold else 'fail'
        mc_status = ('low_profit_review' if B < 1 else 'pass' if regret+1.96*se <= threshold
                     else 'fail' if regret-1.96*se > threshold else 'uncertain')
        means = [statistics.mean(v) for v in seed_profits.values()]
        records.append(dict(cost=cost, sigma_ratio=sigma, dp_expected_profit=B,
                            bayes_sample_profit=statistics.mean(float(r['bayes_profit']) for r in rs),
                            profit=profit, regret=regret, threshold=threshold, point_status=point,
                            paired_episode_se=se, mc_status=mc_status,
                            seed_profit_sd=statistics.stdev(means) if len(means)>1 else None,
                            mean_trades=statistics.mean(float(r['trades']) for r in rs),
                            mean_volume=statistics.mean(float(r['volume']) for r in rs)))
    (root/'cell_results.json').write_text(json.dumps(records, indent=2)+'\n')
    timing = [json.loads(p.read_text()) for p in sorted((root/'models').glob('*.json'))]
    assert len(timing) == len(config['costs'])*len(config['sigma_ratios'])*len(config['seeds'])
    eligible = [r for r in records if r['threshold'] is not None]
    passed = sum(r['point_status']=='pass' for r in eligible)
    lines = ['# Specialist 파일럿 결과', '',
             f"설정: 모델당 {config['total_timesteps']:,} 스텝, 학습 시드 {config['seeds']}, 셀별 검증 {config['episodes']['validation']:,}에피소드.", '',
             f"총 {len(timing)}개 모델, {sum(t['actual_timesteps'] for t in timing):,} 학습 스텝을 완료했습니다. 모델 학습 시간 합계는 {sum(t['seconds'] for t in timing)/60:.1f}분입니다. 이 시간에는 DP 점검·평가가 포함되지 않습니다.", '',
             f'문서의 점추정 운영 기준을 만족한 셀은 B≥1인 {len(eligible)}셀 중 {passed}셀입니다.', '',
             '## 셀별 결과', '',
             '| c | σ/τ | DP 기대값 B | PPO 수익 | paired regret | 기준 | 점추정 판정 | MC 불확실성 반영 |',
             '|---:|---:|---:|---:|---:|---:|---|---|']
    for r in records:
        th = '—' if r['threshold'] is None else f"{r['threshold']:.3f}"
        lines.append(f"| {r['cost']:g} | {r['sigma_ratio']:g} | {r['dp_expected_profit']:.6g} | {r['profit']:.3f} | {r['regret']:.3f} | {th} | {r['point_status']} | {r['mc_status']} |")
    lines += ['', '## 해석', '',
              'Regret은 같은 검증 경로의 Bayes 수익−PPO 수익입니다. B는 정확한 DP 기대값이고, 표본 Bayes 수익과 다릅니다. 점추정 기준은 mean regret ≤ max(0.5, 0.1B)입니다.', '',
              'MC 불확실성 판정은 각 검증 에피소드에서 두 학습 시드의 regret을 먼저 평균하고, 그 에피소드 평균들의 표준오차로 근사 95% 구간을 만든 뒤 기준과 비교했습니다. 두 시드가 공유하는 경로를 독립 표본으로 중복 계산하지 않았습니다. 이 구간은 학습된 두 모델을 고정했을 때의 경로 표본 불확실성이며 학습 시드 변동 구간과 다릅니다. 희귀 거래 셀에는 정규 근사가 부정확할 수 있습니다.', '',
              '학습 시드 변동에 대한 Student-t 95% 구간은 validation/summary.csv에 별도로 저장되어 있습니다. 시드 2개인 파일럿에서는 불안정하므로 확증적 추론에 사용하지 않습니다. B<1 셀은 정규화 비율과 통과 기준에서 제외하고 절대 수익·regret·거래량을 확인합니다.', '',
              '## 다음 단계', '']
    if passed < len(eligible):
        lines += ['전체 운영 기준을 충족하지 못했으므로 이 설정을 확정해 본 실험으로 바로 진행하지 않는 것이 좋습니다. 미달 셀의 학습 예산·공통 PPO 설정을 validation으로 조정하고, 혼합 σ 환경에서도 학습 가능성을 확인해야 합니다. 현재 결과로 정보 입력의 효과를 결론 내릴 수 없습니다.']
    else:
        lines += ['Specialist의 점추정 운영 기준은 충족했습니다. MC 판정이 uncertain인 셀을 확인하고, 혼합 σ 환경의 학습·시드 분산도 점검한 뒤 공통 설정과 본 실험 시드 수를 확정해야 합니다.']
    command = (f'python scripts/run_pilot_parallel.py --config {root}/config.json --out <새_출력_폴더> --jobs 3'
               if (root/'orchestration.json').exists() else
               'rl-trading pilot --config configs/pilot.json --out results/pilot_v1')
    lines += ['', '## 재현과 보관', '',
              f'- 실행: `{command}`',
              '- 설정·소스 SHA256·버전: manifest.json',
              '- 체크포인트·실행 시간: models/',
              '- 경로별 결과·학습 시드 구간: validation/',
              '- 이 보고서의 집계 수치: cell_results.json',
              '- 검증에 test 경로를 사용하지 않았고 본 실험은 실행하지 않았습니다.', '']
    (root/'PILOT_REPORT.md').write_text('\n'.join(lines))
    print(json.dumps({'models':len(timing), 'point_pass':passed, 'eligible_cells':len(eligible),
                      'mc_status':dict(Counter(r['mc_status'] for r in records)),
                      'report':str(root/'PILOT_REPORT.md')}, indent=2))

if __name__ == '__main__':
    summarize(sys.argv[1])
