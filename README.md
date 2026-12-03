# Signal Reliability RL Trading

`research_plan_project_final.md`에 정의된 합성 시장에서 신호 신뢰도 입력의 효과를 비교하는 Python 프로젝트입니다. Baseline, Oracle, Estimated(W=10/50/100)를 각각 PPO로 학습하고, 정확한 σ를 이용하는 Bayes DP와 같은 실현 경로에서 평가합니다.

**최신 상태(2026-12-02): 본 실험 75모델·7,500만 스텝 학습, 검증·최종 test·입력 민감도 평가를 완료했습니다.** [최종 보고서](docs/main_experiment/MAIN_REPORT.md)에 결과·구간·한계를 정리했습니다.

## 설치

프로젝트 루트에서 실행합니다. 현재 검증 환경은 macOS ARM64 / Python 3.14.3이며, 정확한 패키지 버전은 `requirements.lock.txt`에 저장합니다. 다른 OS/Python에서는 해당 버전의 wheel 지원을 확인해야 합니다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
python -m pip install -e . --no-deps
python -m pytest -q
```

이미 구성된 이 작업 폴더에서는 `source .venv/bin/activate`부터 시작하면 됩니다. 의존성 범위는 `pyproject.toml`, 이 환경의 고정 버전은 `requirements.lock.txt`가 관리합니다. 작은 MLP를 사용하므로 실행 장치는 CPU로 고정했습니다.

## 빠른 실행 점검

```bash
rl-trading smoke --config configs/smoke.json --out results/smoke_new
```

5개 정책 × 3개 비용을 각각 1,000 스텝, 학습 시드 1개로 학습하고 σ별 검증 경로 20개에서 평가합니다. DP의 해석값과 Monte Carlo 진단도 기록합니다. **이 예산은 파이프라인 점검용입니다. 학습 수렴, H1/H2, Specialist 통과 여부를 판단하는 자료로 사용하지 않습니다.** 실제 학습 스텝은 rollout 크기의 배수로 올림될 수 있으며 메타데이터에 기록됩니다.

## 파일럿

```bash
rl-trading dp-check --config configs/pilot.json --out results/dp_pilot
rl-trading pilot --config configs/pilot.json --out results/pilot_v1
```

`pilot`은 DP 점검 후, σ·비용별 Specialist PPO를 Baseline 관측으로 학습하고 validation 경로에서 평가합니다. 초기 제안 설정은 셀당 200,000 스텝, 시드 2개, 셀별 검증 에피소드 2,000개입니다. **이 수치는 검증을 통해 확정된 예산이 아닙니다.** 총 15셀 × 2시드 = 30회 학습입니다.

- `dp_checks.csv`: DP 기대값, 독립 Monte Carlo 평균, 표준오차. `within_4se`는 진단값이며 희귀 거래의 정확성을 보증하지 않습니다.
- `validation/seed_means.csv`: 시드별 평균 regret과 에피소드 표준오차, 파일럿 판정.
- B≥1 셀의 기준은 `max(0.5, 0.1B)`입니다. 시드별 regret의 대략적인 95% Monte Carlo 구간이 기준 아래면 `pass`, 위면 `fail`, 걸치면 `uncertain`입니다. 이는 문서의 운영 기준에 표본 불확실성 표시를 추가한 것이며 동등성 검정이 아닙니다.
- B<1은 `low_profit_review`로 표시하고 절대 regret, 거래량, 불확실성을 직접 확인합니다. 희귀 거래 셀에서 관측 거래 0회가 이론적 무거래를 뜻하지 않습니다.
- 실행 시간과 실제 스텝은 각 모델 옆 JSON에 기록합니다.

Specialist 점검에 더해, `configs/main.json`을 복사하고 학습 시드와 예산을 줄인 설정으로 `train`과 validation `evaluate`를 실행해 혼합 환경의 학습도 점검하세요. Specialist 통과가 혼합 환경의 수렴을 보증하지 않습니다. 검증 결과로 공통 PPO 설정과 본 실험 시드 수를 정하고, 설정을 동결한 후 본 실험을 시작합니다. 자동 하이퍼파라미터 탐색이나 자동 본 실험 승격은 하지 않습니다.

## 본 실험

`configs/main.json`과 `configs/main_frozen.json`은 파일럿 검증 후 모델당 1,000,000스텝, 시드 5개로 확정했습니다. 5개 정책 × 3개 비용 × 5개 시드 = 75회 학습입니다. [설정 선택 근거](docs/experiment_selection/COMMON_SETTINGS.md)와 `configs/main.freeze.json`에 선택 규칙·설정 해시·남은 학습 격차를 기록했습니다. 본 실험 및 최종 test는 완료했으며, [최종 보고서](docs/main_experiment/MAIN_REPORT.md)에 결과를 보관했습니다.

```bash
rl-trading train --config configs/main_frozen.json --out results/main_v1
rl-trading evaluate --config configs/main_frozen.json --out results/main_v1 --split validation
# 설정을 확정한 후 최종 평가에만 test를 사용합니다.
rl-trading evaluate --config configs/main_frozen.json --out results/main_v1 --split test
rl-trading sensitivity --config configs/main_frozen.json --out results/main_v1 --split test
```

`sensitivity`는 학습된 Oracle의 σ 입력에만 지정된 δ를 적용하며, 시장 경로의 σ는 그대로입니다. 원래 Oracle 대비 paired 수익 변화와 학습 σ 범위 이탈 여부를 저장합니다. 선택 대조군은 설정의 `policies`에 다음 항목을 추가하면 됩니다. 비교 구조가 바뀌므로 별도 실행 폴더를 사용합니다.

```json
"signal50": {"mode": "signal_rms", "window": 50}
```

## 반합성 시뮬레이션 (사후 탐색 분석)

본 실험의 75개 모델을 재학습 없이 S&P 500·삼성전자의 실제 정규화 수익률 경로에서 평가합니다. 신호는 실제 다음 날 수익률에 합성 잡음을 더한 것이라 거래 가능한 전략이 아닙니다. [계획서](docs/semisynthetic/SIMULATION_PLAN.md)와 [결과 보고서](docs/semisynthetic/SIMULATION_REPORT.md)에 설계와 결과를 정리했습니다.

```bash
pip install yfinance   # 데이터 수집에만 필요
python scripts/run_semisynthetic.py fetch
python scripts/run_semisynthetic.py run --stage s1 --out results/semisynthetic_v1   # σ 고정
python scripts/run_semisynthetic.py run --stage s2 --out results/semisynthetic_v1   # σ 국면 변화
python scripts/analyze_semisynthetic.py --run results/semisynthetic_v1 --figures docs/semisynthetic/figures
```

새 코드는 `src/rl_trading/`의 해시(본 실험 manifest)를 바꾸지 않도록 `scripts/`에 있습니다.

## 출력과 해석

```text
results/<run>/
  manifest.json           # 설정, 소스 SHA256, Git commit(있을 경우), 패키지/플랫폼
  models/*.zip            # 최종 PPO 모델
  models/*.json           # 실제 학습 스텝, 시간, 처리 속도
  dp_checks.csv           # dp-check / pilot / smoke 실행 시
  validation/ 또는 test/
    episodes.csv          # 경로별 수익, Bayes 수익, regret, 거래, 추정 오차
    path_banks.json       # σ별 경로 은행 식별값
    seed_means.csv        # 시드별 평균 지표 및 파일럿 판정
    summary.csv           # 셀·지표별 시드 평균과 Student-t 95% 구간
    paired.csv            # 정책−Baseline 또는 δ−0의 paired 수익 차이
    overall.csv           # σ 셀을 동일 가중한 수익과 시드 구간
  test_sensitivity/       # 민감도 평가 결과; 동일한 파일 구조
```

신뢰구간은 **고정 경로 은행을 조건으로 한 학습 시드 변동**입니다. 학습 시드가 1개이면 CI는 공란입니다. 정규화 점수는 경로별 비율의 평균이 아니라 평균 수익의 비율입니다. DP 기대값 B<1 또는 표본 평균 Bayes 수익≤0인 셀에서는 제외합니다. 추정 RMSE는 모든 평가 시점·경로의 제곱오차를 평균한 후 제곱근을 취합니다. Regret은 부호 있는 `Bayes−정책` 수익 차이이며 음수가 가능합니다. 다중 비교 보정은 적용하지 않습니다.

경로 은행은 분리된 split seed와 σ 인덱스로 재생성합니다. 정책·학습 시드·비용·W·민감도 조건에서 같은 σ의 경로를 공유합니다. calibration 길이는 항상 100이며 W마다 마지막 W개만 사용합니다. 학습 데이터 난수는 행동 샘플링 난수와 분리했습니다. 같은 시드의 모델은 같은 초기 가중치와 시장 경로를 사용하되, 관측이 달라 학습 이후 행동은 달라집니다.

같은 출력 폴더에 재실행하면 학습 완료 모델을 건너뜁니다. 평가 폴더는 덮어쓰지 않습니다. 소스·설정·런타임이 달라지면 기존 학습 폴더를 재사용할 수 없으므로 `pilot_v2`, `main_v2`처럼 새 폴더를 사용합니다. 중단된 학습의 optimizer 상태 복원은 지원하지 않으며, 최종 모델이 없는 실행은 처음부터 다시 학습합니다. 테스트 경로를 사용해 체크포인트나 하이퍼파라미터를 선택하지 마세요.

## 구현 규칙

- 관측: `[s/τ, 이전 포지션, t/T, z]`, 행동 인덱스 0/1/2는 −1/0/+1.
- 보상: `q*ΔP − c*|q−q_prev|`, 마지막 단계에 `−c*|q|` 한 번 추가.
- Estimated는 현재 행동 이후 실현 오차를 rolling RMS 이력에 추가합니다.
- 유한 기간 종료는 `terminated=True, truncated=False`. terminal observation은 0 벡터이고 종료 후 가치는 사용하지 않습니다.
- 비순환 MLP, 동일 관측 차원·구조·학습 예산, `gamma=1`. 관측/보상 정규화 wrapper는 사용하지 않습니다. PPO 내부 advantage 정규화는 별도 설정입니다.
- DP는 세 직선의 교점으로 구간을 나누고 Gaussian CDF/PDF로 적분합니다. 유한 신호 격자를 사용하지 않습니다.
- Baseline·Estimated의 관측은 숨은 σ 및 이력을 완전히 표현하지 않습니다. 유한 기억 정책의 정보 제공 효과를 비교하는 실험이며, 완전 관측 MDP의 전역 최적성을 주장하지 않습니다.

## 코드 구성 및 검증

- `src/rl_trading/data.py`: 경로 생성·fingerprint·split 분리
- `src/rl_trading/env.py`: Gymnasium 환경·rolling 추정·보상
- `src/rl_trading/dp.py`: Bayes DP·동률 처리
- `src/rl_trading/experiment.py`: 학습·공통 경로 평가·통계·메타데이터
- `src/rl_trading/cli.py`: 명령행 실행
- `tests/test_core.py`: 비용·청산·누수·공통 경로·DP·실제 PPO 종료 처리 검증

`python -m pytest -q`로 검증합니다. Gaussian 관측은 무한 지지집합이므로 환경 검사에서 Box의 무한 상·하한 경고가 나올 수 있습니다. 신호 clipping을 추가하지 않고 명세를 유지했습니다.

참고: [SB3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html), [Gymnasium 종료 처리](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/). 연구 명세의 참고문헌 서지는 이 구현에서 별도로 검증하지 않았습니다.

현재 환경에서 실제 수행한 테스트와 짧은 실행 결과는 [VALIDATION.md](VALIDATION.md)에 기록했습니다.

완료된 Specialist 파일럿의 셀별 보고서는 다음으로 생성할 수 있습니다. 같은 경로 은행을 공유하는 학습 시드의 regret을 에피소드별로 먼저 평균해, 경로 표본의 불확실성과 학습 시드 변동을 구분합니다.

```bash
python scripts/summarize_pilot.py results/pilot_v1
```

출력은 실행 폴더의 `PILOT_REPORT.md`와 `cell_results.json`입니다. 이 명령은 기존 모델이나 평가 기록을 변경하지 않습니다.

### 50만 스텝 추가 파일럿

`configs/pilot_500k.json`은 기존 파일럿에서 `total_timesteps`만 500,000으로 늘린 설정입니다. 동일한 시드와 validation 경로를 사용하고, 모델은 처음부터 학습합니다. 순차 실행은 기존 `rl-trading pilot`으로도 가능합니다. 비용별 로컬 프로세스와 묶음 평가를 사용하는 실행은 다음과 같습니다.

```bash
python scripts/run_pilot_parallel.py --config configs/pilot_500k.json --out results/pilot_500k_v1 --jobs 3
python scripts/summarize_pilot.py results/pilot_500k_v1
python scripts/compare_pilots.py results/pilot_v1 results/pilot_500k_v1
```

`--jobs`는 학습을 실행하는 로컬 프로세스 수이며 모델당 `n_envs=4`와 별개입니다. 묶음 평가는 각 에피소드의 환경과 보상을 그대로 유지하면서 신경망 추론을 묶어 계산합니다. 실행마다 모든 체크포인트에서 일부 경로의 원래 순차 평가와 결과 일치를 확인합니다. `orchestration.json`, `runner_snapshot.py`, `workers/*/manifest.json`에 실행 방법과 작업별 설정을 보관합니다. 20만/50만 비교 스크립트는 학습량 외 설정, 소스, 실행 환경, 경로 해시와 Bayes 수익이 일치하는지 확인한 뒤 `COMPARISON_REPORT.md`와 `comparison.json`을 생성합니다.


## 저장된 파일럿 결과

- [20만 스텝 파일럿](docs/pilots/200k/PILOT_REPORT.md): 기준 적용 13셀 중 10셀 통과.
- [50만 스텝 파일럿](docs/pilots/500k/PILOT_REPORT.md): 기준 적용 13셀 중 11셀 통과.
- [20만/50만 비교](docs/pilots/500k/COMPARISON_REPORT.md): 동일한 검증 경로에서 학습량 증가 효과 비교.

`docs/pilots/`에는 결과 보고서·집계 지표·실행 설정·경로 은행 식별값을 보관합니다. 체크포인트와 경로별 원본 기록은 로컬 `results/`에 있으며 Git에는 포함하지 않습니다. 본 실험 및 최종 test 결과는 [최종 보고서](docs/main_experiment/MAIN_REPORT.md)에 별도로 보관했습니다.

## 혼합 σ 파일럿

`configs/mixed_pilot.json`은 Baseline·Oracle·Estimated(50), 비용 0.3/1.0, 시드 0/1, 모델당 500,000스텝으로 구성합니다. 모델 12개가 에피소드마다 σ를 균등하게 다시 선택하는 혼합 환경에서 처음부터 학습합니다. 최종 test는 사용하지 않고 σ별 2,000개 validation 경로로 비교합니다.

```bash
python scripts/run_mixed_pilot.py --config configs/mixed_pilot.json --out results/mixed_pilot_v1 --jobs 3
python scripts/summarize_mixed_pilot.py results/mixed_pilot_v1
```

결과는 `MIXED_PILOT_REPORT.md`, `mixed_results.json`, `validation/`에 저장합니다. `validation/paired.csv`는 정책−Baseline의 σ별 paired 비교, 보고서와 JSON은 σ를 동일 가중한 전체 평균 및 시드별 비교도 제공합니다. `configs/mixed_smoke.json`은 같은 구조의 짧은 실행 점검용입니다. 최종 설정을 정하기 위한 파일럿이므로 정책의 우열을 확증하는 최종 테스트로 해석하지 않습니다.

실제 실행한 [혼합 파일럿 결과](docs/pilots/mixed_500k/MIXED_PILOT_REPORT.md)와 집계 지표는 `docs/pilots/mixed_500k/`에 보관했습니다.

### 혼합 100만 스텝 비교와 공통 설정 선택

`configs/mixed_pilot_1m.json`은 혼합 파일럿에서 학습량만 1,000,000스텝으로 늘린 설정입니다. 선택 규칙은 결과를 보기 전에 `configs/common_settings_selection_plan.json`에 저장합니다. Oracle의 Bayes 대비 학습 격차를 주 기준으로 사용하고, Oracle−Baseline 차이를 크게 만드는 설정은 선택 기준으로 삼지 않습니다.

```bash
python scripts/run_mixed_pilot.py --config configs/mixed_pilot_1m.json --out results/mixed_pilot_1m_v1 --jobs 3
python scripts/summarize_mixed_pilot.py results/mixed_pilot_1m_v1
python scripts/select_common_settings.py --old results/mixed_pilot_v1 --new results/mixed_pilot_1m_v1 --out docs/experiment_selection
```

선택 명령은 두 파일럿의 설정·소스·버전·공통 경로 일치를 검사한 뒤 `configs/main.json`과 `configs/main_frozen.json`에 공통 설정을 기록하고, `configs/main.freeze.json` 및 `docs/experiment_selection/`에 선택 근거와 설정 해시를 보관합니다. 본 실험 학습이나 test 평가는 자동으로 시작하지 않습니다. 후보는 기존 PPO 설정의 50만·100만 스텝 두 개이며, 전역 최적 하이퍼파라미터를 찾는 탐색은 아닙니다.


### 공통 설정 확정 결과

[50만·100만 스텝 비교 및 확정 근거](docs/experiment_selection/COMMON_SETTINGS.md), [100만 혼합 파일럿](docs/pilots/mixed_1m/MIXED_PILOT_REPORT.md)을 보관했습니다. Oracle의 기준 대비 regret 점수는 2.9944→2.6914, 전체 정책·비용·σ 동일 가중 평균 수익은 14.0966→14.3867로 변했습니다. 사전에 저장한 선택 규칙에 따라 100만 스텝을 채택했습니다. 모든 σ·시드가 개선되거나 수렴한 것은 아니며 남은 격차는 보고서에 공개합니다. 비교한 후보는 기존 PPO 설정의 50만·100만 학습량 두 가지입니다.

- 공통 학습량: 1,000,000스텝, `learning_rate=0.0003`, `gamma=1.0`, `gae_lambda=0.95`, `ent_coef=0.0`.
- 네트워크: 정책·가치 MLP 각 [64,64], 환경 4개, `n_steps=500`, `batch_size=100`, `n_epochs=10`.
- 본 실험: 정책 5종 × 비용 3종 × 시드 5개 = 75모델, 총 75,000,000 학습 스텝.
- 고정 파일: `configs/main_frozen.json`, 해시와 선택 기록: `configs/main.freeze.json`.
- 본 실험 학습·최종 test는 별도로 실행하며, test 성적에 따른 설정·체크포인트 재선택은 하지 않습니다.

## 고정 설정 본 실험 전체 실행

`run_main_experiment.py`는 설정·소스 해시를 잠금 파일과 대조한 뒤 75개 모델을 각각 처음부터 학습하고, validation → test → Oracle 입력 오차 민감도 평가를 실행합니다. 실행 도중 평가 성적으로 설정이나 체크포인트를 다시 선택하지 않습니다. `--jobs`는 서로 다른 모델을 학습하는 로컬 작업 수이며, 모델당 환경 수 4개는 그대로입니다.

```bash
python scripts/run_main_experiment.py --config configs/main_frozen.json --out results/main_v1 --jobs 8
python scripts/analyze_main_experiment.py results/main_v1
```

중단 후에는 같은 설정·소스·실행 코드로 `--resume`을 추가하면 완료한 모델과 평가 단계를 보존해 이어갑니다. 완료되지 않은 작업·평가 폴더는 기록을 보존한 뒤 같은 시드·경로로 다시 실행합니다.

```bash
python scripts/run_main_experiment.py --config configs/main_frozen.json --out results/main_v1 --jobs 8 --resume
```

모델은 `models/`, 작업별 로그는 `workers/`, 진행 상태는 `progress.json`, 실행 기록은 `orchestration.json`에 저장합니다. 검증은 750,000행, test는 187,500행, Oracle 민감도는 187,500행의 경로별 기록을 생성합니다. 각 단계의 `complete.json`이 완료 여부를 표시합니다. 분석은 `main_results.json`, `MAIN_REPORT.md`, `figures/`의 PNG·PDF를 생성합니다. 분석 도구는 `pip install -e '.[analysis]'` 또는 고정된 `requirements.lock.txt`로 설치합니다.

전체 실행 점검에는 `configs/main_smoke.json`과 `--smoke`를 사용합니다. 이 설정은 본 실험과 별도의 test seed를 사용합니다. 실제 최종 test 데이터로 실행기를 디버깅하지 않습니다.


## 최종 테스트 결과 요약

각 수치는 σ 5개를 동일 가중하고 학습 시드 5개를 평균한, 100턴 에피소드당 합성 시장 순이익입니다.

| 비용 | Baseline | Oracle | Estimated(10) | Estimated(50) | Estimated(100) |
|---:|---:|---:|---:|---:|---:|
| 0 | 51.86 | 51.96 | 51.95 | 51.96 | 51.82 |
| 0.3 | 25.15 | 27.60 | 27.01 | 27.58 | 27.53 |
| 1.0 | -0.40 | 3.82 | 3.55 | 3.42 | 3.57 |

비용이 있는 두 조건의 전체 평균에서는 Oracle과 모든 Estimated 정책이 Baseline보다 높았습니다. c=0의 정책 차이 구간은 모두 0을 포함했습니다. W가 커질수록 추정 RMSE는 줄었지만 PPO 수익은 단조 증가하지 않았고, Oracle에도 고노이즈 조건의 손실과 최적 기준 대비 학습 격차가 남았습니다. 모든 σ의 우월성이나 보정된 연구 전체 유의성을 주장하지 않습니다.

전체 실행 약 68.9분, 검증 750,000행·test 187,500행·민감도 187,500행을 생성했습니다. 같은 경로·시드 paired 비교와 시드 95% 구간은 [최종 보고서](docs/main_experiment/MAIN_REPORT.md), 집계 값은 `docs/main_experiment/main_results.json`, 그림은 `docs/main_experiment/figures/`에 있습니다. 대용량 경로별 원본과 체크포인트는 로컬 `results/main_v1/`에 남깁니다. test 성적에 따른 설정 변경이나 재학습은 하지 않았습니다.
