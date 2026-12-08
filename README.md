# SD Landing — 강화학습을 이용한 SD 캐릭터의 안정적인 착지 제어

**Stable Landing Control of Super-Deformed Characters Using Reinforcement Learning**

Unity 물리 환경에서 큰 머리와 짧은 하체를 가진 SD 캐릭터가 낙하한 뒤 넘어지지 않고 안정적으로 기립하도록 제어하는 강화학습 프로젝트이다. Python/PyTorch로 A2C와 PPO를 직접 구현하고, 최종 대칭 PPO 정책을 ONNX로 변환하여 Unity에서 독립적으로 실행한다. ML-Agents는 Unity와 Python 간 환경 통신에 사용하며, ML-Agents 내장 학습기나 전문가 시연 데이터는 사용하지 않았다.

## 1. Windows 데모 실행

[GitHub Releases](https://github.com/xxxiv34/SDLanding-RL/releases)에서 `SDLanding_Windows_x64.zip`을 다운로드하고 전체 파일을 압축 해제한 뒤 `SD character RL.exe`를 실행한다. Unity Editor와 Python은 필요하지 않다. EXE와 함께 제공된 Data 폴더, DLL 등은 같은 위치에 유지한다.

| UI 항목 | 기능 |
| --- | --- |
| Drop height | 0.3 / 0.5 / 0.8 m |
| Head mass ratio | 전체 질량 10 kg 중 머리 질량 10 / 20 / 30% (몸통 질량 보정) |
| Initial tilt | 무작위 범위 또는 고정 초기 기울기; ±5°, ±10°, ±15° 프리셋 |
| Seed | 초기 기울기 난수 시드 |
| Policy | Trained PPO / Zero Action (관절 목표 명령 0, 스프링 제어는 유지) |
| Episode count | 10 / 100 / Unlimited |
| Simulation speed | 0.5× / 1× / 2× / 5× |
| Apply & restart | 조건 적용 및 새 평가 시작, 이전 통계 초기화 |
| Pause / Resume | 일시 정지 / 재개 |
| Export CSV | 완료된 에피소드 기록 내보내기; UI에 저장 경로 표시 |
| Full screen / Windowed / Exit | 화면 모드 전환 및 프로그램 종료 |

추천 시연: 0.3 m, 머리 20%, 무작위 ±10°, Seed 123에서 PPO와 Zero Action을 비교한다. 고난도 조건은 0.8 m, 머리 30%, ±10°이다. 성공 판정은 연속 5초 안정 기립이며 최대 에피소드 길이는 8초이다. 평가 중 표시되는 성공률은 완료된 에피소드 기준이다.

### 실제 실행 시연 (1배속)

아래 GIF는 실제 Windows 데모 녹화 영상에서 연속 구간을 잘라 만든 것이다. 모두 Seed 123, 머리 질량 20% 조건이다. 영상 내 성공률은 녹화 시점까지 완료한 에피소드에 대한 표시이며, 전체 정량 평가의 성공률이 아니다.

| PPO (0.3 m, 고정 −8°) | Zero Action (0.3 m, 고정 −8°) |
| --- | --- |
| ![PPO stable landing](media/ppo_fixed_minus8.gif) | ![Zero Action fall](media/zero_fixed_minus8.gif) |
| 착지 후 안정 기립 성공 | 후방으로 전도 |

| PPO (0.8 m, 고정 +8°) | PPO (0.3 m, 무작위 ±10°) |
| --- | --- |
| ![PPO high drop](media/ppo_high_drop.gif) | ![PPO random tilt](media/ppo_random_tilt.gif) |
| 높은 낙하에서 안정 기립 성공 | 다른 초기 기울기에서 반복 착지 |

시연 GIF의 원본 파일과 편집 구간은 [media/README.md](media/README.md)에 기록했다. PPT의 시연 페이지에서는 GIF가 재생되며 PDF에서는 정지 프레임으로 표시된다.

## 2. 환경 및 제어 설계

- 2.5D XY 평면의 Rigidbody/HingeJoint 기반 캐릭터. 전방 +X, 관절 회전축 Z.
- 기준 질량: 머리 2.0 kg, 몸통 3.6 kg, 양쪽 허벅지 각 0.9 kg, 정강이 각 0.8 kg, 발 각 0.5 kg.
- 최종 물리 시간 간격 0.02 s, Decision Period 1 (50 Hz).
- 관측 29차원: 몸통 자세·속도·위치, 6개 관절의 각도·각속도·목표각, 양발 접촉 상태, 기립 및 에피소드 시간.
- 최종 정책 행동 3차원 (hip, knee, ankle)을 양쪽 다리에 동일하게 적용하여 환경의 연속 행동 6차원으로 확장한다.
- PD 스프링 목표각 제어: hip Kp/Kd 45/3.67, knee 37.5/3.06, ankle 45/2.45. 최종 knee 비선형 매핑은 사용하지 않는다.
- 안정 기립: 양발 접촉, 몸통 기울기 12° 이하, 몸통 높이 0.85 m 이상, 선속도 0.25 m/s 이하, Z축 각속도 0.5 rad/s 이하.
- 보상: 지면 접촉 시 upright, CoM, Capture Point, 선속도, 각속도, 높이 및 안정 기립 항을 결합한다. 성공 +1, 실패 -1, 시간 초과 -0.5.

## 3. 학습 방법

A2C 및 PPO를 Python에서 직접 구현하였다. 최종 정책은 발목 PPO에서 대칭 하체 PPO로 전이한 뒤 학습을 이어가는 방식으로 개발했다. 기립 목표 1초의 학습 커리큘럼과 기립 목표 5초의 평가를 구분한다.

| 최종 PPO 설정 | 값 |
| --- | --- |
| Actor / Critic | 별도 MLP, 은닉층 128–128, tanh |
| Action distribution | Gaussian, tanh squashing |
| Gamma / GAE lambda | 0.997992 / 0.989794 |
| Learning rate | 3e-4 |
| Rollout / Epoch / Minibatch | 10240 / 5 / 128 |
| PPO clip / Value coefficient / Entropy coefficient | 0.2 / 0.5 / 0.001 |
| Gradient clipping | 0.5 |
| 배포 모델 Training seed | 42 (개발 이력) |
| 독립 반복 학습 Seed | 42, 43, 44 |
| Final checkpoint | 대칭 PPO 702,880 환경 step + 발목 PPO 130,000 step |

학습 과정에서 행동 공간, 제어 주파수, 관절 제어 설정 및 추가 학습 등을 비교했다. 일부 비교는 여러 환경 설정이 함께 변경된 개발 단계 비교이며 엄밀한 단일 변수 절제 실험은 아니다.

![Development milestones](figures/04_development_milestones.png)

## 4. 최종 평가 및 독립 학습 실험

### 4.1 최종 배포 정책의 선정과 평가

기존 개발 과정에서 얻은 Legacy 정책(발목 130,000 + 대칭 PPO 702,880 Step)을 신규 500k 정책 3개와 비교하였다. Validation Seed 123의 성공 횟수, 평균 Reward 순으로 모델을 선정한 뒤 새로운 Test Seed 1001/1002/1003으로 독립 평가하였다. 기준 환경은 0.3 m, 머리 20%, 초기 기울기 균등 무작위 ±15°, 연속 5초 안정 기립이다.

| 모델 | 총 학습 Step | Validation (100회) | Test (300회) |
| --- | ---: | ---: | ---: |
| Legacy (배포 모델) | 832,880 | 84% | **88.7% (266/300)** |
| PPO-42 | 500,000 | 51% | 63.7% |
| PPO-43 | 500,000 | 49% | 61.3% |
| PPO-44 | 500,000 | 47% | 52.0% |

Legacy가 선정되었으므로 기존 PyTorch/ONNX 모델과 Windows Release를 유지한다. 이전 개발 평가 85/100회는 과거 평가 결과로 보존하고, 최종 독립 평가 결과와 혼용하지 않는다.

### 4.2 동일 조건 Baseline 비교

각 제어 방식에 동일한 초기 기울기 표본 300개를 사용하였다. Random Action은 대칭 행동을 무작위로 생성하며, Zero Action은 목표각 명령을 0으로 고정하지만 관절 스프링은 유지한다. Feedback은 접촉 후 발목을 제어하는 외부 PD 방식(Kp=1, Kd=0.35, sign=-1, 목표각 제한 20°)이다.

| 방식 | 성공/300 | 성공률 | Wilson 95% CI | 평균 Reward |
| --- | ---: | ---: | ---: | ---: |
| Random | 0 | 0.0% | 0.0–1.3% | -0.955 |
| Zero | 2 | 0.7% | 0.2–2.4% | -0.907 |
| Feedback | 174 | 58.0% | 52.3–63.4% | +0.634 |
| PPO (Legacy) | 266 | 88.7% | 84.6–91.8% | +1.495 |

동일 표본에서 PPO만 성공한 경우 92회, Feedback만 성공한 경우 0회이다 (McNemar 정확 검정 p < 0.001). 이는 평가한 고정 정책과 초기 조건에 대한 비교이며 모든 PPO 학습 Run이 Feedback보다 우수함을 의미하지 않는다.

![Baseline comparison](figures/09_final_baselines.png)

### 4.3 다중 학습 Seed 및 학습량 증가

다중 Training Seed의 목적은 최적 Seed 탐색이 아니라 동일 학습 절차의 재현성과 변동성을 검증하는 것이다. Seed 42, 43, 44마다 무작위 초기화부터 발목 PPO를 독립적으로 학습하고, 각 Run 자체의 발목 정책을 대칭 PPO로 전이하였다. 최종 50 Hz 환경을 고정하였다.

| 학습 단계 | 추가 Step | 누적 Step | 초기 기울기 | Rollout |
| --- | ---: | ---: | --- | ---: |
| 발목 신규 | 30,000 | 30,000 | ±5° | 2,048 |
| 발목 추가 | 100,000 | 130,000 | ±5° | 2,048 |
| 대칭 전이 | 100,000 | 230,000 | ±10° | 10,240 |
| 대칭 추가 | 270,000 | 500,000 | ±15° | 10,240 |
| 대칭 연장 | 500,000 | 1,000,000 | ±15° | 10,240 |

학습 목표 1초, 평가 목표 5초, 초기 Std 0.15, 전이 시 신규 hip/knee Std 0.08을 적용하였다. 모든 Run에 동일한 학습 예산을 사용하였다. Resume은 가중치와 옵티마이저를 복구하되 RNG 상태를 복구하지 않고 같은 방식으로 재시드하였다. Seed 42는 절차 개발에 사용되었으며, Seed 43/44는 확정한 절차의 반복 학습이다.

500k의 기존 평가를 본 뒤 세 Run 모두 1M까지 연장하기로 결정하였다. 따라서 별도의 새로운 평가 Seed 2001/2002/2003을 사용하여 500k와 1M 정책을 각각 300회씩 같은 초기 기울기 표본으로 비교하였다. Legacy는 참고 기준만 제공하며 이 실험에서는 모델을 다시 선정하지 않았다.

| 학습 Seed | 500k (성공/300) | 1M (성공/300) | 변화 |
| --- | ---: | ---: | ---: |
| 42 | 59.3% (178) | 76.3% (229) | +17.0%p |
| 43 | 58.3% (175) | 77.0% (231) | +18.7%p |
| 44 | 50.3% (151) | 81.0% (243) | +30.7%p |
| 평균 | 56.0% | 78.1% | +22.1%p |
| 표본 표준편차 | 4.93%p | 2.52%p | -2.41%p |

동일 표본에서 실패→성공 199건, 성공→실패 0건이었다. 세 Run 모두 개선되었고 관측된 Seed 간 편차도 감소하였다. 다만 독립 학습 수가 3개뿐이고 Legacy는 다른 개발 과정 및 학습량으로 만들어졌으므로, 배포 정책의 역사적 학습 절차가 독립적으로 재현되었다고 주장하지 않는다. Legacy의 동일 신규 평가 표본 성공률은 88.3% (265/300)였다.

![Multi-seed paired evaluation](figures/12_multiseed_extension.png)

![Training curves](figures/14_multiseed_learning.png)

### 4.4 최종 정책 강건성 평가

Legacy의 가중치를 고정한 상태에서 초기 기울기 균등 무작위 ±10°, 평가 Seed 1001/1002/1003, 조건별 시드당 100회로 총 2,700회 평가하였다. 머리 질량 변화에 따라 몸통 질량을 조정하여 전체 질량은 10 kg으로 유지하였다.

| 머리 질량 비율 | 0.3 m | 0.5 m | 0.8 m |
| --- | ---: | ---: | ---: |
| 10% | 300/300 (100%) | 300/300 (100%) | 295/300 (98.3%) |
| 20% | 300/300 (100%) | 300/300 (100%) | 290/300 (96.7%) |
| 30% | 300/300 (100%) | 297/300 (99.0%) | 272/300 (90.7%) |

전체 **2,654/2,700회 (98.3%)** 성공. 기존 Seed 123/456/789의 개발 평가 2,622/2,700회 (97.1%)와 별개의 표본이며 모델 성능이 학습으로 향상된 것을 의미하지 않는다. 46회 실패 중 후방 기울기 38회, 전방 8회였고 Fall 45회, Timeout 1회였다.

![Robustness heatmap](figures/10_final_robustness_heatmap.png)

![Robustness confidence intervals](figures/11_final_robustness_ci.png)

Wilson 95% 신뢰구간은 고정 정책의 조건별 에피소드 성공률에 대한 불확실성이다. 독립 학습 Seed 3개의 평균 ± 표본 표준편차는 별개 지표이다. 같은 초기 기울기 표본을 조건 간 재사용했으므로 조건 간 독립 표본으로 취급하지 않는다. 2.5D 환경 밖의 일반화, 통제된 A2C/PPO 비교 및 Reward 절제 실험은 검증하지 않았다.

## 5. 저장소 구조

```text
Assets/                      Unity Scene, C# 제어 및 추론 코드, 모델 자산
  Scenes/TrainingScene.unity Python 학습 및 평가용
  Scenes/DemoScene.unity     독립 실행 데모용
Packages/                    Unity 패키지 의존성
ProjectSettings/             Unity 버전 및 물리 설정
Python/                      A2C/PPO 구현, 환경 연결, 학습/평가 스크립트
  results/                   학습 및 기존 평가 기록
  checkpoints/               보존된 주요 모델
  requirements.txt           설치용 의존성
  environment_versions.txt   실제 실험 환경 패키지 기록
models/                      최종 배포 모델
experiments/                 기존 개발·강건성 평가 CSV
experiments_transfer_v1/     500k × 3 학습, 5,200회 평가, 모델 선정 기록
experiments_extension_v1/    1M × 3 연장 학습, 2,100회 평가 및 복구 기록
analysis/                    그래프 재생성 코드
figures/                     결과 그래프 및 통계 요약
media/                       실제 시연 GIF 및 정지 프레임
docs/                        최종 발표 자료
```

최종 모델: [PyTorch checkpoint](models/ppo_final.pt) · [ONNX policy](models/SDLandingPolicy.onnx). Windows 실행 빌드는 Releases에서 별도 배포한다.

## 6. 개발 환경 설치

개발 환경: Windows, Python 3.10.12, PyTorch 2.5.1 CPU, ML-Agents Env 1.1.0, NumPy 1.23.5, ONNX 1.17.0, ONNX Runtime 1.20.1. 정확한 Unity Editor 버전은 [ProjectVersion.txt](ProjectSettings/ProjectVersion.txt), Unity 패키지는 [manifest.json](Packages/manifest.json)을 참조한다.

Unity Hub에서 다운로드한 저장소 루트(Assets, Packages, ProjectSettings가 있는 위치)를 프로젝트로 추가한다. Unity Hub에서 ProjectVersion.txt와 동일한 Editor 버전으로 열고 패키지 import가 끝날 때까지 기다린다.

PowerShell / Anaconda PowerShell Prompt에서 저장소 루트를 기준으로 실행한다.

```powershell
conda create -n sdrl python=3.10.12 pip -y
conda activate sdrl
cd Python
python -m pip install -r requirements.txt
python -m pip check
python train_ppo_symmetric_50hz.py --self-test
```

`environment_versions.txt`는 원래 환경 기록이며, 설치에는 `requirements.txt`를 사용한다.

## 7. Python 평가 및 학습 재현

### Unity Editor 설정

`Assets/Scenes/TrainingScene.unity`를 열고 Play는 아직 누르지 않는다. 평가에는 다음 기준 환경을 적용한다.

| 설정 | 평가값 |
| --- | --- |
| Behavior Type | Default |
| Behavior Parameters Model | None |
| Observation / Continuous Actions | 29 / 6 |
| Use Onnx Policy / Random Actions | OFF / OFF |
| LandingDemoUI | 없음 |
| Reward V2 | ON |
| Decision Period / Fixed Timestep | 1 / 0.02 s |
| Drop Height / Target Standing Time / Max Episode Time | 0.3 m / 5 s / 8 s |
| Head / Torso mass | 2.0 / 3.6 kg |
| Randomize Initial Tilt / Max Initial Tilt / Tilt Seed | ON / 10° / 123 |

최종 물리 및 관절 파라미터는 2절과 동일하게 설정한다. 강건성 실험에서는 초기 기울기 최대값 10°를 유지하고, 높이와 머리 질량을 바꾸며 몸통 질량을 `5.6 - headMass` kg으로 보정한다. CharacterReset의 Tilt Seed는 Unity Inspector에서 직접 설정한다. Python의 `--seed`만으로 C# 난수 시드가 자동 설정된다고 가정하지 않는다.

### 저장된 모델 평가

`Python` 폴더에서 먼저 아래 명령을 실행하고 Unity Editor에서 Play를 누른다.

```powershell
python train_ppo_symmetric_50hz.py --evaluate ../models/ppo_final.pt --episodes 100 --seed 123 --standing-time 5 --max-episode-time 8 --time-scale 5
```

결과는 `Python/results/ppo_symmetric_evaluation/`에 저장된다. ±15° 기준 평가를 다시 실행하려면 Unity의 Max Initial Tilt를 15°로 변경한다. 강건성 평가 시에는 각 높이/질량 조합과 각 시드별로 Unity 설정 및 Python 시드를 맞추고 새 평가를 시작한다. Editor 초기 리셋 및 플랫폼 물리 연산의 차이로 에피소드 순서나 수치가 완전히 동일하지 않을 수 있다.

### 추가 PPO 학습 예제

학습용 Scene에서 Target Standing Time을 1초, Max Initial Tilt를 15°로 설정하고 Tilt Seed를 42로 지정한 후 아래 명령을 먼저 실행한다. 이어서 Unity Play를 누른다.

```powershell
python train_ppo_symmetric_50hz.py --resume ../models/ppo_final.pt --steps 10000 --seed 42 --standing-time 1 --max-episode-time 8
```

`--steps`는 추가 환경 step 수이다. `--resume`은 모델, 옵티마이저 및 카운터를 복원한다. 이 명령은 최종 체크포인트를 이용한 추가 학습 예제이며 역사적 전체 학습 과정을 처음부터 동일하게 재현하는 명령은 아니다. `--standing-time`, `--max-episode-time`은 Python 로그/평가 기준이므로 Unity Inspector의 실제 값도 반드시 맞춰야 한다. 기존 모델을 덮어쓰지 않으며 새로운 run 폴더에 결과를 기록한다.

발목 정책에서 대칭 정책으로 전이하려면 `--resume` 대신 `--init-ankle <발목 PPO 체크포인트 경로>`를 사용한다. 이전 학습 단계의 코드 및 로그는 `Python/`에 보존하였다. 전체 학습 이력은 결과 로그와 보고서를 함께 참조한다.

독립 실행형 학습을 원하면 TrainingScene만 포함하는 별도 Windows 빌드를 만들고, Python 명령에 `--env <학습용 exe 경로> --no-graphics`를 추가한다. 배포용 DemoScene EXE는 Python 학습 환경으로 사용하지 않는다.

### 자동화 실험 코드 및 기록

`Python/experiment_runner.py`, `train_ppo_ankle_50hz.py`, `run_ankle_pilot.py`, `run_transfer_experiments.py`, `run_extension_experiments.py`, `resume_extension_evaluation.py`는 추가 실험의 실제 실행 코드이다. TrainingScene만 포함하는 학습용 Build를 사용하며 자동화 실행 인자로 Unity에 조건을 전달한다. `requested.json`과 `applied.json`으로 실제 환경 적용값을 검증한다.

아래는 **새 빌드에서 저장된 배포 모델을 평가**하는 예제이다. 학습용 실행 파일은 별도로 `Build/Experiment_v2/SDLandingTraining.exe`에 생성하고, `Python` 폴더에서 PowerShell로 실행한다. 원래 결과 폴더는 덮어쓰지 않는다.

```powershell
@'
from pathlib import Path
from types import SimpleNamespace
import experiment_runner as r
from resume_extension_evaluation import eval_batch_fixed
args = SimpleNamespace(
    env=Path('../Build/Experiment_v2/SDLandingTraining.exe').resolve(),
    time_scale=20., graphics=False)
model = Path('../models/ppo_final.pt').resolve()
for seed in (1001, 1002, 1003):
    eval_batch_fixed(args, Path(f'../recheck/legacy_seed{seed}').resolve(),
                     r.config(seed, tilt=15, standing=5), 100, 'ppo', model)
'@ | python -
```

원래 학습 및 평가 실행 순서는 `run_ankle_pilot.py`, `run_transfer_experiments.py --stage all`, `run_extension_experiments.py --stage all`이며, 연장 평가 중 float32 기립 시간 경계의 판정 오류는 `resume_extension_evaluation.py`로 복구하였다. 각 스크립트는 `--help`에서 옵션을 확인할 수 있다. 원래 실행 시 사용한 빌드와 코드의 SHA256 검증, 절대 경로 및 기존 사전 실험 기록에 대한 의존성이 있으므로 다른 PC에서 원본 Run을 그대로 재개하는 것은 보장하지 않는다. 새 재현 실험은 별도 결과 경로와 별도 프로토콜을 사용해야 한다. 신규 Build의 SHA256이 역사적 Build와 다르다는 이유로 원본 기록을 변경하면 안 된다. 원본 CSV 기반 통계 재현은 Unity 없이 9절의 명령으로 가능하다.

## 8. ONNX 변환 및 Unity 독립 실행

`Python` 폴더에서:

```powershell
python export_onnx.py --checkpoint ../models/ppo_final.pt --output ../models/SDLandingPolicy.onnx
```

ONNX 입력은 float32 `[1,29]`, 출력은 float32 `[1,6]`이다. Actor의 결정론적 출력과 양측 대칭 행동 확장을 포함한다. 변환 시 PyTorch/ONNX Runtime 출력 일치 검사를 수행한다. Unity DemoScene은 Behavior Type을 Heuristic Only로 두고 커스텀 C# 추론 코드 및 Unity Inference Engine CPU backend를 사용한다. 다시 변환한 모델을 적용하려면 Assets 내 기존 ONNX 자산을 교체한 후 참조를 확인한다.

배포용 빌드는 DemoScene만 포함한다. TrainingScene은 소스 프로젝트에 유지하며 Python 통신용으로 사용한다.

## 9. 그래프 재생성

저장소 루트에서 다음을 실행한다.

```powershell
conda activate sdrl
python -m pip install pandas==2.2.3
python analysis/make_figures.py --root .
python analysis/make_final_figures.py --root .
```

`Python/results/` 및 `experiments/`의 CSV를 읽고 `figures/`에 PNG, SVG, 통계 CSV를 출력한다. 분석 방법과 데이터 제한은 [analysis/README.md](analysis/README.md), 원본 대응 관계는 [source_manifest.csv](figures/source_manifest.csv), 강건성 통계는 [robustness_summary.csv](figures/robustness_summary.csv)를 참조한다.

추가 실험 그래프는 `experiments_transfer_v1/`과 `experiments_extension_v1/` (또는 동일 이름의 원본 ZIP)을 읽어 생성한다. `figures/final_statistics.json`, `final_*_summary.csv` 및 `final_seed_pairs.csv`에 재계산한 결과를 기록한다. 각 완료 기록의 CSV 및 체크포인트 해시를 확인하고, 전후 비교와 Feedback/PPO 비교의 실제 초기 기울기 순서를 검증한다.

## 10. 보고서 및 참고문헌

- [최종 PowerPoint 보고서](docs/SDLanding_RL_Report_Final.pptx) · [PDF](docs/SDLanding_RL_Report_Final.pdf)
- Mnih et al. (2016), *Asynchronous Methods for Deep Reinforcement Learning*, ICML.
- Schulman et al. (2016), *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, ICLR.
- Schulman et al. (2017), [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
- Agarwal et al. (2021), [Deep Reinforcement Learning at the Edge of the Statistical Precipice](https://arxiv.org/abs/2108.13264), NeurIPS.
