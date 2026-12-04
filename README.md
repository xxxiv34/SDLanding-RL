# SD Landing — 강화학습을 이용한 SD 캐릭터의 안정적인 착지 제어

**Stable Landing Control of Super-Deformed Characters Using Reinforcement Learning**

Unity 물리 환경에서 큰 머리와 짧은 하체를 가진 SD 캐릭터가 낙하한 뒤 넘어지지 않고 안정적으로 기립하도록 제어하는 강화학습 프로젝트이다. Python/PyTorch로 A2C와 PPO를 직접 구현하고, 최종 대칭 PPO 정책을 ONNX로 변환하여 Unity에서 독립적으로 실행한다. ML-Agents는 Unity와 Python 간 환경 통신에 사용하며, ML-Agents 내장 학습기나 전문가 시연 데이터는 사용하지 않았다.

## 1. Windows 데모 실행

저장소의 **Releases**에서 `SDLanding_Windows_x64.zip`을 다운로드하고 전체 파일을 압축 해제한 뒤 `SD character RL.exe`를 실행한다. Unity Editor와 Python은 필요하지 않다. EXE와 함께 제공된 Data 폴더, DLL 등은 같은 위치에 유지한다.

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
| Training seed | 42 |
| Final checkpoint | 대칭 PPO 702,880 환경 step + 발목 PPO 130,000 step |

학습 과정에서 행동 공간, 제어 주파수, 관절 제어 설정 및 추가 학습 등을 비교했다. 일부 비교는 여러 환경 설정이 함께 변경된 개발 단계 비교이며 엄밀한 단일 변수 절제 실험은 아니다.

![Development milestones](figures/04_development_milestones.png)

## 4. 최종 평가 결과

최종 정책의 가중치를 고정하고 결정론적 행동으로 평가하였다. 기준 환경 (0.3 m, 머리 20%, 무작위 ±15°, 5초 기립, Seed 123)에서 85/100회 성공하였다.

강건성 평가는 초기 기울기 균등 무작위 ±10°, 평가 시드 123/456/789, 조건별 시드당 100회로 구성하였다. 3가지 높이 × 3가지 머리 질량 × 3가지 시드 × 100회, 총 2,700회이다. 머리 질량 변화에 따라 몸통 질량을 조정하여 전체 질량은 10 kg으로 유지하였다.

| 머리 질량 비율 | 0.3 m | 0.5 m | 0.8 m |
| --- | ---: | ---: | ---: |
| 10% | 300/300 (100%) | 300/300 (100%) | 289/300 (96.3%) |
| 20% | 300/300 (100%) | 300/300 (100%) | 281/300 (93.7%) |
| 30% | 300/300 (100%) | 293/300 (97.7%) | 259/300 (86.3%) |

전체 2,622/2,700회 (97.1%) 성공. 이 값은 위 9개 조건을 동일 비중으로 합산한 결과이며, 모든 낙하 상황에 대한 일반적 성공률은 아니다.

![Robustness heatmap](figures/07_robustness_heatmap.png)

![Robustness confidence intervals](figures/06_robustness_ci.png)

95% Wilson 신뢰구간은 조건별 에피소드 성공률의 불확실성을 나타낸다. 학습은 Seed 42의 한 계열에 대해 수행했으며, 평가 시드를 3개로 나눈 것은 독립적으로 학습된 모델 3개를 의미하지 않는다. 같은 시드의 초기 기울기 표본을 조건 간 재사용했으므로 조건 간 독립 표본으로 해석하지 않는다. 높은 낙하 높이와 큰 머리 질량에서는 성공률이 낮아지며, 2.5D 환경 밖의 일반화 및 실제 로봇 적용은 검증하지 않았다.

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
experiments/                 강건성 평가 등 CSV 원본
analysis/                    그래프 재생성 코드
figures/                     결과 그래프 및 통계 요약
media/                       시연 자료 (추가 시)
docs/                        발표 자료 (추가 시)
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
```

`Python/results/` 및 `experiments/`의 CSV를 읽고 `figures/`에 PNG, SVG, 통계 CSV를 출력한다. 분석 방법과 데이터 제한은 [analysis/README.md](analysis/README.md), 원본 대응 관계는 [source_manifest.csv](figures/source_manifest.csv), 강건성 통계는 [robustness_summary.csv](figures/robustness_summary.csv)를 참조한다.
