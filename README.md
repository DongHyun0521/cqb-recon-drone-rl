# CQB 실내 정찰 드론 강화학습

**적이 숨어 있는 건물 안을, 소형 정찰 드론이 들키지 않고 탐색한 뒤 출발점으로 돌아오도록 강화학습으로 학습시킨 프로젝트입니다.**
Gymnasium으로 부분 관측 · 움직이는 적이 있는 실내 환경을 직접 설계하고, 같은 조건에서 **PPO와 DQN**(Stable-Baselines3)을 비교했습니다.

*Reinforcement learning for an indoor reconnaissance drone (CQB scenario): custom Gymnasium environment with partial observability and moving enemies, PPO vs. DQN comparison.*

![PPO 드론이 처음 보는 건물을 탐색하고 귀환하는 장면](assets/demo_ppo.gif)

> 학습에 한 번도 쓰지 않은 평가 맵(seed 10002)에서 PPO 드론이 탐색 후 출발점으로 돌아오는 장면 (전체 시점, 215스텝에 성공).
> 파란 선: 드론 경로 · 빨간 삼각형: 적 · 붉은 칸: 적 시야

| 항목 | 내용 |
|---|---|
| 기간 | 2026년 2학기, 한성대학교 「강화학습」 기말 프로젝트 (1인) |
| 기술 | Python, Gymnasium, Stable-Baselines3 (PPO · DQN), PyTorch, Pygame |
| 결과 | 처음 보는 건물 100판에서 **PPO 81.0%**, DQN 73.4%, 학습 없는 규칙 드론 73%, 무작위 0% 성공 |

## 문제 설정

- **맵:** 20×20 격자 (바깥 1줄은 실외). 판마다 방 7~8개, 문 · 드론 전용 틈 · 창문이 있는 새 건물을 무작위로 생성해서 **맵을 외워서는 풀 수 없음**
- **적 2~4명:** 고정 · 회전 · 순찰 · 수색 4종. 시야 90도 · 2칸, 벽에 가림. 시야에 처음 들어가면 들키고, 다음 스텝에도 시야 안이면 격추. 옆 8칸에 오면 소리를 듣고 돌아봄
- **관측 (부분 관측):** 드론이 지금까지 알아낸 지도 11채널 (벽 · 통로 · 문 · 틈 · 방문 횟수 · 적 · 감시 구역 · 출발점 · 귀환 중 등), 드론을 가운데 둔 39×39
- **행동 6개:** 상 · 하 · 좌 · 우, "경계로 한 걸음"(아직 안 본 곳 쪽으로 BFS 한 칸), "출발점으로 한 걸음"
- **성공:** 안전하게 볼 수 있는 칸의 95% 탐색 → 출발점 귀환. 격추되거나 800스텝을 넘으면 실패

## 결과

| | 성공률 | 탐색률 | 완료 시간 (성공 판 평균) | 격추율 | 시간초과율 |
|---|---:|---:|---:|---:|---:|
| **PPO** | **81.0±1.2%** | **90.3%** | 221스텝 | **13.6%** | **5.4%** |
| DQN | 73.4±3.1% | 87.5% | 295스텝 | 18.0% | 8.6% |
| 규칙 드론 (학습 없음) | 73% | 85.7% | 209스텝 | 15% | 12% |
| 무작위 드론 | 0% | 29.3% | - | 6.7% | 93.3% |

학습 300만 스텝, 시드 5개, 학습에 쓰지 않은 평가 맵 100판 기준입니다.
평가 맵을 1,000판으로 늘려도 PPO 83.0%, DQN 75.1%, 규칙 드론 79.4%로 순위가 같았고, 학습량을 900만 스텝으로 늘려도 마찬가지였습니다.

<p>
<img src="assets/success_rate.png" width="49%">
<img src="assets/learning_curve.png" width="49%">
</p>

- **PPO가 규칙 드론보다 높은 이유:** 둘 다 같은 경로 계획 도구("경계로 한 걸음")를 쓰지만, PPO는 그 도구를 *언제, 어떻게* 쓸지와 적을 피하는 움직임을 학습합니다.
- **DQN이 낮은 이유:** 1등과 2등 행동의 Q값 차이가 작아 두 칸을 왕복하는 경우가 많았고, 귀환 단계를 PPO만큼 잘 구분하지 못했습니다.

## 문제를 진단하고 고친 과정

이 프로젝트에서 성능을 가장 많이 올린 것은 알고리즘 교체가 아니라 **실패 원인을 찾아 원인에 맞게 고치는 과정**이었습니다.

![귀환 임무 단계별 개선](assets/return_fix_steps.png)

| 문제 | 원인 | 해결 |
|---|---|---|
| 고정 맵에서 학습한 모델이 새 건물에서 무작위보다 못함 | 맵을 외움 | 판마다 무작위 건물 생성 + 드론 중심(egocentric) 관측 + CNN |
| 드론이 일부러 격추당함 (보상 해킹) | 오래 헤매며 받는 벌점보다 일찍 격추되는 쪽이 덜 손해 | 격추 시 남은 스텝 벌점까지 한꺼번에 부여 |
| 귀환 임무에서 DQN 성공률 5.3% | 탐색 중에도 "출발점으로" 행동을 섞어 써서 입구에서 맴돌고, 귀환 경험이 거의 없음 | 탐색 중 그 행동을 가리기(action masking) + Q값 비례(Boltzmann) 탐험 + 위험 비용 경로 → **73.4%** |
| 성공률이 높아도 숨어 있던 환경 허점 | 벽 모서리 사이로 벽 너머가 보임, 창문으로만 봐도 탐색 완료, PPO에만 보조 행동 | 직접 찾아 환경을 고치고 처음부터 다시 학습해 같은 조건에서 비교 |
| PPO를 이어 학습하다 57.7%로 급락 | 학습률 일정이 처음부터 다시 시작됨 | 최종 비교는 처음부터 같은 조건으로 학습한 모델로 함 |
| 이어 학습한 DQN이 신경망을 갱신하지 않음 | 저장된 학습 시작 스텝(300만)이 그대로 남음 | 불러온 뒤 학습 시작 스텝을 다시 설정 |

효과가 없었던 시도(이중 DQN, 가치 · 이점 분리, 기다리기 · 숨기 행동, 2스텝 앞 예측 등)도 `실험결과/`에 기록해 두었습니다.

## 내가 한 일

- 주제와 CQB(근접 전투) 시나리오 기획, MDP(상태 · 행동 · 보상 · 종료 조건) 설계
- 무작위 건물 생성 규칙과 적 4종의 행동 설계
- 환경 허점(적의 틈 감시, 벽 너머 시야, 창문 허점, 비교 조건 불공정) 발견
- 실험 방향 결정, 원인 진단, 결과 검토와 비교 분석

구현에는 AI 코딩 도구(Claude)를 활용했습니다.

## 실행 방법

**1. 설치** (Python 3.12 권장, Python 3.10에서도 시연 확인)

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu   # GPU가 있으면 cu128
pip install -r requirements.txt
```

**2. 학습된 모델 받기**

[Releases](../../releases)에서 `ppo_final_model.zip`, `dqn_final_model.zip`을 받아 아래 위치에 `final_model.zip`이라는 이름으로 넣습니다.

```
models/ppo_random20_ret_r2_cnn_ego_fashmhr5_s0/final_model.zip
models/dqn_random20_ret_r2_cnn_ego_fashmhn3kbr5_s0/final_model.zip
```

**3. 시연** (Pygame 창)

```bash
python render_demo.py --model models/ppo_random20_ret_r2_cnn_ego_fashmhr5_s0/final_model.zip --mask-home --seed 10002 --episodes 1
python render_demo.py --model models/dqn_random20_ret_r2_cnn_ego_fashmhn3kbr5_s0/final_model.zip --mask-home --seed 10002 --episodes 1
```

창 조작: `F` 드론 시점 ↔ 전체 시점, `Space` 일시정지, `+`/`-` 속도, `R` 다시 시작, `Esc` 종료. `--save-gif 파일.gif`를 붙이면 창 대신 GIF로 저장합니다.

> Windows에서 화면 배율이 125% 이상이라 창이 잘리면, 실행 전에 PowerShell에서 `$env:SDL_WINDOWS_DPI_AWARENESS="permonitorv2"`를 설정하세요.

**4. 학습** (최종 설정, 시드 0, RTX 5070 기준 PPO 약 4시간, DQN 약 7시간)

```powershell
$KW="sensor_radius=3,noise_detect=1,block_corners=1,obs_uint8=1,shot_delay=1,noise_aim=1,max_steps=800,target_relative=1,target_explore=0.95,min_safe_explore=0.9,shot_remaining_penalty=1,start_outside=1,return_home=1,home_action=1,return_no_revisit=1,return_no_reveal=1,frontier_action=1,safety_shield=1,enemy_memory=20,frontier_risk_cost=5"
python train.py --algo ppo --map random20_ret_r2 --timesteps 3000000 --net cnn --obs ego --device cuda --seed 0 --env-kw $KW --tag fashmhr5 --eval-freq 100000 --eval-episodes 20
python train.py --algo dqn --map random20_ret_r2 --timesteps 3000000 --net cnn --obs ego --device cuda --seed 0 --env-kw "$KW,home_only_returning=1" --tag fashmhn3kbr5 --eval-freq 100000 --eval-episodes 20 --dqn-lr 5e-5 --dqn-target-update 10000 --dqn-n-steps 3 --home-mask 1 --dqn-boltzmann 1
```

**5. 평가** (평가 맵 seed 10000~10099)

```bash
python 실험결과/ret_diag.py models/ppo_random20_ret_r2_cnn_ego_fashmhr5_s0 ppo final_model 100 stochm
python 실험결과/ret_diag.py models/dqn_random20_ret_r2_cnn_ego_fashmhn3kbr5_s0 dqn final_model 100 soft1m
```

## 파일 구성

| 파일 | 역할 |
|---|---|
| `envs/cqb_env.py` | 환경 본체: 관측 · 행동 · 보상 · 격추 판정 · 경로 계획(BFS, 위험 비용 Dijkstra) · 안전 방패 · 적 기억 |
| `envs/mapgen.py` | 무작위 건물 생성 (BSP 방 나누기, 문 · 틈 · 창문, 적 배치) |
| `envs/enemies.py` | 적 4종(고정 · 회전 · 순찰 · 수색) 움직임 |
| `envs/maps.py` | 타일 · 맵 정의 |
| `envs/renderer.py` | Pygame 화면 (드론 시점 / 전체 시점, 상태 패널) |
| `networks.py` | PPO · DQN 공용 CNN |
| `train.py` | PPO · DQN 학습, 최고 모델 · 체크포인트 저장 |
| `home_mask.py` | 탐색 중 귀환 행동 가리기, DQN Boltzmann 탐험 |
| `dqn_extras.py` | DQN 확장 실험 (효과가 없어 최종에는 사용 안 함) |
| `evaluate.py` · `render_demo.py` · `test_env.py` | 평가, 시연 · GIF 저장, 환경 규격 검사 |
| `실험결과/` | 실험 실행 · 진단 스크립트와 평가 기록 |

## 참고

- Schulman et al. (2017), *Proximal Policy Optimization Algorithms*
- Mnih et al. (2015), *Human-level control through deep reinforcement learning*
- Alshiekh et al. (2018), *Safe Reinforcement Learning via Shielding*
- Chaplot et al. (2020), *Learning to Explore using Active Neural SLAM*
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io) · [Gymnasium](https://gymnasium.farama.org)
