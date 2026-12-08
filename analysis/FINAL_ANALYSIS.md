# 추가 실험 분석 재현

저장소 루트에서 `python analysis/make_final_figures.py --root .` 실행. pandas, numpy, matplotlib 필요. `experiments_transfer_v1/`, `experiments_extension_v1/` 디렉터리(또는 동일 이름 ZIP)를 유지한다. 원본 CSV는 변경하지 않는다.

- 완료 기록의 CSV/체크포인트 해시 검증: transfer 64건(52 평가 + 12 학습), extension 24건(21 평가 + 3 학습).
- 평가 결과는 실제 Unity 종료 결과를 반영한 CSV의 success/reason을 집계한다. 연장 평가의 경계 오류 복구 기록을 보존한다.
- 09~15 그래프는 추가 실험만 대상으로 한다. 01~08은 과거 개발 기록으로 유지한다.
- 95% Wilson CI는 고정 정책의 에피소드 수준 신뢰구간. 다중 학습 Seed의 오차 막대는 3 Run의 표본 표준편차이며 CI가 아니다.
- 대응 비교는 seed, episode, initial_observed_tilt가 일치하는 표본에 한한다. 학습 곡선은 단계별 원본 업데이트 통계를 그대로 표시하고 단계 경계에 점선을 표시한다.
- Legacy는 개발 과정에서 선정한 기존 배포 모델이며 신규 3개 Run과 동일 학습 절차/예산이 아니다.
