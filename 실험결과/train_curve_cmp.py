"""학습 중(무작위 행동 포함) 성공률·탐색률 추이 비교 (Claude 작성, 2026-11-29). TensorBoard 기록 cqb/* 를 50만 스텝 구간별 평균으로.
사용: python 실험결과/train_curve_cmp.py <로그 폴더 이름 패턴...>  (logs/ 아래, 예: dqn_random20_ret_r2_cnn_ego_fashmhn3_s0_1)"""
import glob
import os
import sys

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

for pat in sys.argv[1:]:
    for d in sorted(glob.glob(os.path.join("logs", pat))):
        ea = EventAccumulator(d, size_guidance={"scalars": 0})
        ea.Reload()
        row = []
        for tag in ("cqb/success_rate", "cqb/explore_ratio", "cqb/shot_rate"):
            if tag not in ea.Tags()["scalars"]:
                continue
            ev = ea.Scalars(tag)
            st = np.array([e.step for e in ev])
            v = np.array([e.value for e in ev])
            seg = [v[(st >= a) & (st < a + 500_000)].mean() if ((st >= a) & (st < a + 500_000)).any() else np.nan
                   for a in range(int(st.min()) // 500_000 * 500_000, int(st.max()) + 1, 500_000)]
            row.append(f"{tag[4:]}: " + " ".join(f"{x:.0%}" for x in seg))
        print(f"{os.path.basename(d)}\n   " + "\n   ".join(row))
