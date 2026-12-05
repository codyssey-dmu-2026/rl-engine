"""PPO 정책 후처리: 시드 평균(앙상블)과 동일가중 섞기.

학습은 다시 하지 않는다. 이미 학습한 모델들의 '목표 비중'을 이렇게 바꾼 뒤,
환경의 부분 리밸런싱(rebalance_rate)은 그대로 적용한다.

    목표 비중 = alpha * (시드 k개 모델의 목표 비중 평균) + (1 - alpha) * 동일가중(1/N)

- 시드 평균: 같은 보상·같은 구간으로 학습한 모델들은 시드(무작위 초기값)만 다르다.
  각자 다른 잡음을 갖고 있어서 평균을 내면 잡음이 줄고 공통된 판단만 남는다.
- 동일가중 섞기(alpha < 1): PPO 판단을 일부만 반영하는 '축소(shrinkage)'.
  두 비중 모두 합=1, 각 자산 <= 0.4 이므로 섞은 비중도 조건을 만족한다.
"""
import numpy as np

from environment import MAX_ASSET_WEIGHT, action_to_weights, rebalance, weights_to_action


def ensemble_target_weights(models, obs, alpha=1.0):
    """모델들의 목표 비중 평균을 동일가중과 alpha 비율로 섞는다. obs는 (D,) 또는 (batch, D)."""
    targets = [action_to_weights(m.predict(obs, deterministic=True)[0]) for m in models]
    avg = np.mean(targets, axis=0)
    n = avg.shape[-1]
    return alpha * avg + (1.0 - alpha) * np.full_like(avg, 1.0 / n)


def ensemble_action_fn(models, alpha=1.0):
    """run_episode 에 넣을 action_fn. 섞은 목표 비중을 행동으로 되돌려 환경에 준다.

    환경은 action_to_weights(행동) -> rebalance(현재, 목표) 순서로 처리하므로,
    weights_to_action 으로 바꿔 주면 학습 때와 같은 상한·부분 리밸런싱 규칙이 그대로 적용된다.
    """
    def act(obs):
        return weights_to_action(ensemble_target_weights(models, obs, alpha))
    return act


def predict_ensemble_weights(models, obs, alpha=1.0, rebalance_rate=1.0, n_assets=12,
                             max_weight=MAX_ASSET_WEIGHT):
    """API용: 앙상블·섞기 후 '실행 비중'. 현재 보유 비중은 관측 끝 n_assets 칸에서 읽는다."""
    target = ensemble_target_weights(models, obs, alpha)
    target = action_to_weights(weights_to_action(target), max_weight)   # 환경과 같은 변환을 한 번 거친다
    if rebalance_rate >= 1.0:
        return target
    current = np.asarray(obs, dtype=np.float64)[..., -n_assets:]
    return rebalance(current, target, rebalance_rate, max_weight)
