"""시드 평균 + 동일가중 섞기 후보 비교 (재학습 없음).

1) 검증 단계: 후보 전부를 12개월 검증 구간에서 돌려 '윈도우별 검증 샤프의 평균'으로 순위를 매긴다.
     python tune_ensemble.py --stage val --rebalance-rate 0.05 --val-months 12
2) 테스트 단계: 검증 1위 설정 하나만 2022~2025 test 구간에 한 번 돌린다.
     python tune_ensemble.py --stage test --rebalance-rate 0.05 --val-months 12 --pick simple:ensemble:0.5

후보 = 보상 변형(5) x 방식(single: 시드 하나씩 / ensemble: 시드 평균) x 섞는 비율 alpha(1, 0.75, 0.5, 0.25)
(결과 CSV에서는 섞는 비율을 'mix' 컬럼으로 저장한다. 'alpha' 는 지표 이름(젠센 알파)과 겹쳐서)
single 은 시드별 결과를 다시 평균 내서 '시드 하나를 쓸 때의 기대 성과'로 비교한다.
결과: models/ensemble_{stage}{꼬리표}.csv (후보별 요약), models/ensemble_{stage}{꼬리표}_daily.csv
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import load_walk_forward_window, resolve_data_dir
from ensemble import ensemble_action_fn
from evaluate import (DEFAULT_BENCHMARK, MODELS_DIR, PPO_VARIANTS, benchmark_returns, build_eval_env,
                      load_ppo, model_path)
from metrics import compute_metrics
from model_meta import add_trading_args, check_compatible, load_meta, trading_tag
from rollout import equal_weight_action_fn, run_episode


def load_models(data, stage, variant, seeds, tag, rebalance_rate, lookback):
    models = []
    for seed in seeds:
        path = model_path(MODELS_DIR, stage, data.window, variant, seed, tag)
        meta = load_meta(path)
        if meta is None:
            raise FileNotFoundError(f"모델 또는 메타가 없습니다: {path}")
        check_compatible(meta, data, build_eval_env(data, stage, lookback, rebalance_rate))
        models.append(load_ppo(path))
    return models


def run(data, stage, lookback, rebalance_rate, action_fn):
    env = build_eval_env(data, stage, lookback, rebalance_rate)
    return run_episode(env, action_fn)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--stage", default="val", choices=["val", "test"])
    parser.add_argument("--windows", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--variants", nargs="+", default=[v["name"] for v in PPO_VARIANTS])
    parser.add_argument("--alphas", type=float, nargs="+", default=[1.0, 0.75, 0.5, 0.25])
    parser.add_argument("--modes", nargs="+", default=["single", "ensemble"], choices=["single", "ensemble"])
    parser.add_argument("--pick", default=None,
                        help="test 단계에서 돌릴 설정 하나 '변형:방식:alpha' (예: simple:ensemble:0.5)")
    parser.add_argument("--lookback", type=int, default=20)
    parser.add_argument("--benchmark", default=DEFAULT_BENCHMARK)
    add_trading_args(parser)
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    tag = trading_tag(args.rebalance_rate, args.turnover_penalty, args.val_months)

    if args.pick:                                        # 설정 하나만 (test 단계용)
        v, mode, a = args.pick.split(":")
        args.variants, args.modes, args.alphas = [v], [mode], [float(a)]
    elif args.stage == "test":
        raise SystemExit("test 단계는 검증으로 고른 설정 하나만 --pick 으로 돌리세요")

    data_dir = resolve_data_dir(args.data_dir)
    frames = []

    def add(df, data, variant, mode, seed, mix, bench):
        df = df.copy()
        df["benchmark_return"] = bench.reindex(df.index).to_numpy()
        # 섞는 비율은 'mix' 라는 이름으로 저장한다 (지표 'alpha'(젠센 알파)와 이름이 겹치지 않게)
        df["window"], df["variant"], df["mode"], df["seed"], df["mix"] = data.window, variant, mode, seed, mix
        frames.append(df)

    for w in args.windows:
        data = load_walk_forward_window(w, data_dir, val_months=args.val_months)
        bench = benchmark_returns(data, args.stage, args.benchmark)
        ew = run(data, args.stage, args.lookback, args.rebalance_rate, equal_weight_action_fn(len(data.tickers)))
        add(ew, data, "EqualWeight", "-", "-", 0.0, bench)
        for variant in args.variants:
            models = load_models(data, args.stage, variant, args.seeds, tag, args.rebalance_rate, args.lookback)
            for alpha in args.alphas:
                if "single" in args.modes:
                    for seed, m in zip(args.seeds, models):
                        df = run(data, args.stage, args.lookback, args.rebalance_rate, ensemble_action_fn([m], alpha))
                        add(df, data, variant, "single", seed, alpha, bench)
                if "ensemble" in args.modes:
                    df = run(data, args.stage, args.lookback, args.rebalance_rate, ensemble_action_fn(models, alpha))
                    add(df, data, variant, "ensemble", "avg", alpha, bench)
        print(f"window {w} 완료", flush=True)

    daily = pd.concat(frames)
    daily.index.name = "date"
    keys = ["variant", "mode", "seed", "mix"]

    # 윈도우별 지표 -> 후보별 '윈도우 평균 샤프' (선택 기준)
    per_window = []
    for k, g in daily.groupby(["window"] + keys, sort=False):
        m = compute_metrics(g["net_return"], g["turnover"], benchmark=g["benchmark_return"])
        per_window.append(dict(zip(["window"] + keys, k), **m))
    per_window = pd.DataFrame(per_window)

    # 윈도우를 이어붙인 전체 기간 지표 (test 보고용, evaluate.py 와 같은 방식)
    walk = []
    for k, g in daily.groupby(keys, sort=False):
        g = g.sort_index()
        m = compute_metrics(g["net_return"], g["turnover"], benchmark=g["benchmark_return"])
        walk.append(dict(zip(keys, k), **{f"wf_{x}": m[x] for x in ("sharpe", "cum_return", "max_mdd",
                                                                       "avg_turnover", "alpha")}))
    walk = pd.DataFrame(walk)

    cand = (per_window.groupby(["variant", "mode", "mix"], sort=False)
            .agg(window_mean_sharpe=("sharpe", "mean"), window_mean_mdd=("max_mdd", "mean"),
                 avg_turnover=("avg_turnover", "mean")).reset_index())
    wf = walk.groupby(["variant", "mode", "mix"], sort=False)[
        ["wf_sharpe", "wf_cum_return", "wf_max_mdd", "wf_avg_turnover"]].mean().reset_index()
    cand = cand.merge(wf, on=["variant", "mode", "mix"]).sort_values("window_mean_sharpe", ascending=False)

    out = Path(MODELS_DIR) / f"ensemble_{args.stage}{tag}.csv"
    if args.pick:
        out = out.with_name(out.stem + f"_{args.pick.replace(':', '_')}.csv")
    cand.to_csv(out, index=False)
    per_window.to_csv(out.with_name(out.stem + "_windows.csv"), index=False)
    daily.reset_index()[["date", "window", "variant", "mode", "seed", "mix", "net_return",
                         "benchmark_return", "drawdown", "turnover"]].to_csv(
        out.with_name(out.stem + "_daily.csv"), index=False)

    with pd.option_context("display.width", 200):
        print(cand.round(3).to_string(index=False))
    print(f"\n저장: {out}")


if __name__ == "__main__":
    main()
