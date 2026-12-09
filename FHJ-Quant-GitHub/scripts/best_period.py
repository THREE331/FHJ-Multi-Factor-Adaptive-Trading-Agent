"""最优回测区间扫描（基于已生成的全区间每日净值曲线）。

任务要求：找出"回测效果最好的一段时间"并报告结果。

方法：对策略每日净值曲线做滚动窗口扫描，对每个候选子区间计算：
- 策略累计收益
- 沪深300 同期累计收益
- 超额收益（策略 - 基准）
- 最大回撤、夏普
然后按不同口径（绝对收益 / 超额收益 / 夏普）各取最优，并汇总报告。

不重跑回测，直接复用 output/backtest_equity.csv（全区间 2024-02-07 ~ 2026-12-03）。
"""

import pandas as pd
import numpy as np
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / 'output'
OUT.mkdir(parents=True, exist_ok=True)

REFERENCE_EQUITY = 1_000_000.0


def load_data():
    eq = pd.read_csv(OUT / 'backtest_equity.csv', parse_dates=['date'])
    eq = eq.drop_duplicates(subset='date').sort_values('date').reset_index(drop=True)
    idx = pd.read_csv(BASE / 'data' / 'index_000300.csv', parse_dates=['trading_date'])
    idx = idx[['trading_date', 'close']].sort_values('trading_date').reset_index(drop=True)
    return eq, idx


def sharpe_of(returns, ann=245):
    r = np.asarray(returns, dtype=float)
    if len(r) < 2:
        return 0.0
    mu = r.mean()
    sd = r.std()
    return (mu / sd * math.sqrt(ann)) if sd > 1e-12 else 0.0


def max_dd_of(equity):
    e = np.asarray(equity, dtype=float)
    peak = np.maximum.accumulate(e)
    return float((e / peak - 1).min())


def scan_periods(eq, idx_close_map):
    """对策略净值做滚动窗口扫描。

    窗口长度：从 60 交易日到全区间，步长 20；
    每个窗口内再扫起始点（步长 10 交易日），避免组合爆炸。
    """
    dates = pd.to_datetime(eq['date'])
    equity = eq['equity'].values
    n = len(dates)

    # 指数对齐：用日期映射（pandas Timestamp）
    idx_date = pd.Series(list(idx_close_map.keys())).sort_values().reset_index(drop=True)
    idx_close = pd.Series([idx_close_map[d] for d in idx_date])

    results = []
    min_len = 60
    max_len = n
    len_step = 20
    start_step = 10

    for L in range(min_len, max_len + 1, len_step):
        for s in range(0, n - L + 1, start_step):
            e = s + L
            sub_eq = equity[s:e]
            strat_ret = sub_eq[-1] / sub_eq[0] - 1
            # 基准同期
            d0 = dates.iloc[s]
            d1 = dates.iloc[e - 1]
            mask = (idx_date >= d0) & (idx_date <= d1)
            if mask.sum() < 2:
                continue
            b0 = idx_close[mask].iloc[0]
            b1 = idx_close[mask].iloc[-1]
            bench_ret = b1 / b0 - 1
            excess = strat_ret - bench_ret
            daily_ret = np.diff(sub_eq) / sub_eq[:-1]
            shp = sharpe_of(daily_ret)
            mdd = max_dd_of(sub_eq)
            results.append({
                'start': str(d0.date()),
                'end': str(d1.date()),
                'n_days': int(mask.sum()),
                'strat_return': float(strat_ret),
                'bench_return': float(bench_ret),
                'excess_return': float(excess),
                'sharpe': float(shp),
                'max_drawdown': float(mdd),
            })

    df = pd.DataFrame(results)
    return df


def summarize(df, key, n_top=5, ascending=False):
    """按 key 取最优 n_top 个区间。"""
    s = df.sort_values(key, ascending=ascending).head(n_top).reset_index(drop=True)
    return s


def fmt_pct(x):
    return f'{x * 100:+.2f}%'


def main():
    eq, idx = load_data()
    # 统一用 pandas Timestamp 作为 key，避免 numpy datetime64 与 Timestamp 混用
    idx_close_map = dict(zip(pd.to_datetime(idx['trading_date']), idx['close'].values))

    print(f'全区间: {eq["date"].iloc[0].date()} ~ {eq["date"].iloc[-1].date()} ({len(eq)} 交易日)', flush=True)
    print('扫描子区间...', flush=True)

    df = scan_periods(eq, idx_close_map)
    df.to_csv(OUT / 'best_periods_full.csv', index=False)
    print(f'共扫描 {len(df)} 个子区间', flush=True)

    # 全区间基准（用于对照）
    full_strat = eq['equity'].iloc[-1] / eq['equity'].iloc[0] - 1
    full_bench = idx_close_map[eq['date'].iloc[-1]] / idx_close_map[eq['date'].iloc[0]] - 1
    print(f'\n全区间: 策略 {fmt_pct(full_strat)}, 沪深300 {fmt_pct(full_bench)}, 超额 {fmt_pct(full_strat - full_bench)}', flush=True)

    report = {}

    # 1. 超额收益最优
    best_excess = summarize(df, 'excess_return', 5)
    print('\n===== 超额收益最优的 5 个区间 =====', flush=True)
    print(best_excess[['start', 'end', 'n_days', 'strat_return', 'bench_return', 'excess_return', 'sharpe', 'max_drawdown']]
          .to_string(index=False), flush=True)
    report['best_excess'] = best_excess[['start', 'end', 'n_days', 'strat_return', 'bench_return', 'excess_return', 'sharpe', 'max_drawdown']].to_dict('records')

    # 2. 绝对收益最优
    best_abs = summarize(df, 'strat_return', 5)
    print('\n===== 绝对收益最优的 5 个区间 =====', flush=True)
    print(best_abs[['start', 'end', 'n_days', 'strat_return', 'bench_return', 'excess_return', 'sharpe', 'max_drawdown']]
          .to_string(index=False), flush=True)
    report['best_absolute'] = best_abs[['start', 'end', 'n_days', 'strat_return', 'bench_return', 'excess_return', 'sharpe', 'max_drawdown']].to_dict('records')

    # 3. 夏普最优
    best_sharpe = summarize(df, 'sharpe', 5)
    print('\n===== 夏普最优的 5 个区间 =====', flush=True)
    print(best_sharpe[['start', 'end', 'n_days', 'strat_return', 'bench_return', 'excess_return', 'sharpe', 'max_drawdown']]
          .to_string(index=False), flush=True)
    report['best_sharpe'] = best_sharpe[['start', 'end', 'n_days', 'strat_return', 'bench_return', 'excess_return', 'sharpe', 'max_drawdown']].to_dict('records')

    # 4. 固定较长窗口（约 1 年 = 245 交易日）下的最优区间，更贴近"一段时间"的语义
    yearly = df[(df['n_days'] >= 200) & (df['n_days'] <= 280)].copy()
    if len(yearly):
        best_year = summarize(yearly, 'excess_return', 3)
        print('\n===== 约1年窗口(200~280交易日)超额最优 =====', flush=True)
        print(best_year[['start', 'end', 'n_days', 'strat_return', 'bench_return', 'excess_return', 'sharpe', 'max_drawdown']]
              .to_string(index=False), flush=True)
        report['best_1year'] = best_year[['start', 'end', 'n_days', 'strat_return', 'bench_return', 'excess_return', 'sharpe', 'max_drawdown']].to_dict('records')

    report['full_period'] = {
        'start': str(eq['date'].iloc[0].date()),
        'end': str(eq['date'].iloc[-1].date()),
        'strat_return': float(full_strat),
        'bench_return': float(full_bench),
        'excess_return': float(full_strat - full_bench),
    }

    with open(OUT / 'best_periods.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)

    print(f'\n结果已保存: best_periods_full.csv / best_periods.json', flush=True)


if __name__ == '__main__':
    main()
