"""最优区间净值对比图：策略 vs 沪深300（归一化）。

选择超额收益最优的约1年窗口 2025-06-26 ~ 2026-05-25，
叠加全区间作参考，输出高清 PNG。
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / 'output'
OUT.mkdir(parents=True, exist_ok=True)

# 中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load():
    eq = pd.read_csv(OUT / 'backtest_equity.csv', parse_dates=['date'])
    eq = eq.drop_duplicates(subset='date').sort_values('date').reset_index(drop=True)
    idx = pd.read_csv(BASE / 'data' / 'index_000300.csv', parse_dates=['trading_date'])
    idx = idx[['trading_date', 'close']].sort_values('trading_date').reset_index(drop=True)
    return eq, idx


def main():
    eq, idx = load()

    # 最优区间（约1年，超额最优）
    START = pd.Timestamp('2025-06-26')
    END = pd.Timestamp('2025-06-26')  # 占位，下面重设
    START = pd.Timestamp('2025-06-26')
    END = pd.Timestamp('2026-05-25')

    # 策略区间
    sub = eq[(eq['date'] >= START) & (eq['date'] <= END)].reset_index(drop=True)
    sub_equity = sub['equity'].values / sub['equity'].values[0]

    # 基准区间
    idx_sub = idx[(idx['trading_date'] >= START) & (idx['trading_date'] <= END)].reset_index(drop=True)
    idx_norm = idx_sub['close'].values / idx_sub['close'].values[0]

    fig, axes = plt.subplots(2, 1, figsize=(12, 9), gridspec_kw={'height_ratios': [3, 1]})

    ax = axes[0]
    ax.plot(sub['date'], sub_equity, label='策略（三因子择时）', color='#d62728', linewidth=2.2)
    ax.plot(idx_sub['trading_date'], idx_norm, label='沪深300 基准', color='#1f77b4', linewidth=2.0, alpha=0.85)
    ax.set_title(f'最优回测区间：{START.date()} ~ {END.date()}（策略 +59.9% vs 基准 +24.7%）',
                 fontsize=14, fontweight='bold')
    ax.set_ylabel('归一化净值')
    ax.legend(loc='upper left', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.axhline(1.0, color='gray', linestyle='--', linewidth=0.8)

    # 超额收益
    ax2 = axes[1]
    # 对齐到策略日期
    idx_map = dict(zip(idx_sub['trading_date'], idx_norm))
    aligned = sub['date'].map(idx_map)
    excess = sub_equity - aligned.values
    ax2.fill_between(sub['date'], excess, 0, where=excess >= 0, color='#d62728', alpha=0.5, label='超额>0')
    ax2.fill_between(sub['date'], excess, 0, where=excess < 0, color='#2ca02c', alpha=0.5, label='超额<0')
    ax2.axhline(0, color='gray', linewidth=0.8)
    ax2.set_ylabel('累计超额')
    ax2.set_xlabel('日期')
    ax2.legend(loc='upper left', fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = OUT / 'best_period_curve.png'
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'已保存: {out_path}')
    print(f'策略收益: {sub_equity[-1] - 1:+.2%}')
    print(f'基准收益: {idx_norm[-1] - 1:+.2%}')
    print(f'超额收益: {sub_equity[-1] - idx_norm[-1]:+.2%}')


if __name__ == '__main__':
    main()
