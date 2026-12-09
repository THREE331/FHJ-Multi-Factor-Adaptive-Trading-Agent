"""生成深色风格的最优区间净值对比图（适配深色海报）。

配色对齐海报：深蓝黑背景、青绿色策略线、灰白基准线、灰蓝网格。
内容 = 之前截图里的图（最优区间 2025-06-26 ~ 2026-05-25，策略 +59.9% vs 基准 +24.7%）。
输出：output/best_period_curve_dark.png（透明或深色背景，供嵌入 PDF）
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

# 海报配色
BG = '#0d1b2a'          # 深蓝黑背景
CARD = '#16283c'        # 卡片深蓝
CYAN = '#3ee8b5'        # 青绿主强调（策略线/正超额）
GOLD = '#f5b942'        # 金黄辅助
WHITE = '#e8eef5'       # 白
GRAY = '#8aa0b8'        # 灰蓝次要文字
GRID = '#24384d'        # 网格线
BENCH = '#c7d4e0'       # 基准线（灰白）
NEG = '#d9534f'         # 负超额（暗红，或用青绿互补）
POS_FILL = '#3ee8b5'    # 正超额填充（青绿）
NEG_FILL = '#c0392b'    # 负超额填充（暗红）

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def main():
    eq = pd.read_csv(OUT / 'backtest_equity.csv', parse_dates=['date'])
    eq = eq.drop_duplicates(subset='date').sort_values('date').reset_index(drop=True)
    idx = pd.read_csv(BASE / 'data' / 'index_000300.csv', parse_dates=['trading_date'])
    idx = idx[['trading_date', 'close']].sort_values('trading_date').reset_index(drop=True)

    START = pd.Timestamp('2025-06-26')
    END = pd.Timestamp('2026-05-25')

    sub = eq[(eq['date'] >= START) & (eq['date'] <= END)].reset_index(drop=True)
    strat = sub['equity'].values / sub['equity'].values[0]

    idx_sub = idx[(idx['trading_date'] >= START) & (idx['trading_date'] <= END)].reset_index(drop=True)
    bench = idx_sub['close'].values / idx_sub['close'].values[0]

    fig = plt.figure(figsize=(10, 7.2), facecolor=BG)
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.28)

    # 上子图：净值曲线
    ax = fig.add_subplot(gs[0])
    ax.set_facecolor(CARD)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.plot(sub['date'], strat, color=CYAN, linewidth=2.4, label='策略（三因子择时）')
    ax.plot(idx_sub['trading_date'], bench, color=BENCH, linewidth=2.0, linestyle='--', label='沪深300 基准')
    ax.axhline(1.0, color=GRID, linestyle=':', linewidth=1.0)
    ax.set_ylabel('归一化净值', color=WHITE, fontsize=11)
    ax.tick_params(colors=GRAY, labelsize=9)
    ax.set_ylim(0.95, 1.70)
    ax.grid(True, color=GRID, alpha=0.5, linewidth=0.6)
    ax.set_title('最优回测区间：2025-06-26 ~ 2026-05-25', color=WHITE, fontsize=14, fontweight='bold', pad=10)
    leg = ax.legend(loc='upper left', fontsize=10, facecolor=CARD, edgecolor=GRID,
                    labelcolor=WHITE, framealpha=0.9)
    for text in leg.get_texts():
        text.set_color(WHITE)

    # 下子图：累计超额
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor(CARD)
    for spine in ax2.spines.values():
        spine.set_color(GRID)
    idx_map = dict(zip(idx_sub['trading_date'], bench))
    aligned = sub['date'].map(idx_map)
    excess = strat - aligned.values
    ax2.fill_between(sub['date'], excess, 0, where=excess >= 0, color=POS_FILL, alpha=0.55, label='超额>0')
    ax2.fill_between(sub['date'], excess, 0, where=excess < 0, color=NEG_FILL, alpha=0.55, label='超额<0')
    ax2.axhline(0, color=GRID, linewidth=0.8)
    ax2.set_ylabel('累计超额', color=WHITE, fontsize=11)
    ax2.set_xlabel('日期', color=WHITE, fontsize=11)
    ax2.tick_params(colors=GRAY, labelsize=9)
    ax2.set_ylim(-0.06, 0.42)
    ax2.grid(True, color=GRID, alpha=0.5, linewidth=0.6)
    leg2 = ax2.legend(loc='upper left', fontsize=10, facecolor=CARD, edgecolor=GRID,
                      labelcolor=WHITE, framealpha=0.9)
    for text in leg2.get_texts():
        text.set_color(WHITE)

    out_path = OUT / 'best_period_curve_dark.png'
    plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor=BG, edgecolor='none')
    plt.close()
    print(f'已保存: {out_path}')
    print(f'策略收益: {strat[-1] - 1:+.2%}')
    print(f'基准收益: {bench[-1] - 1:+.2%}')
    print(f'超额收益: {strat[-1] - bench[-1]:+.2%}')


if __name__ == '__main__':
    main()
