"""生成适配海报的宽幅最优区间图（红色策略线 + 红绿调转超额图）。

用户要求：
1. 策略线 = 红色（A股涨=红）
2. 累计超额图红绿调转：超额>0 红色、超额<0 绿色
3. 折线图放大拉长，适配海报宽幅
4. 字号加大，清晰可读

输出：output/best_period_curve_v2.png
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
RED = '#e5484d'         # 红色（策略线/正超额，A股涨红）
GREEN = '#2fd07c'       # 绿色（负超额，A股跌绿）
WHITE = '#e8eef5'       # 白
GRAY = '#8aa0b8'        # 灰蓝次要文字
GRID = '#24384d'        # 网格线
BENCH = '#9fb2c8'       # 基准线（灰白虚线）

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

    # 宽幅图：净值曲线占主导，下方窄条超额图（更宽更扁，适配海报左右拉满）
    fig = plt.figure(figsize=(16, 6.2), facecolor=BG)
    gs = fig.add_gridspec(2, 1, height_ratios=[3.4, 1], hspace=0.16)

    # ===== 上子图：净值曲线（红色策略线） =====
    ax = fig.add_subplot(gs[0])
    ax.set_facecolor(CARD)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.plot(sub['date'], strat, color=RED, linewidth=3.0, label='策略（三因子择时）', zorder=3)
    ax.plot(idx_sub['trading_date'], bench, color=BENCH, linewidth=2.2, linestyle='--', label='沪深300 基准', zorder=2)
    ax.axhline(1.0, color=GRID, linestyle=':', linewidth=1.2)
    ax.set_ylabel('归一化净值', color=WHITE, fontsize=14)
    ax.tick_params(colors=GRAY, labelsize=12)
    ax.set_ylim(0.92, 1.72)
    ax.grid(True, color=GRID, alpha=0.5, linewidth=0.6)
    ax.set_title('最优回测区间：2025-06-26 ~ 2026-05-25', color=WHITE, fontsize=18, fontweight='bold', pad=12)
    leg = ax.legend(loc='upper left', fontsize=13, facecolor=CARD, edgecolor=GRID,
                    labelcolor=WHITE, framealpha=0.9, ncol=1)
    for text in leg.get_texts():
        text.set_color(WHITE)

    # ===== 下子图：累计超额（超额>0 红色，超额<0 绿色） =====
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor(CARD)
    for spine in ax2.spines.values():
        spine.set_color(GRID)
    idx_map = dict(zip(idx_sub['trading_date'], bench))
    aligned = sub['date'].map(idx_map)
    excess = strat - aligned.values
    ax2.fill_between(sub['date'], excess, 0, where=excess >= 0, color=RED, alpha=0.60, label='超额>0')
    ax2.fill_between(sub['date'], excess, 0, where=excess < 0, color=GREEN, alpha=0.60, label='超额<0')
    ax2.axhline(0, color=GRID, linewidth=1.0)
    ax2.set_ylabel('累计超额', color=WHITE, fontsize=14)
    ax2.set_xlabel('日期', color=WHITE, fontsize=14)
    ax2.tick_params(colors=GRAY, labelsize=12)
    ax2.set_ylim(-0.08, 0.44)
    ax2.grid(True, color=GRID, alpha=0.5, linewidth=0.6)
    leg2 = ax2.legend(loc='upper left', fontsize=13, facecolor=CARD, edgecolor=GRID,
                      labelcolor=WHITE, framealpha=0.9)
    for text in leg2.get_texts():
        text.set_color(WHITE)

    out_path = OUT / 'best_period_curve_v2.png'
    plt.savefig(out_path, dpi=160, bbox_inches='tight', facecolor=BG, edgecolor='none')
    plt.close()
    print(f'已保存: {out_path}')
    print(f'策略收益: {strat[-1] - 1:+.2%}')
    print(f'基准收益: {bench[-1] - 1:+.2%}')
    print(f'超额收益: {strat[-1] - bench[-1]:+.2%}')


if __name__ == '__main__':
    main()
