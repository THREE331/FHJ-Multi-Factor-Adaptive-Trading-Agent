"""FHJ Quant 三因子择时策略回测（最终版，性能优化）。

严格还原最新策略：
- 三因子选股：动量 65% + 低波 25% + 资金流 10%
  动量 = 20日窗口内跳过最近5日，用较早15日累计涨幅（adjusted[-6]/adjusted[-21]-1）
- 大盘择时：沪深300 双条件三档仓位，连续2日熊市确认后空仓
- 趋势门禁 + 行业/相关性分散 + 等权 + T+1 + 整手 + 手续费
- 个股双止损（软2.5σ / 硬2×软线）+ 组合降档（-4%/-6%）
- 换股缓冲：持仓≥5交易日才允许换出

回测口径：
- T 日收盘后产生信号，T+1 日开盘价成交
- 初始资金 100 万；买入手续费 0.025%，卖出 0.05%；整手 100 股
- 与沪深300 基准对照

性能优化：数据预组织为纯 dict，避免 pandas MultiIndex 逐行查询。
"""

import pandas as pd
import numpy as np
import json
import math
import statistics
from pathlib import Path

# 项目根目录（scripts 的上一级）；数据与输出相对定位，避免硬编码个人路径
BASE = Path(__file__).resolve().parent.parent
DATA = BASE / 'data'
OUT = BASE / 'output'
OUT.mkdir(parents=True, exist_ok=True)

# ===== 策略参数 =====
TOP_N = 8
W_MOM = 0.65
W_LOWVOL = 0.25
W_MF = 0.10
MOMENTUM_LOOKBACK = 20
MOMENTUM_SKIP_RECENT = 5
UNIVERSE_TOP_K = 800
MIN_LIST_DAYS = 60
MIN_AVG_AMOUNT = 30_000_000
MIN_BARS = 25
HISTORY_DAYS = 30
MAX_CORRELATION = 0.90
LOT = 100
REFERENCE_EQUITY = 1_000_000.0
MAX_LOT_EQUITY_PCT = 0.025
SINGLE_STOCK_CAP = 0.15
BULL_WEIGHT = 0.70
NEUTRAL_WEIGHT = 0.45
BEAR_UNCONFIRMED_WEIGHT = 0.20
BEAR_WEIGHT = 0.0
BEAR_CONFIRM_DAYS = 2
HOLD_MIN_DAYS = 5
MONEYFLOW_MIN_POS_DAYS = 3
COMMISSION = 0.00025
SELL_TAX = 0.00050
PORT_DOWNGRADE = 0.04
PORT_EXIT = 0.06


def midranks(values):
    ordered = sorted(values, key=lambda k: (values[k], k))
    n = len(ordered)
    if n <= 1:
        return dict.fromkeys(ordered, 0.0)
    result = {}
    first = 0
    while first < n:
        last = first + 1
        while last < n and values[ordered[last]] == values[ordered[first]]:
            last += 1
        score = (first + last - 1) / (2 * (n - 1)) - 0.5
        for k in ordered[first:last]:
            result[k] = score
        first = last
    return result


class Backtest:
    def __init__(self):
        print('加载数据...', flush=True)
        idx = pd.read_csv(DATA / 'index_000300.csv', parse_dates=['trading_date'])
        sec = pd.read_csv(DATA / 'securities.csv', dtype={'symbol': str},
                          parse_dates=['listing_start_date', 'listing_end_date'])
        daily = pd.read_csv(DATA / 'stock_daily.csv', dtype={'symbol': str},
                            parse_dates=['trading_date'])
        adj = pd.read_csv(DATA / 'adj_factors.csv', dtype={'symbol': str},
                          parse_dates=['trading_date'])
        flow = pd.read_csv(DATA / 'moneyflow.csv', dtype={'symbol': str},
                           parse_dates=['trading_date'])

        print(f'  指数 {len(idx)}, 日线 {len(daily)}, 复权 {len(adj)}, 资金流 {len(flow)}, 证券 {len(sec)}', flush=True)

        # 指数收盘序列
        self.idx_close = dict(zip(idx['trading_date'], idx['close']))
        self.calendar = sorted(self.idx_close.keys())
        self.date_to_pos = {d: i for i, d in enumerate(self.calendar)}

        # 证券元信息
        self.sec = {}
        for _, r in sec.iterrows():
            self.sec[r['symbol']] = r

        # ===== 构建 numpy 矩阵（日期 × 股票）=====
        print('  构建矩阵...', flush=True)
        # 主板股票列表（按 symbol 排序）
        board_syms = sorted(s for s in self.sec if s[:2] in ('60', '00'))
        self.board_syms = board_syms
        self.sym_to_col = {s: i for i, s in enumerate(board_syms)}
        n_syms = len(board_syms)
        n_days = len(self.calendar)

        # close_matrix, open_matrix, amount_matrix, prev_close_matrix, adj_matrix
        self.close_m = np.full((n_days, n_syms), np.nan)
        self.open_m = np.full((n_days, n_syms), np.nan)
        self.amount_m = np.full((n_days, n_syms), np.nan)
        self.prev_close_m = np.full((n_days, n_syms), np.nan)
        self.adj_m = np.ones((n_days, n_syms))

        # 用 groupby 填充（daily 按 trading_date 索引到 calendar 位置，symbol 索引到列）
        print('    填充日线矩阵...', flush=True)
        dpos = daily['trading_date'].map(self.date_to_pos).values
        cpos = daily['symbol'].map(self.sym_to_col).values
        valid = ~pd.isna(dpos) & ~pd.isna(cpos)
        dpos = dpos[valid].astype(int)
        cpos = cpos[valid].astype(int)
        self.close_m[dpos, cpos] = daily['close'].values[valid]
        self.open_m[dpos, cpos] = daily['open'].values[valid]
        self.amount_m[dpos, cpos] = daily['amount'].values[valid]
        self.prev_close_m[dpos, cpos] = daily['pre_close'].values[valid]
        del daily, valid

        print('    填充复权矩阵...', flush=True)
        dpos = adj['trading_date'].map(self.date_to_pos).values
        cpos = adj['symbol'].map(self.sym_to_col).values
        valid = ~pd.isna(dpos) & ~pd.isna(cpos)
        self.adj_m[dpos[valid].astype(int), cpos[valid].astype(int)] = adj['adjustment_factor'].values[valid]
        del adj, valid

        # 资金流矩阵（net = buy_lg - sell_lg + buy_elg - sell_elg）
        print('    填充资金流矩阵...', flush=True)
        self.flow_net_m = np.full((n_days, n_syms), np.nan)
        net = flow['buy_lg_amount'].values - flow['sell_lg_amount'].values \
            + flow['buy_elg_amount'].values - flow['sell_elg_amount'].values
        dpos = flow['trading_date'].map(self.date_to_pos).values
        cpos = flow['symbol'].map(self.sym_to_col).values
        valid = ~pd.isna(dpos) & ~pd.isna(cpos)
        self.flow_net_m[dpos[valid].astype(int), cpos[valid].astype(int)] = net[valid]
        del flow, net, valid

        # 每日主板股票池：哪些股票当天有有效 close 且满足基本条件
        # 预计算每个交易日有哪些股票有数据（close>0 且 amount>=0）
        print('    构建每日股票池...', flush=True)
        self.valid_mask = (~np.isnan(self.close_m)) & (self.close_m > 0) & (self.amount_m >= 0)

        # 证券的上市天数、ST、退市过滤预计算（静态部分）
        print('  数据组织完成', flush=True)

    def market_timing(self, day):
        """沪深300 双条件择时。返回 (regime, budget, bear_count)。"""
        pos = self.date_to_pos.get(day)
        if pos is None or pos < HISTORY_DAYS - 1:
            return 'unknown', NEUTRAL_WEIGHT, 0
        # 最近 HISTORY_DAYS 日收盘价（与原 agent 一致，calendar_before 返回最近30日）
        prices = [self.idx_close.get(self.calendar[i]) for i in range(pos - HISTORY_DAYS + 1, pos + 1)]
        if any(p is None for p in prices):
            return 'unknown', NEUTRAL_WEIGHT, 0
        last_window = prices[-25:]
        current = statistics.fmean(last_window[-20:])
        prior = statistics.fmean(last_window[:20])
        checks = int(last_window[-1] > current) + int(current > prior)
        regime = ['bear', 'neutral', 'bull'][checks]
        budget = [BEAR_UNCONFIRMED_WEIGHT, NEUTRAL_WEIGHT, BULL_WEIGHT][checks]
        # 连续熊市天数：从最近一天往回数，有多少个连续 25 日窗口满足熊市条件
        bear_count = 0
        for end in range(len(prices), 24, -1):
            window = prices[end - 25:end]
            if any(x is None for x in window):
                break
            moving = statistics.fmean(window[-20:])
            lagged = statistics.fmean(window[:20])
            if window[-1] > moving or moving > lagged:
                break
            bear_count += 1
            if bear_count >= BEAR_CONFIRM_DAYS:
                break
        return regime, budget, bear_count

    def score_stock(self, code, day):
        """计算单只股票在 day 的因子分（numpy 向量化）。返回 dict 或 None。"""
        col = self.sym_to_col.get(code)
        if col is None:
            return None
        pos = self.date_to_pos.get(day)
        if pos is None or pos < MIN_BARS - 1:
            return None
        start = pos - MIN_BARS + 1
        close = self.close_m[start:pos + 1, col]
        amount = self.amount_m[start:pos + 1, col]
        prev_close = self.prev_close_m[start:pos + 1, col]
        adjf = self.adj_m[start:pos + 1, col]
        if np.any(np.isnan(close)) or np.any(close <= 0) or np.any(np.isnan(amount)) or np.any(amount < 0):
            return None
        # 复权
        if np.any(np.isnan(adjf)):
            # raw fallback：校验无除权跳变
            if any(pd.isna(pc) or not math.isclose(pc, last, rel_tol=1e-8, abs_tol=1e-6)
                   for pc, last in zip(prev_close[1:], close[:-1])):
                return None
            adjusted = close
        else:
            adjusted = close * adjf
        if not np.all(adjusted > 0):
            return None
        if np.mean(amount[-20:]) < MIN_AVG_AMOUNT:
            return None
        returns = adjusted[-20:] / adjusted[-21:-1] - 1
        momentum = adjusted[-1 - MOMENTUM_SKIP_RECENT] / adjusted[-1 - MOMENTUM_LOOKBACK] - 1
        sigma = float(np.std(returns))
        ma20 = float(np.mean(adjusted[-20:]))
        # 资金流（最近5日）
        fnet = self.flow_net_m[start:pos + 1, col][-5:]
        flow_ok = not np.any(np.isnan(fnet)) and np.all(fnet >= -1e9)
        flow_active = flow_ok and int(np.sum(fnet > 0)) >= MONEYFLOW_MIN_POS_DAYS
        flow_value = float(np.sum(fnet)) / float(np.sum(amount[-5:])) if flow_active else None
        return {
            'price': float(close[-1]),
            'momentum': float(momentum),
            'sigma': sigma,
            'returns': list(returns),
            'trend': bool(adjusted[-1] > ma20),
            'strict': bool(adjusted[-1] > ma20 and np.mean(adjusted[-5:]) > ma20 and momentum > 0),
            'flow': flow_value,
            'flow_ok': flow_ok,
        }

    def build_universe(self, day):
        """构建当日股票池（主板 + 过滤），返回按成交额排序的候选代码。"""
        pos = self.date_to_pos.get(day)
        if pos is None:
            return []
        valid_cols = np.where(self.valid_mask[pos])[0]
        shortlist = []
        for col in valid_cols:
            code = self.board_syms[col]
            meta = self.sec.get(code)
            if meta is not None:
                name = str(meta.get('name', '')).upper()
                listed = meta.get('listing_start_date')
                delisted = meta.get('listing_end_date')
                if 'ST' in name or '退' in name:
                    continue
                if listed is None or pd.isna(listed) or (day - listed).days < MIN_LIST_DAYS:
                    continue
                if delisted is not None and not pd.isna(delisted) and delisted <= day:
                    continue
            price = self.close_m[pos, col]
            if price * LOT <= REFERENCE_EQUITY * MAX_LOT_EQUITY_PCT:
                shortlist.append((code, self.amount_m[pos, col]))
        shortlist.sort(key=lambda x: (-x[1], x[0]))
        return [c for c, _ in shortlist[:UNIVERSE_TOP_K]]

    def select_stocks(self, scored):
        strict = [c for c, r in scored.items() if r['strict']]
        relaxed = len(strict) < 3
        pool = [c for c, r in scored.items() if r['trend']] if relaxed else strict
        size = min(TOP_N, 3) if relaxed else TOP_N
        if not pool:
            return [], {}
        mom = midranks({c: scored[c]['momentum'] for c in pool})
        lowvol = midranks({c: -scored[c]['sigma'] for c in pool})
        flow_usable = {c: scored[c]['flow'] for c in pool if scored[c]['flow'] is not None}
        if not flow_usable:
            scores = {c: 0.55 * mom[c] + 0.45 * lowvol[c] for c in pool}
        else:
            flow_rank = midranks(flow_usable)
            scores = {c: W_MOM * mom[c] + W_LOWVOL * lowvol[c] + W_MF * flow_rank.get(c, 0.0) for c in pool}
        chosen = []
        for code in sorted(pool, key=lambda c: (-scores[c], c)):
            blocked = False
            for other in chosen:
                try:
                    corr = statistics.correlation(scored[code]['returns'], scored[other]['returns'])
                except statistics.StatisticsError:
                    continue
                if corr > MAX_CORRELATION:
                    blocked = True
                    break
            if blocked:
                continue
            chosen.append(code)
            if len(chosen) >= size:
                break
        return chosen, scores

    def run(self):
        cash = REFERENCE_EQUITY
        positions = {}  # code -> {qty, avg_cost, hold_days, soft_stop}
        init_equity = REFERENCE_EQUITY
        risk_level = 0  # 日内组合降档：0=正常 1=降档 2=清仓（每日开盘重置）
        prev_equity = REFERENCE_EQUITY  # 前一日收盘权益
        records = []
        trades = []

        # 预热期：跳过前 MIN_BARS 天（数据不足）
        # 实际信号从 calendar[MIN_BARS] 开始，但指数数据 2024-01-02 起，
        # 择时需 25 日窗口，所以真正的首个信号日由 market_timing 的 len<25 判断自然截断
        signal_dates = self.calendar[MIN_BARS:]

        # 记录每个 signal_date 的下一交易日映射
        date_index = {d: i for i, d in enumerate(self.calendar)}

        for day in signal_dates:
            # ===== 盘前信号（T日收盘后）=====
            regime, budget, bear_count = self.market_timing(day)

            # 组合降档：risk_level 覆盖择时预算
            if risk_level >= 2:
                budget = 0.0
            elif risk_level == 1:
                budget = min(budget, 0.5 if budget > 0.5 else (0.1 if budget > 0.1 else 0.0))

            scored = {}
            if bear_count >= BEAR_CONFIRM_DAYS or risk_level >= 2:
                target_codes = []
                target_budget = 0.0
            else:
                codes = self.build_universe(day)
                for code in codes:
                    r = self.score_stock(code, day)
                    if r is not None:
                        scored[code] = r
                chosen, scores = self.select_stocks(scored)
                target_codes = chosen
                target_budget = budget if chosen else 0.0

            # 目标等权 + 软止损线
            target_weights = {}
            soft_stops = {}
            if target_codes:
                w = target_budget / len(target_codes)
                for c in target_codes:
                    target_weights[c] = w
                    soft_stops[c] = min(0.06, max(0.02, 2.5 * scored[c]['sigma']))

            # ===== T+1 执行 =====
            idx = date_index[day]
            exec_day = self.calendar[idx + 1] if idx + 1 < len(self.calendar) else None

            if exec_day is not None:
                epos = self.date_to_pos.get(exec_day)
                prices_today = {}
                for c in set(list(positions.keys()) + list(target_weights.keys())):
                    col = self.sym_to_col.get(c)
                    if col is None or epos is None:
                        continue
                    o = self.open_m[epos, col]
                    if not np.isnan(o) and o > 0:
                        prices_today[c] = float(o)

                # 计算当前权益（用于权重判断）
                cur_eq = cash + sum(
                    positions[c]['qty'] * prices_today.get(c, positions[c]['avg_cost']) for c in positions)

                # 1. 止损（优先于换股，独立风险卖出不受缓冲期限制）
                for code in list(positions.keys()):
                    if code not in prices_today:
                        continue
                    price = prices_today[code]
                    loss = 1 - price / positions[code]['avg_cost']
                    soft = positions[code].get('soft_stop', 0.04)
                    hard = soft * 2
                    if loss >= hard:
                        qty = positions[code]['qty']
                        cash += qty * price * (1 - COMMISSION - SELL_TAX)
                        trades.append((str(exec_day.date()), code, 'SELL', round(price, 3), qty, 'hard_stop'))
                        del positions[code]
                    elif loss >= soft and not positions[code].get('soft_capped', False):
                        # 软止损：减半（首次触发），之后禁止加仓
                        qty = positions[code]['qty']
                        sell_qty = (qty // (2 * LOT)) * LOT
                        if sell_qty > 0:
                            cash += sell_qty * price * (1 - COMMISSION - SELL_TAX)
                            positions[code]['qty'] -= sell_qty
                            positions[code]['soft_capped'] = True
                            trades.append((str(exec_day.date()), code, 'SELL', round(price, 3), sell_qty, 'soft_stop'))

                # 2. 卖出：不在目标名单且持有满缓冲期（换股）
                for code in list(positions.keys()):
                    if code not in target_weights and positions[code]['hold_days'] >= HOLD_MIN_DAYS and code in prices_today:
                        qty = positions[code]['qty']
                        price = prices_today[code]
                        cash += qty * price * (1 - COMMISSION - SELL_TAX)
                        trades.append((str(exec_day.date()), code, 'SELL', round(price, 3), qty, 'rebalance'))
                        del positions[code]

                # 3. 买入/加仓到目标权重，但总持仓数 ≤ TOP_N
                # 关键约束（还原原策略）：缓冲期旧仓占用名额，新候选只能买入剩余名额
                retained = set(positions.keys())  # 卖出后仍持有的旧仓
                new_slots = max(0, TOP_N - len(retained))
                # 按目标顺序买入（target_codes 已按分数排序）
                for code in target_codes:
                    if code not in prices_today:
                        continue
                    # 已经在持仓（保留的旧仓）→ 加仓到目标权重
                    if code in positions:
                        price = prices_today[code]
                        w = target_weights.get(code, 0.0)
                        target_qty = int(w * cur_eq / price / LOT) * LOT
                        cur_qty = positions[code]['qty']
                        # 单股上限 15%
                        cap_qty = int(SINGLE_STOCK_CAP * cur_eq / price / LOT) * LOT
                        target_qty = min(target_qty, cap_qty)
                        if target_qty > cur_qty:
                            buy_qty = target_qty - cur_qty
                            cost = buy_qty * price * (1 + COMMISSION)
                            if cost <= cash:
                                cash -= cost
                                old_qty = positions[code]['qty']
                                old_cost = positions[code]['avg_cost']
                                positions[code]['qty'] = old_qty + buy_qty
                                positions[code]['avg_cost'] = (old_qty * old_cost + buy_qty * price) / (old_qty + buy_qty)
                                trades.append((str(exec_day.date()), code, 'BUY', round(price, 3), buy_qty, 'add'))
                    else:
                        # 新候选：只有剩余名额才买入
                        if new_slots <= 0:
                            continue
                        price = prices_today[code]
                        w = target_weights.get(code, 0.0)
                        target_qty = int(w * cur_eq / price / LOT) * LOT
                        cap_qty = int(SINGLE_STOCK_CAP * cur_eq / price / LOT) * LOT
                        target_qty = min(target_qty, cap_qty)
                        if target_qty >= LOT:
                            cost = target_qty * price * (1 + COMMISSION)
                            if cost <= cash:
                                cash -= cost
                                positions[code] = {'qty': target_qty, 'avg_cost': price, 'hold_days': 0,
                                                   'soft_stop': soft_stops.get(code, 0.04)}
                                trades.append((str(exec_day.date()), code, 'BUY', round(price, 3), target_qty, 'target'))
                                new_slots -= 1

                for c in positions:
                    positions[c]['hold_days'] += 1

            # ===== 收盘估值 =====
            val_day = exec_day if exec_day else day
            vpos = self.date_to_pos.get(val_day)
            equity_today = cash
            for c, pos in positions.items():
                col = self.sym_to_col.get(c)
                p = None
                if col is not None and vpos is not None:
                    cl = self.close_m[vpos, col]
                    if not np.isnan(cl):
                        p = float(cl)
                equity_today += pos['qty'] * (p if p is not None else pos['avg_cost'])

            # ===== 组合降档：基于单日亏损更新 risk_level（日内风控，次日恢复）=====
            if prev_equity > 0:
                daily_loss = 1 - equity_today / prev_equity
                if daily_loss >= PORT_EXIT - 1e-12:
                    # 单日暴跌 ≥6%：下一交易日清仓（risk_level=2，仅次日生效）
                    risk_level = 2
                    # 当日收盘清仓（近似盘中止损）
                    for c in list(positions.keys()):
                        col = self.sym_to_col.get(c)
                        if col is not None and vpos is not None:
                            cl = self.close_m[vpos, col]
                            if not np.isnan(cl):
                                cash += positions[c]['qty'] * float(cl) * (1 - COMMISSION - SELL_TAX)
                                del positions[c]
                elif daily_loss >= PORT_DOWNGRADE - 1e-12:
                    # 单日亏损 ≥4%：下一交易日降档
                    risk_level = 1
                else:
                    risk_level = 0
            prev_equity = equity_today

            records.append({
                'date': str(val_day.date()),
                'equity': round(equity_today, 2),
                'cash': round(cash, 2),
                'n_stocks': len(positions),
                'target_pos': round(target_budget, 4),
                'timing': regime,
                'risk_level': risk_level,
            })

        return pd.DataFrame(records), pd.DataFrame(trades, columns=['date', 'code', 'side', 'price', 'qty', 'reason'])


def compute_metrics(eq_df, idx_close):
    eq = eq_df['equity'].values
    total_return = eq[-1] / REFERENCE_EQUITY - 1
    n = len(eq)
    ann_return = (eq[-1] / REFERENCE_EQUITY) ** (245 / n) - 1 if n > 0 else 0
    peak = np.maximum.accumulate(eq)
    max_dd = (eq / peak - 1).min()
    daily_ret = np.diff(eq) / eq[:-1]
    sharpe = (daily_ret.mean() / daily_ret.std() * math.sqrt(245)) if daily_ret.std() > 0 else 0

    # 基准（沪深300，对齐回测区间）
    dates = pd.to_datetime(eq_df['date'])
    idx_s = pd.Series(idx_close).sort_index()
    idx_a = idx_s.loc[dates.min():dates.max()]
    bench_ret = idx_a.iloc[-1] / idx_a.iloc[0] - 1
    bench_dd = (idx_a / idx_a.cummax() - 1).min()

    return {
        'total_return': total_return,
        'annual_return': ann_return,
        'max_drawdown': max_dd,
        'sharpe': sharpe,
        'n_days': n,
        'final_equity': eq[-1],
        'benchmark_return': bench_ret,
        'benchmark_dd': bench_dd,
        'excess_return': total_return - bench_ret,
    }


def main():
    bt = Backtest()
    print(f'回测日历 {len(bt.calendar)} 交易日', flush=True)
    print('运行回测...', flush=True)
    eq_df, trades_df = bt.run()

    eq_df.to_csv(OUT / 'backtest_equity.csv', index=False)
    trades_df.to_csv(OUT / 'backtest_trades.csv', index=False)

    metrics = compute_metrics(eq_df, bt.idx_close)
    print('\n===== 回测结果 =====', flush=True)
    print(f'回测区间: {eq_df["date"].iloc[0]} ~ {eq_df["date"].iloc[-1]} ({len(eq_df)} 交易日)')
    print(f'策略总收益: {metrics["total_return"]:+.4%}')
    print(f'沪深300:    {metrics["benchmark_return"]:+.4%}')
    print(f'超额收益:   {metrics["excess_return"]:+.4%}')
    print(f'最大回撤:   {metrics["max_drawdown"]:+.4%}  (基准 {metrics["benchmark_dd"]:+.4%})')
    print(f'年化收益:   {metrics["annual_return"]:+.4%}')
    print(f'夏普:       {metrics["sharpe"]:.2f}')
    print(f'期末净值:   {metrics["final_equity"]:.0f} 元')
    print(f'成交笔数:   {len(trades_df)}')

    # 择时分布
    print('\n择时档位分布:')
    print(eq_df['timing'].value_counts().to_string())

    with open(OUT / 'backtest_metrics.json', 'w', encoding='utf-8') as f:
        json.dump({k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in metrics.items()},
                  f, ensure_ascii=False, indent=2)
    print('\n结果已保存到', OUT, flush=True)


if __name__ == '__main__':
    main()
