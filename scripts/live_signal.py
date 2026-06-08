#!/usr/bin/env python3
"""A股每日换仓信号生成器.

用法:
    # 查看今日信号（冷启动或读取历史持仓）
    python scripts/live_signal.py

    # 查看指定日期信号
    python scripts/live_signal.py --date 2026-06-09

    # 收盘后确认成交，更新持仓记录（JSON字符串）
    python scripts/live_signal.py --commit '{"买入": {"002938": 200}, "卖出": {"600519": 100}}'

    # 仅显示当前持仓
    python scripts/live_signal.py --show-positions

    # 强制用指定checkpoint文件
    python scripts/live_signal.py --ckpt runs/baseline_alpha158_2021_2026/checkpoints/pred_065_2026-05.parquet

    # 跳过 AkShare 数据刷新（快速模式，适合测试）
    python scripts/live_signal.py --skip-refresh
"""
from __future__ import annotations

import argparse, json, os, sys, warnings
from datetime import date, datetime, timezone
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

import numpy as np
import pandas as pd

# ── 常量 ──────────────────────────────────────────────────────────────────────
REPO_DIR   = Path(__file__).parent.parent
LIVE_DIR   = REPO_DIR / "runs" / "live_trading"
CKPT_DIR   = REPO_DIR / "runs" / "baseline_alpha158_2021_2026" / "checkpoints"
POSITIONS_FILE = LIVE_DIR / "positions.json"
TRADE_LOG_FILE = LIVE_DIR / "trade_log.jsonl"

TOPK       = 8
N_DROP     = 5
OPEN_COST  = 0.0005   # 买入佣金
CLOSE_COST = 0.0010   # 卖出佣金 + 印花税
MIN_COST   = 5.0      # 最低手续费
LOT_SIZE   = 100      # 最小交易单位（手=100股）


# ── 持仓读写 ──────────────────────────────────────────────────────────────────

def load_positions() -> dict:
    """从文件加载持仓，冷启动时返回空状态."""
    if POSITIONS_FILE.exists():
        return json.loads(POSITIONS_FILE.read_text(encoding="utf-8"))
    return {
        "last_date": None,
        "capital":   100_000,
        "cash":      100_000,
        "positions": {},      # {code: {shares, avg_cost, name, score}}
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def save_positions(state: dict) -> None:
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    state["last_updated"] = datetime.now(timezone.utc).isoformat()
    POSITIONS_FILE.write_text(
        json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"✅ 持仓已保存 → {POSITIONS_FILE}")


def append_trades(trades: list[dict]) -> None:
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    with open(TRADE_LOG_FILE, "a", encoding="utf-8") as f:
        for t in trades:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")


# ── Checkpoint 查找 ───────────────────────────────────────────────────────────

def find_checkpoint(target_date: date, ckpt_override: str | None = None) -> Path:
    """找到 target_date 对应（或之前最近）的 checkpoint 文件."""
    if ckpt_override:
        p = Path(ckpt_override)
        assert p.exists(), f"Checkpoint 不存在: {p}"
        return p

    all_ckpts = sorted(CKPT_DIR.glob("pred_*.parquet"))
    if not all_ckpts:
        raise FileNotFoundError(
            f"在 {CKPT_DIR} 中找不到断点文件，请先运行 scripts/run_parallel.py"
        )

    target_ym = target_date.strftime("%Y-%m")
    # 从后往前找第一个 <= target_ym 的 checkpoint
    for ckpt in reversed(all_ckpts):
        # filename: pred_065_2026-05.parquet → "2026-05"
        parts = ckpt.stem.split("_")
        ym = parts[-1]   # "2026-05"
        if ym <= target_ym:
            return ckpt

    return all_ckpts[0]   # fallback: 最早的


def load_scores(target_date: date, ckpt: Path) -> pd.Series:
    """从 checkpoint 加载截面分数，取最近可用交易日."""
    df = pd.read_parquet(ckpt)

    dates_in_ckpt = df.index.get_level_values("datetime").unique().sort_values()
    target_ts = pd.Timestamp(target_date)

    # 找最近的 <= target_date 的日期
    past = [d for d in dates_in_ckpt if d <= target_ts]
    if not past:
        raise ValueError(f"Checkpoint {ckpt.name} 中没有 <= {target_date} 的数据")

    use_date = past[-1]
    scores = df.loc[use_date]["score"]
    scores.index = scores.index.map(lambda x: x[2:])   # SH600519 → 600519
    return scores.sort_values(ascending=False)


# ── 策略逻辑 ──────────────────────────────────────────────────────────────────

def topk_dropout(
    scores: pd.Series,
    current_holdings: list[str],
    topk: int = TOPK,
    n_drop: int = N_DROP,
) -> tuple[list[str], list[str], list[str]]:
    """TopkDropoutStrategy 信号生成.

    Returns:
        target_codes : 目标持仓列表（topk只）
        to_buy       : 买入列表
        to_sell      : 卖出列表（每期最多 n_drop）
    """
    ranked = list(scores.index)          # 按分数降序排列的股票代码
    topk_set = set(ranked[:topk])
    current_set = set(current_holdings)

    # 需要卖出：持仓不在 top-k
    candidates_to_sell = list(current_set - topk_set)
    # 每期最多换出 n_drop 只
    to_sell = candidates_to_sell[:n_drop]

    # 卖出后剩余持仓
    remaining = current_set - set(to_sell)

    # 需要买入：top-k 中不在剩余持仓的股票，补足到 topk
    buy_candidates = [c for c in ranked if c not in remaining]
    # 冷启动（无持仓）时直接买满 topk，否则每期最多换 n_drop 只
    if not current_holdings:
        n_to_buy = topk - len(remaining)
    else:
        n_to_buy = min(topk - len(remaining), n_drop)
    to_buy = buy_candidates[:n_to_buy]

    target = sorted(remaining) + to_buy
    return target, to_buy, to_sell


# ── 股票名称 ──────────────────────────────────────────────────────────────────

_NAME_CACHE: dict[str, str] = {}

def get_names(codes: list[str]) -> dict[str, str]:
    """从 AkShare 获取股票名称（带内存缓存）."""
    missing = [c for c in codes if c not in _NAME_CACHE]
    if missing:
        try:
            import akshare as ak
            df = ak.stock_info_a_code_name()
            df["code"] = df["code"].astype(str).str.zfill(6)
            _NAME_CACHE.update(dict(zip(df["code"], df["name"])))
        except Exception as e:
            for c in missing:
                _NAME_CACHE.setdefault(c, "")
    return {c: _NAME_CACHE.get(c, "") for c in codes}


# ── 仓位计算 ──────────────────────────────────────────────────────────────────

def calc_position_size(cash_available: float, price: float | None, n_slots: int) -> int:
    """计算买入手数（向下取整到整手，满足最小手续费）."""
    if price is None or price <= 0 or n_slots <= 0:
        return 0
    budget = cash_available / max(n_slots, 1)
    lots = int(budget / (price * LOT_SIZE))
    return lots * LOT_SIZE   # 返回股数


def commission(shares: int, price: float, side: str) -> float:
    rate = OPEN_COST if side == "buy" else CLOSE_COST
    return max(shares * price * rate, MIN_COST)


# ── AkShare 缓存刷新 ──────────────────────────────────────────────────────────

def refresh_live_data(codes: list[str], today_str: str) -> tuple[int, str]:
    """刷新 CSI300 全部股票的 AkShare 本地缓存.

    直接复用 fetch_bars() 的缓存逻辑：若缓存最新日期 >= today_str 则命中缓存秒级返回；
    否则重新从 AkShare 下载并覆盖缓存文件。

    Returns:
        (处理股票数, 缓存中最新数据日期 YYYY-MM-DD)
    """
    from app.quant_research.data import fetch_bars
    DATA_START = "2015-01-01"
    processed = 0
    latest_date = ""
    for code in codes:
        try:
            df = fetch_bars(code, DATA_START, today_str)
            if not df.empty:
                d = str(df["date"].max())
                if d > latest_date:
                    latest_date = d
            processed += 1
        except Exception:
            pass
    return processed, latest_date


# ── 输出格式化 ────────────────────────────────────────────────────────────────

def print_section(title: str) -> None:
    print(f"\n{'='*62}")
    print(f"  {title}")
    print(f"{'='*62}")


def print_signal(
    target_date: date,
    ckpt: Path,
    scores: pd.Series,
    state: dict,
    to_buy: list[str],
    to_sell: list[str],
    target: list[str],
    names: dict[str, str],
    latest_data_date: str = "",
) -> None:
    """打印完整的每日信号报告."""

    positions = state.get("positions", {})
    cash = float(state.get("cash", state.get("capital", 100_000)))
    capital = float(state.get("capital", 100_000))
    n_buy = len(to_buy)

    # 估算持仓市值（用上次买入均价代替，不实时拉取）
    holdings_value = sum(
        float(v.get("avg_cost", 0)) * int(v.get("shares", 0))
        for v in positions.values()
    )
    nav = cash + holdings_value

    ckpt_date = ckpt.stem.split("_")[-1]   # "2026-05"
    is_stale = ckpt_date < target_date.strftime("%Y-%m")
    stale_hint = f"  ⚠️  使用最近可用模型（{ckpt.name}）" if is_stale else ""

    print(f"\n{'━'*62}")
    print(f"  📅 交易日: {target_date}   模型: {ckpt.name}{stale_hint}")
    print(f"  💼 当前 NAV ≈ {nav:,.0f} 元  （持仓 {len(positions)} 只 | 现金 {cash:,.0f} 元）")

    # 数据新鲜度提示
    if latest_data_date:
        # 找 checkpoint 中最新的评分日期
        ckpt_last_score = str(scores.name) if hasattr(scores, "name") and scores.name else ""
        print(f"  📊 行情数据截至: {latest_data_date}")
        # 若有新交易日数据超出 checkpoint 覆盖范围，提示更新模型
        if latest_data_date > ckpt_date + "-31":
            print(f"  💡 有新交易日数据超出模型覆盖期，建议月底运行月度训练更新评分")

    print(f"{'━'*62}")

    # ── 当前持仓 ──────────────────────────────────────────────────
    if positions:
        print_section("📊 当前持仓")
        print(f"  {'代码':>6}  {'名称':<8}  {'股数':>6}  {'成本':>8}  {'今日评分':>9}  {'信号'}")
        print(f"  {'-'*58}")
        for code, pos in sorted(positions.items(),
                                 key=lambda kv: scores.get(kv[0], -999),
                                 reverse=True):
            sc = scores.get(code, float("nan"))
            sig = "🔴 卖出" if code in to_sell else ("✅ 持有" if code in target else "⚪ 观察")
            cost = float(pos.get("avg_cost", 0))
            shares = int(pos.get("shares", 0))
            print(f"  {code:>6}  {names.get(code,''):<8}  {shares:>6}  {cost:>8.2f}  {sc:>+9.4f}  {sig}")
    else:
        print("\n  ℹ️  冷启动：当前无持仓")

    # ── 卖出信号 ──────────────────────────────────────────────────
    if to_sell:
        print_section("🔴 今日卖出（开盘后立即操作）")
        print(f"  {'代码':>6}  {'名称':<8}  {'持有股数':>8}  {'评分（低→卖）':>13}  建议")
        print(f"  {'-'*56}")
        for code in to_sell:
            pos = positions.get(code, {})
            shares = int(pos.get("shares", 0))
            sc = scores.get(code, float("nan"))
            print(f"  {code:>6}  {names.get(code,''):<8}  {shares:>8}股  {sc:>+13.4f}  全部卖出")
    else:
        print("\n  🔴 卖出: 无")

    # ── 买入信号 ──────────────────────────────────────────────────
    if to_buy:
        print_section("🟢 今日买入（卖出完成后操作）")
        est_buy_cash = cash + sum(
            float(positions.get(c, {}).get("avg_cost", 0)) * int(positions.get(c, {}).get("shares", 0))
            for c in to_sell
        )
        per_slot = est_buy_cash / max(n_buy, 1)
        print(f"  预计可用资金 ≈ {est_buy_cash:,.0f} 元  →  每只预算 ≈ {per_slot:,.0f} 元")
        print(f"  {'代码':>6}  {'名称':<8}  {'评分（高→买）':>13}  建议股数（估算）")
        print(f"  {'-'*60}")
        for i, code in enumerate(to_buy):
            sc = scores.get(code, float("nan"))
            slots_left = len(to_buy) - i
            est_shares = calc_position_size(est_buy_cash, None, slots_left)
            print(f"  {code:>6}  {names.get(code,''):<8}  {sc:>+13.4f}  需实时报价后按预算买入")
    else:
        print("\n  🟢 买入: 无（持仓无变化）")

    # ── 目标持仓 ──────────────────────────────────────────────────
    print_section(f"🎯 今日目标持仓（共 {len(target)} 只）")
    print(f"  {'排名':>4}  {'代码':>6}  {'名称':<8}  {'模型评分':>10}  状态")
    print(f"  {'-'*52}")
    for rank, code in enumerate(sorted(target, key=lambda c: scores.get(c, -999), reverse=True), 1):
        sc = scores.get(code, float("nan"))
        status = "🟢 新买" if code in to_buy else "✅ 续持"
        print(f"  {rank:>4}  {code:>6}  {names.get(code,''):<8}  {sc:>+10.4f}  {status}")

    # ── 收盘操作提示 ───────────────────────────────────────────────
    print(f"\n{'━'*62}")
    print(f"  ⏰ 收盘后请运行以下命令更新持仓记录：")
    print(f"     python scripts/live_signal.py --commit '{{...}}'")
    print(f"{'━'*62}\n")


# ── --commit：收盘后更新持仓 ──────────────────────────────────────────────────

def commit_trades(commit_json: str, target_date: date, scores: pd.Series, ckpt: Path) -> None:
    """根据实际成交更新持仓日志.

    commit_json 格式：
    {
        "买入": {"002938": {"shares": 200, "price": 28.5}},
        "卖出": {"600519": {"shares": 100, "price": 1530.0}}
    }
    """
    state = load_positions()
    positions: dict = state.setdefault("positions", {})

    try:
        trades_raw = json.loads(commit_json)
    except json.JSONDecodeError as e:
        print(f"❌ JSON 格式错误: {e}")
        sys.exit(1)

    all_codes = list(set(list(trades_raw.get("买入", {}).keys()) +
                         list(trades_raw.get("卖出", {}).keys())))
    names = get_names(all_codes + list(positions.keys()))
    trade_records: list[dict] = []
    cash = float(state.get("cash", state.get("capital", 100_000)))

    # 处理卖出
    for code, info in trades_raw.get("卖出", {}).items():
        code = str(code).zfill(6)
        shares = int(info.get("shares", 0) if isinstance(info, dict) else info)
        price  = float(info.get("price", 0) if isinstance(info, dict) else 0)
        if code not in positions:
            print(f"⚠️  {code} 不在持仓中，跳过")
            continue
        pos = positions[code]
        sell_shares = min(shares, int(pos.get("shares", 0)))
        fee = commission(sell_shares, price, "sell")
        proceeds = sell_shares * price - fee
        cash += proceeds
        pos["shares"] = int(pos["shares"]) - sell_shares
        if pos["shares"] <= 0:
            del positions[code]
        score = float(scores.get(code, float("nan")))
        rec = {
            "date": str(target_date), "action": "SELL",
            "code": code, "name": names.get(code, ""),
            "shares": sell_shares, "price": price,
            "amount": -sell_shares * price, "commission": fee,
            "score": score, "ckpt": ckpt.name,
        }
        trade_records.append(rec)
        print(f"  📤 卖出 {code} {names.get(code,'')}  {sell_shares}股 @ {price:.2f}  手续费 {fee:.2f}元  到账 {proceeds:.2f}元")

    # 处理买入
    for code, info in trades_raw.get("买入", {}).items():
        code = str(code).zfill(6)
        shares = int(info.get("shares", 0) if isinstance(info, dict) else info)
        price  = float(info.get("price", 0) if isinstance(info, dict) else 0)
        fee = commission(shares, price, "buy")
        cost = shares * price + fee
        if cost > cash + 1:
            print(f"⚠️  {code} 资金不足（需 {cost:.0f}，现金 {cash:.0f}），跳过")
            continue
        cash -= cost
        score = float(scores.get(code, float("nan")))
        if code in positions:
            old = positions[code]
            total_shares = int(old["shares"]) + shares
            avg_cost = (int(old["shares"]) * float(old["avg_cost"]) + shares * price) / total_shares
            positions[code] = {
                "shares": total_shares,
                "avg_cost": round(avg_cost, 4),
                "name": names.get(code, old.get("name", "")),
                "score": score,
            }
        else:
            positions[code] = {
                "shares": shares,
                "avg_cost": round(price, 4),
                "name": names.get(code, ""),
                "score": score,
            }
        rec = {
            "date": str(target_date), "action": "BUY",
            "code": code, "name": names.get(code, ""),
            "shares": shares, "price": price,
            "amount": shares * price, "commission": fee,
            "score": score, "ckpt": ckpt.name,
        }
        trade_records.append(rec)
        print(f"  📥 买入 {code} {names.get(code,'')}  {shares}股 @ {price:.2f}  手续费 {fee:.2f}元  花费 {cost:.2f}元")

    state["cash"] = round(cash, 2)
    state["last_date"] = str(target_date)

    # 同步更新所有持仓的最新评分
    for code in positions:
        positions[code]["score"] = float(scores.get(code, float("nan")))

    save_positions(state)
    if trade_records:
        append_trades(trade_records)
        print(f"\n✅ 已记录 {len(trade_records)} 笔交易 → {TRADE_LOG_FILE}")

    # 打印更新后持仓摘要
    holdings_value = sum(
        float(v["avg_cost"]) * int(v["shares"]) for v in positions.values()
    )
    print(f"\n📊 持仓更新完成:")
    print(f"   持仓 {len(positions)} 只  |  市值（按成本）≈ {holdings_value:,.0f} 元  |  现金 {cash:,.0f} 元")
    print(f"   总资产（按成本）≈ {holdings_value + cash:,.0f} 元")


# ── 显示持仓 ──────────────────────────────────────────────────────────────────

def show_positions() -> None:
    state = load_positions()
    positions = state.get("positions", {})
    cash = float(state.get("cash", state.get("capital", 100_000)))

    print(f"\n{'='*62}")
    print(f"  当前持仓记录  (最后更新: {state.get('last_date', '从未')})")
    print(f"{'='*62}")

    if not positions:
        print("  ℹ️  无持仓（冷启动状态）")
    else:
        print(f"  {'代码':>6}  {'名称':<8}  {'股数':>6}  {'均价':>8}  {'市值(成本)':>12}  {'最近评分':>10}")
        print(f"  {'-'*60}")
        total_mv = 0.0
        for code, pos in sorted(positions.items()):
            shares = int(pos.get("shares", 0))
            avg_cost = float(pos.get("avg_cost", 0))
            mv = shares * avg_cost
            total_mv += mv
            sc = pos.get("score", float("nan"))
            sc_str = f"{sc:+.4f}" if not (sc != sc) else "  N/A  "
            print(f"  {code:>6}  {pos.get('name',''):<8}  {shares:>6}  {avg_cost:>8.2f}  {mv:>12,.0f}  {sc_str:>10}")
        print(f"  {'─'*60}")
        print(f"  {'持仓市值':>32} {total_mv:>12,.0f}")
        print(f"  {'现金':>32} {cash:>12,.0f}")
        print(f"  {'总资产(按成本)':>32} {total_mv + cash:>12,.0f}")

    print(f"\n  资金规模: {state.get('capital', 100_000):,.0f} 元")
    print(f"{'='*62}\n")


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="A股每日换仓信号生成器")
    parser.add_argument("--date",  default=None, help="目标日期 YYYY-MM-DD（默认今日）")
    parser.add_argument("--ckpt",  default=None, help="指定 checkpoint 路径（默认自动选择）")
    parser.add_argument("--topk",  type=int, default=TOPK,  help=f"持仓数量（默认 {TOPK}）")
    parser.add_argument("--n-drop",type=int, default=N_DROP, help=f"每期最大换仓只数（默认 {N_DROP}）")
    parser.add_argument("--commit", default=None, metavar="JSON",
                        help="收盘后确认成交，更新持仓记录")
    parser.add_argument("--show-positions", action="store_true", help="仅显示当前持仓")
    parser.add_argument("--capital", type=float, default=None, help="设置初始资金（仅首次使用）")
    parser.add_argument("--skip-refresh", action="store_true",
                        help="跳过 AkShare 数据刷新（加快速度，用于测试）")
    args = parser.parse_args()

    # 显示持仓模式
    if args.show_positions:
        show_positions()
        return

    # 初始化资金（首次）
    if args.capital and not POSITIONS_FILE.exists():
        state = load_positions()
        state["capital"] = args.capital
        state["cash"]    = args.capital
        save_positions(state)
        print(f"✅ 初始资金已设置: {args.capital:,.0f} 元")

    target_date = (
        date.fromisoformat(args.date) if args.date else date.today()
    )

    # ── 刷新 AkShare 行情缓存（commit/show-positions 模式不刷新）──────────────
    latest_data_date = ""
    if not args.skip_refresh and not args.commit:
        cfg_path = REPO_DIR / "runs" / "current" / "config.json"
        universe_codes: list[str] = []
        if cfg_path.exists():
            try:
                universe_codes = json.loads(cfg_path.read_text()).get("universe_codes", [])
            except Exception:
                pass
        if universe_codes:
            print(f"  🔄 刷新行情缓存（{len(universe_codes)} 只）...", end="", flush=True)
            _, latest_data_date = refresh_live_data(universe_codes, str(target_date))
            print(f" 最新数据截至 {latest_data_date}" if latest_data_date else " 完成")

    # 找checkpoint + 加载分数
    ckpt = find_checkpoint(target_date, args.ckpt)
    scores = load_scores(target_date, ckpt)

    # commit 模式：收盘后更新持仓
    if args.commit:
        print(f"\n📋 收盘确认 — {target_date}")
        commit_trades(args.commit, target_date, scores, ckpt)
        return

    # 信号生成模式
    state = load_positions()
    positions = state.get("positions", {})
    current_holdings = list(positions.keys())

    target, to_buy, to_sell = topk_dropout(
        scores, current_holdings, topk=args.topk, n_drop=args.n_drop
    )

    all_codes = list(set(current_holdings + to_buy + to_sell + target))
    names = get_names(all_codes)

    print_signal(target_date, ckpt, scores, state, to_buy, to_sell, target, names,
                 latest_data_date=latest_data_date)


if __name__ == "__main__":
    main()
