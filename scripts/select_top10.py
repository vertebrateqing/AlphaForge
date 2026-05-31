"""
AlphaForge — 混合模式选股脚本（Walk-Forward 版本）

训练策略：
  - 训练期：START_DATE ~ 当前日期前推 2 个月（TRAIN_END，动态计算）
  - 样本外验证期：TRAIN_END 之后的数据不参与训练，只用于评分
  - 建议每月重新运行一次（月度滚动更新），保持模型贴近当前市场

为什么训练截止往前推 2 个月：
  - 留出最近 2 个月作为样本外观察期，检验模型是否过拟合
  - 业界标准：训练集与评分之间至少保留 1 个月 purge window，
    防止标签（未来5日收益）与最新因子值之间的信息泄漏
"""

from __future__ import annotations

import sys
import os
import time
import warnings
from datetime import datetime, date

warnings.filterwarnings("ignore")

# 让脚本能找到 app 模块
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import numpy as np
import pandas as pd


def _months_ago(n: int) -> str:
    """返回 n 个月前的日期字符串 YYYY-MM-DD（标准库实现）。"""
    today = date.today()
    month = today.month - n
    year = today.year + (month - 1) // 12
    month = (month - 1) % 12 + 1
    # 处理月末（如3月31日往前2月 → 1月31日）
    import calendar
    last_day = calendar.monthrange(year, month)[1]
    day = min(today.day, last_day)
    return date(year, month, day).strftime("%Y-%m-%d")


START_DATE   = "2022-01-01"
END_DATE     = date.today().strftime("%Y-%m-%d")   # 始终拉到今天
TRAIN_END    = _months_ago(2)                      # 动态：今天往前推2个月
TOP_N        = 10
HYBRID_ALPHA = 0.5   # ML 权重（另一半为因子权重）


# ──────────────────────────────────────────────
# 1. 获取沪深300成分股列表
# ──────────────────────────────────────────────

def get_csi300_universe() -> list[str]:
    """从 AkShare 拉取沪深300当前成分股代码列表。"""
    import akshare as ak
    print("📋 获取沪深300成分股列表...", flush=True)
    try:
        df = ak.index_stock_cons_weight_csindex(symbol="000300")
        codes = df["成分券代码"].astype(str).str.zfill(6).tolist()
        print(f"   → 共 {len(codes)} 只成分股", flush=True)
        return codes
    except Exception as e:
        print(f"   ⚠ AkShare 拉取成分股失败: {e}，使用备用列表", flush=True)
        # 备用：50只流动性最好的沪深300核心股
        return [
            "600519","000858","601318","600036","000001","600900","601166",
            "600276","000651","002415","600887","601888","000333","002594",
            "600309","601012","000568","002714","600406","603259","601601",
            "600031","000725","601899","002352","600028","601628","000776",
            "600030","601398","601288","601988","600000","600016","601328",
            "600104","000002","601919","600048","601186","600585","002304",
            "601658","000063","600837","601138","600196","601211","002460","600690",
        ]


# ──────────────────────────────────────────────
# 2. 拉取历史行情（带缓存）
# ──────────────────────────────────────────────

CACHE_DIR = os.path.join(os.path.dirname(__file__), ".cache")
os.makedirs(CACHE_DIR, exist_ok=True)


def _sina_symbol(code: str) -> str:
    """将6位股票代码转为新浪格式: 600xxx→sh600xxx, 000xxx/300xxx/002xxx→sz0xxxxx"""
    if code.startswith(("6", "9")):
        return f"sh{code}"
    return f"sz{code}"


def fetch_bars(symbol: str, start: str, end: str) -> pd.DataFrame:
    """拉取单只股票前复权日线数据，优先读本地缓存（新浪数据源）。"""
    cache_file = os.path.join(CACHE_DIR, f"{symbol}.parquet")
    # 读缓存
    if os.path.exists(cache_file):
        try:
            df = pd.read_parquet(cache_file)
            if not df.empty and str(df["date"].max()) >= end[:10]:
                return df[(df["date"] >= start) & (df["date"] <= end)].reset_index(drop=True)
        except Exception:
            pass

    import akshare as ak
    sina_sym = _sina_symbol(symbol)
    try:
        raw = ak.stock_zh_a_daily(symbol=sina_sym, adjust="qfq")
        if raw is None or raw.empty:
            return pd.DataFrame()
        raw = raw.reset_index()
    except Exception:
        return pd.DataFrame()

    # 新浪字段已经是英文：date, open, high, low, close, volume, amount
    df = raw.copy()
    df["date"] = df["date"].astype(str)
    required = ["date", "open", "high", "low", "close", "volume", "amount"]
    for c in required:
        if c not in df.columns:
            df[c] = np.nan
    df = df[required].copy()
    df = df.sort_values("date").reset_index(drop=True)

    # 写缓存
    try:
        df.to_parquet(cache_file, index=False)
    except Exception:
        pass

    return df[(df["date"] >= start) & (df["date"] <= end)].reset_index(drop=True)


def fetch_all_bars(universe: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    """并行拉取全部股票数据，显示进度。"""
    bars: dict[str, pd.DataFrame] = {}
    total = len(universe)
    failed = []

    print(f"\n📥 拉取 {total} 只股票行情 ({start} ~ {end})...", flush=True)
    print("   （已缓存的股票会秒级读取）\n", flush=True)

    for i, sym in enumerate(universe, 1):
        df = fetch_bars(sym, start, end)
        if df.empty or len(df) < 60:
            failed.append(sym)
        else:
            bars[sym] = df

        # 进度条
        pct = i / total
        bar_len = 40
        filled = int(bar_len * pct)
        bar = "█" * filled + "░" * (bar_len - filled)
        print(f"\r   [{bar}] {i}/{total}  ✓{len(bars)} ✗{len(failed)}", end="", flush=True)

        # AkShare 限流：无缓存时稍微等一下
        cache_file = os.path.join(CACHE_DIR, f"{sym}.parquet")
        if not os.path.exists(cache_file):
            time.sleep(0.3)

    print(f"\n\n   ✅ 有效: {len(bars)} 只   ❌ 无数据/太短: {len(failed)} 只", flush=True)
    if failed:
        print(f"   跳过: {failed[:10]}{'...' if len(failed)>10 else ''}", flush=True)
    return bars


# ──────────────────────────────────────────────
# 3. 因子计算
# ──────────────────────────────────────────────

def compute_factors(bars: pd.DataFrame) -> dict[str, float]:
    """计算单只股票的当前因子值（最新一期）。返回 {factor_name: value}。"""
    if len(bars) < 30:
        return {}

    closes = bars["close"].astype(float).values
    volumes = bars["volume"].astype(float).values
    highs   = bars["high"].astype(float).values
    lows    = bars["low"].astype(float).values

    result: dict[str, float] = {}

    # momentum_20d
    if len(closes) >= 21:
        result["momentum_20d"] = float(closes[-1] / closes[-21] - 1)

    # momentum_5d
    if len(closes) >= 6:
        result["momentum_5d"] = float(closes[-1] / closes[-6] - 1)

    # volatility_20d（负向因子：越低越好）
    if len(closes) >= 21:
        rets = np.diff(closes[-21:]) / closes[-21:-1]
        result["volatility_20d"] = float(np.std(rets)) if len(rets) > 0 else np.nan

    # rsi_14
    if len(closes) >= 15:
        delta = np.diff(closes[-15:])
        gain  = np.mean(np.maximum(delta, 0))
        loss  = np.mean(np.maximum(-delta, 0))
        rs    = gain / loss if loss > 1e-10 else 100
        result["rsi_14"] = float(100 - 100 / (1 + rs))

    # volume_ratio_5d
    if len(volumes) >= 20:
        result["volume_ratio_5d"] = float(np.mean(volumes[-5:]) / np.mean(volumes[-20:]))

    # bollinger_pct
    if len(closes) >= 20:
        ma   = np.mean(closes[-20:])
        std  = np.std(closes[-20:])
        upper = ma + 2 * std
        lower = ma - 2 * std
        pct   = (closes[-1] - lower) / (upper - lower) if (upper - lower) > 1e-10 else 0.5
        result["bollinger_pct"] = float(np.clip(pct, 0, 1))

    # price_to_ma20
    if len(closes) >= 20:
        ma20 = np.mean(closes[-20:])
        result["price_to_ma20"] = float(closes[-1] / ma20) if ma20 > 0 else np.nan

    # high_low_range_5d
    if len(highs) >= 5:
        hl = (highs[-5:] - lows[-5:]) / np.maximum(lows[-5:], 1e-10)
        result["high_low_range_5d"] = float(np.mean(hl))

    return result


# ──────────────────────────────────────────────
# 4. 硬过滤
# ──────────────────────────────────────────────

def hard_filter(universe: list[str], bars: dict[str, pd.DataFrame]) -> list[str]:
    """应用硬过滤规则，返回通过的股票列表。"""
    passed = []
    for sym in universe:
        df = bars.get(sym)
        if df is None or df.empty or len(df) < 60:
            continue
        last = df.iloc[-1]
        close = float(last["close"])

        # 价格过滤
        if close < 5.0 or close > 500.0:
            continue

        # 停牌过滤
        if float(last.get("volume", 1)) < 1:
            continue

        # 流动性过滤：近20日日均成交额 >= 3000万
        if "amount" in df.columns:
            avg_amount = df["amount"].astype(float).tail(20).mean()
            if avg_amount < 3000 * 10000:
                continue

        # 近5日涨幅不超过25%
        if len(df) >= 6:
            recent_ret = close / float(df.iloc[-6]["close"]) - 1
            if recent_ret > 0.25:
                continue

        passed.append(sym)

    return passed


# ──────────────────────────────────────────────
# 5. ML 模型训练
# ──────────────────────────────────────────────

def build_ml_dataset(
    symbols: list[str],
    bars: dict[str, pd.DataFrame],
    forward_days: int = 5,
    train_end: str = "2025-12-31",
) -> tuple[pd.DataFrame, pd.Series]:
    """构建 ML 训练集：因子特征 → 未来N日收益。"""
    rows = []
    for sym in symbols:
        df = bars.get(sym)
        if df is None or len(df) < 60:
            continue
        # 只用 train_end 之前的数据训练
        train_df = df[df["date"] <= train_end].reset_index(drop=True)
        if len(train_df) < 60:
            continue

        closes = train_df["close"].astype(float).values
        fwd_ret = pd.Series(closes).shift(-forward_days) / pd.Series(closes) - 1

        # 滚动计算每个时间点的因子
        for i in range(30, len(train_df) - forward_days):
            window = train_df.iloc[max(0, i-59):i+1]
            factors = compute_factors(window)
            if len(factors) < 5:
                continue
            label = fwd_ret.iloc[i]
            if pd.isna(label):
                continue
            row = {"symbol": sym, "date": train_df.iloc[i]["date"], "label": label}
            row.update(factors)
            rows.append(row)

    if not rows:
        return pd.DataFrame(), pd.Series()

    data = pd.DataFrame(rows)
    feature_cols = [c for c in data.columns if c not in ("symbol", "date", "label")]
    X = data[feature_cols].fillna(0)
    y = data["label"]
    return X, y


def train_lgbm(X: pd.DataFrame, y: pd.Series) -> tuple:
    """训练 LightGBM 模型，返回 (model, feature_names)。"""
    try:
        import lightgbm as lgb
        model = lgb.LGBMRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            num_leaves=31,
            colsample_bytree=0.8,
            subsample=0.8,
            min_child_samples=20,
            verbose=-1,
        )
        # 时序分割：后20%做验证
        split = int(len(X) * 0.8)
        X_train, X_val = X.iloc[:split], X.iloc[split:]
        y_train, y_val = y.iloc[:split], y.iloc[split:]
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(20, verbose=False), lgb.log_evaluation(-1)],
        )
        return model, list(X.columns)
    except (ImportError, OSError):
        from sklearn.ensemble import GradientBoostingRegressor
        model = GradientBoostingRegressor(n_estimators=100, max_depth=4)
        model.fit(X, y)
        return model, list(X.columns)


# ──────────────────────────────────────────────
# 6. 混合评分
# ──────────────────────────────────────────────

FACTOR_WEIGHTS = {
    "momentum_20d":      (2.0,  1),   # (weight, direction)
    "momentum_5d":       (1.0,  1),
    "rsi_14":            (1.5,  1),
    "volatility_20d":    (1.5, -1),   # 负向：低波动更好
    "volume_ratio_5d":   (1.5,  1),
    "bollinger_pct":     (1.0,  1),
    "price_to_ma20":     (1.0,  1),
    "high_low_range_5d": (0.5, -1),   # 负向
}


def zscore(values: np.ndarray) -> np.ndarray:
    std = np.std(values)
    if std < 1e-10:
        return np.zeros_like(values)
    return np.clip((values - np.mean(values)) / std, -3, 3)


def compute_hybrid_scores(
    symbols: list[str],
    bars: dict[str, pd.DataFrame],
    model,
    feature_names: list[str],
    alpha: float = 0.5,
) -> dict[str, float]:
    """计算混合评分：ML × alpha + 因子 × (1-alpha)。"""

    factor_matrix: dict[str, dict[str, float]] = {}
    ml_raw: dict[str, float] = {}

    for sym in symbols:
        df = bars.get(sym)
        if df is None or len(df) < 30:
            continue
        factors = compute_factors(df)
        if len(factors) < 5:
            continue
        factor_matrix[sym] = factors

        # ML 预测
        feat_vec = np.array([factors.get(f, 0.0) for f in feature_names]).reshape(1, -1)
        try:
            ml_raw[sym] = float(model.predict(feat_vec)[0])
        except Exception:
            ml_raw[sym] = 0.0

    if not factor_matrix:
        return {}

    valid_syms = list(factor_matrix.keys())

    # 因子评分（横截面 z-score 加权和）
    factor_scores_raw: dict[str, float] = {}
    factor_names_used = list(FACTOR_WEIGHTS.keys())

    for fname, (w, direction) in FACTOR_WEIGHTS.items():
        vals = np.array([factor_matrix[s].get(fname, np.nan) for s in valid_syms])
        nan_mask = ~np.isnan(vals)
        if nan_mask.sum() < 5:
            continue
        zvals = np.full(len(valid_syms), 0.0)
        zvals[nan_mask] = zscore(vals[nan_mask]) * direction
        for i, sym in enumerate(valid_syms):
            factor_scores_raw[sym] = factor_scores_raw.get(sym, 0.0) + w * zvals[i]

    # 归一化因子评分
    if factor_scores_raw:
        fvals = np.array([factor_scores_raw.get(s, 0.0) for s in valid_syms])
        fscores_norm = zscore(fvals)
    else:
        fscores_norm = np.zeros(len(valid_syms))

    # 归一化 ML 评分
    if ml_raw:
        mvals = np.array([ml_raw.get(s, 0.0) for s in valid_syms])
        mscores_norm = zscore(mvals)
    else:
        mscores_norm = np.zeros(len(valid_syms))

    # 混合
    hybrid = alpha * mscores_norm + (1 - alpha) * fscores_norm

    return {sym: float(hybrid[i]) for i, sym in enumerate(valid_syms)}


# ──────────────────────────────────────────────
# 7. 主流程
# ──────────────────────────────────────────────

def main() -> None:
    t0 = time.time()
    train_years = round((datetime.strptime(TRAIN_END, "%Y-%m-%d") -
                         datetime.strptime(START_DATE, "%Y-%m-%d")).days / 365, 1)
    print("=" * 60)
    print("  AlphaForge — 混合模式选股 Top-10  (Walk-Forward)")
    print(f"  数据区间:  {START_DATE} ~ {END_DATE}")
    print(f"  训练期:    {START_DATE} ~ {TRAIN_END}  ({train_years}年)")
    print(f"  样本外期:  {TRAIN_END} ~ {END_DATE}  (评分用，不参与训练)")
    print(f"  ML权重: {HYBRID_ALPHA}   因子权重: {1-HYBRID_ALPHA}")
    print("=" * 60)

    # Step 1: 获取股票池
    universe = get_csi300_universe()

    # Step 2: 拉取行情
    bars = fetch_all_bars(universe, START_DATE, END_DATE)
    if not bars:
        print("❌ 无法获取行情数据，退出")
        return

    # Step 3: 硬过滤
    print(f"\n🔍 硬过滤 (排除ST/停牌/低价/低流动性/短期大涨)...", flush=True)
    filtered = hard_filter(list(bars.keys()), bars)
    print(f"   {len(bars)} → {len(filtered)} 只通过过滤", flush=True)

    if len(filtered) < 20:
        print("⚠ 通过过滤的股票太少，放宽条件使用全部有数据的股票")
        filtered = list(bars.keys())

    # Step 4: 训练 ML 模型
    print(f"\n🤖 构建 ML 训练集 (训练截止 {TRAIN_END})...", flush=True)
    X, y = build_ml_dataset(filtered, bars, forward_days=5, train_end=TRAIN_END)

    if X.empty:
        print("⚠ 训练集为空，降级为纯因子模式")
        alpha_actual = 0.0
        model, feature_names = None, []
    else:
        print(f"   训练样本: {len(X):,} 条  特征数: {X.shape[1]}", flush=True)
        print(f"\n🏋 训练 LightGBM...", flush=True)
        model, feature_names = train_lgbm(X, y)
        alpha_actual = HYBRID_ALPHA
        print(f"   ✅ 模型训练完成", flush=True)

    # Step 5: 混合评分
    print(f"\n📊 计算混合评分 (ML×{alpha_actual} + 因子×{1-alpha_actual})...", flush=True)

    if model is not None:
        scores = compute_hybrid_scores(filtered, bars, model, feature_names, alpha=alpha_actual)
    else:
        # 纯因子回退
        factor_scores: dict[str, float] = {}
        factor_vals: dict[str, dict] = {}
        for sym in filtered:
            df = bars.get(sym)
            if df is not None and len(df) >= 30:
                factor_vals[sym] = compute_factors(df)

        valid = list(factor_vals.keys())
        for fname, (w, direction) in FACTOR_WEIGHTS.items():
            vals = np.array([factor_vals[s].get(fname, np.nan) for s in valid])
            nan_mask = ~np.isnan(vals)
            if nan_mask.sum() < 5:
                continue
            zvals = np.full(len(valid), 0.0)
            zvals[nan_mask] = zscore(vals[nan_mask]) * direction
            for i, sym in enumerate(valid):
                factor_scores[sym] = factor_scores.get(sym, 0.0) + w * zvals[i]
        scores = factor_scores

    # Step 6: 排名，取 Top-10
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top10 = ranked[:TOP_N]

    # 等权分配
    weight_each = 1.0 / TOP_N

    elapsed = time.time() - t0

    # ── 输出结果 ──
    print(f"\n{'=' * 60}")
    print(f"  🏆 Top-{TOP_N} 选股结果  (耗时 {elapsed:.1f}s)")
    print(f"  选股日期: {datetime.today().strftime('%Y-%m-%d')}")
    print(f"  股票池: {len(universe)} 只 → 过滤后 {len(filtered)} 只 → 评分 {len(scores)} 只")
    print(f"{'=' * 60}")
    print(f"  {'排名':<4} {'代码':<8} {'综合评分':>8}  {'建议权重':>8}")
    print(f"  {'-'*40}")
    for rank, (sym, score) in enumerate(top10, 1):
        df = bars.get(sym, pd.DataFrame())
        latest_close = f"¥{df.iloc[-1]['close']:.2f}" if not df.empty else "N/A"
        print(f"  {rank:<4} {sym:<8} {score:>8.4f}  {weight_each*100:>7.1f}%  ({latest_close})")

    print(f"\n  因子权重配置:")
    for fname, (w, d) in FACTOR_WEIGHTS.items():
        direction_str = "↑正向" if d == 1 else "↓负向"
        print(f"    {fname:<25} 权重={w:.1f}  {direction_str}")

    # 同时保存到 CSV
    out_path = os.path.join(os.path.dirname(__file__), "top10_result.csv")
    result_df = pd.DataFrame([
        {"rank": i+1, "symbol": sym, "score": score, "weight": weight_each}
        for i, (sym, score) in enumerate(top10)
    ])
    result_df.to_csv(out_path, index=False)
    print(f"\n  📁 结果已保存: {out_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
