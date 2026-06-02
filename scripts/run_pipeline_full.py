"""
AlphaForge × QuantaAlpha 完整 Pipeline — 从零开始

用法:
  MLFLOW_ALLOW_FILE_STORE=true python scripts/run_pipeline_full.py
"""

from __future__ import annotations

import os
import sys
import time
import shutil
import struct
import warnings
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

SCRIPTS_DIR = Path(__file__).parent
BACKEND_DIR = SCRIPTS_DIR.parent / "backend"
sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np
import pandas as pd


def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def section(title: str) -> None:
    print()
    print("=" * 70)
    print(f"  {title}")
    print("=" * 70)


def step(title: str) -> None:
    print()
    print(f"  ▶ {title}")
    print("  " + "-" * 50)


# ─────────────────────────────────────────────────────────────────
# Qlib 使用 ProcessPoolExecutor；必须用 __name__ guard 防止子进程
# 重复执行脚本主体
# ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    PIPELINE_START = time.time()

    # ── 阶段 0：环境检查 ────────────────────────────────────────────

    section("阶段 0 / 8 — 环境与依赖检查")
    log("正在加载 Qlib 核心模块...")

    import qlib
    from qlib.contrib.model.gbdt import LGBModel
    from qlib.contrib.strategy.signal_strategy import TopkDropoutStrategy
    from qlib.backtest import backtest as qlib_backtest
    from qlib.contrib.data.handler import Alpha158
    from qlib.data.dataset import DatasetH
    from qlib.contrib.evaluate import risk_analysis
    from qlib.workflow import R

    log(f"  ✅ Qlib {qlib.__version__} 所有核心模块加载成功")
    log(f"  ✅ LGBModel          : {LGBModel.__module__}")
    log(f"  ✅ TopkDropoutStrategy: {TopkDropoutStrategy.__module__}")
    log(f"  ✅ qlib_backtest     : {qlib_backtest.__module__}")
    log(f"  ✅ Alpha158          : {Alpha158.__module__}")

    # ── 配置 ────────────────────────────────────────────────────────

    section("Pipeline 配置参数")

    QLIB_DATA_DIR = Path("~/.qlib/qlib_data/cn_data").expanduser()
    MODELS_DIR    = Path("/tmp/alphaforge_pipeline_models")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    def to_qlib(code: str) -> str:
        return f"SH{code}" if code.startswith(("6", "9")) else f"SZ{code}"

    # ── 股票池：支持 ALPHAFORGE_UNIVERSE=csi300 或 --config 参数 ────
    _universe_src = os.environ.get("ALPHAFORGE_UNIVERSE", "")
    _config_file  = None
    for _arg in sys.argv[1:]:
        if _arg.startswith("--config="):
            _config_file = _arg.split("=", 1)[1]
        elif _arg == "--config" and sys.argv.index(_arg) + 1 < len(sys.argv):
            _config_file = sys.argv[sys.argv.index(_arg) + 1]

    _ar_cfg: dict = {}
    if _config_file and Path(_config_file).exists():
        import json as _json
        _ar_cfg = _json.loads(Path(_config_file).read_text())
        _universe_src = _ar_cfg.get("universe", _universe_src)
        log(f"  配置文件: {_config_file}  (phase={_ar_cfg.get('phase','?')})")

    if _universe_src == "csi300" or _ar_cfg.get("universe") == "csi300":
        # 优先使用 config 里已经保存的股票代码列表（避免重复请求）
        _saved_codes = _ar_cfg.get("universe_codes", [])
        if len(_saved_codes) >= 100:
            UNIVERSE_RAW = _saved_codes
            log(f"  股票池  : CSI300 {len(UNIVERSE_RAW)} 只（来自配置缓存）")
        else:
            log("  正在从 AkShare 获取沪深300成分股...")
            import akshare as _ak
            try:
                _df300 = _ak.index_stock_cons_weight_csindex(symbol="000300")
                UNIVERSE_RAW = _df300["成分券代码"].astype(str).str.zfill(6).tolist()
                log(f"  股票池  : CSI300 {len(UNIVERSE_RAW)} 只（实时获取）")
                # H1 WARNING: survivorship bias — this fetches TODAY's CSI300 constituents.
                # Stocks delisted or dropped from the index during the backtest period are
                # excluded; stocks added after the period are included. This inflates
                # backtest returns. Point-in-time membership data (Wind/Bloomberg) needed
                # for production-grade analysis.
                log("  ⚠ [H1] 幸存者偏差：使用今日CSI300成分，历史回测不含已退市/已调出股票")
            except Exception as _e:
                log(f"  ⚠ CSI300 获取失败 ({_e})，使用默认20只")
                UNIVERSE_RAW = [
                    "600519","000001","000858","601318","600036",
                    "600900","601166","600276","000651","002415",
                    "601888","000333","002594","600309","601012",
                    "000568","002714","600406","603259","601601",
                ]
    else:
        UNIVERSE_RAW = [
            "600519","000001","000858","601318","600036",
            "600900","601166","600276","000651","002415",
            "601888","000333","002594","600309","601012",
            "000568","002714","600406","603259","601601",
        ]
        log(f"  股票池  : 默认 {len(UNIVERSE_RAW)} 只（设置 ALPHAFORGE_UNIVERSE=csi300 启用全量）")

    UNIVERSE_NAMES: dict = {}   # 300只时不维护中文名映射
    UNIVERSE_QLIB = [to_qlib(c) for c in UNIVERSE_RAW]

    # ── 时间段：优先读 config，否则用默认 ───────────────────────────
    TRAIN_START = _ar_cfg.get("train_start", "2018-01-01")
    TRAIN_END   = _ar_cfg.get("train_end",   "2021-12-31")
    VALID_START = _ar_cfg.get("valid_start", "2022-01-01")
    VALID_END   = _ar_cfg.get("valid_end",   "2022-12-31")
    TEST_START  = _ar_cfg.get("test_start",  "2023-01-01")
    TEST_END    = _ar_cfg.get("test_end",    "2024-06-30")
    DATA_START = "2016-01-01"
    # C2 fix: DATA_END must cover the full test period; was hardcoded to "2024-12-31"
    # which silently truncated test sets ending after that date.
    DATA_END = TEST_END
    TOPK    = _ar_cfg.get("topk",   30)
    N_DROP  = _ar_cfg.get("n_drop",  5)
    ACCOUNT = 10_000_000

    # ── 模型超参：优先读 config ──────────────────────────────────────
    _mp = _ar_cfg.get("model_params", {})

    log(f"  训练期  : {TRAIN_START} ~ {TRAIN_END}")
    log(f"  验证期  : {VALID_START} ~ {VALID_END}")
    log(f"  测试期  : {TEST_START} ~ {TEST_END}")
    log(f"  选股    : TopkDropout(topk={TOPK}, n_drop={N_DROP})")
    log(f"  初始资金: {ACCOUNT:,} 元")

    # ── 阶段 1：数据准备 ────────────────────────────────────────────

    section("阶段 1 / 8 — 市场数据准备（AkShare → Qlib binary）")

    step("1.1  从本地缓存加载历史行情")
    from loop_runner import fetch_bars

    bars_dict: dict[str, pd.DataFrame] = {}
    t1 = time.time()
    for code in UNIVERSE_RAW:
        df = fetch_bars(code, DATA_START, DATA_END)
        if not df.empty and len(df) >= 200:
            bars_dict[code] = df
            name = UNIVERSE_NAMES.get(code, code)
            log(f"    {code} {name:<8}: {len(df):>4} 条  "
                f"{df['date'].min()} ~ {df['date'].max()}")
        else:
            log(f"    {code}: ❌ 数据不足（{len(df)} 条）")

    log(f"  共加载 {len(bars_dict)}/{len(UNIVERSE_RAW)} 只  耗时 {time.time()-t1:.1f}s")

    step("1.2  获取沪深300指数（benchmark）")
    t1 = time.time()
    import akshare as ak
    df300 = ak.stock_zh_index_daily(symbol="sh000300").reset_index()
    df300["date"]   = df300["date"].astype(str)
    df300["factor"] = 1.0
    df300 = df300.sort_values("date").reset_index(drop=True)
    log(f"  ✅ 沪深300: {len(df300)} 条  "
        f"{df300['date'].min()} ~ {df300['date'].max()}  耗时 {time.time()-t1:.1f}s")

    step("1.3  构建全局交易日历（股票+指数并集）")
    t1 = time.time()
    all_dates: set[str] = set()
    for df in bars_dict.values():
        all_dates.update(df["date"].astype(str))
    all_dates.update(df300["date"].astype(str))
    global_calendar = sorted(all_dates)
    log(f"  全局日历: {len(global_calendar)} 个交易日  "
        f"{global_calendar[0]} ~ {global_calendar[-1]}  耗时 {time.time()-t1:.1f}s")

    step("1.4  写入 Qlib binary 格式（start_index header + float32 数组）")
    t1 = time.time()

    date_to_idx = {d: i for i, d in enumerate(global_calendar)}
    n_days = len(global_calendar)
    # M2 fix: include vwap so Alpha158's VWAP-based factors (VWAP0, WVMA*) are correct.
    # vwap = (open+high+low+close)/4 when tick-level amount/volume is unavailable.
    FIELDS = ["open", "high", "low", "close", "volume", "factor", "vwap"]

    def write_bin(feat_dir: Path, df: pd.DataFrame, dates: list[str]) -> None:
        feat_dir.mkdir(parents=True, exist_ok=True)
        for field in FIELDS:
            # L2 fix: initialize with NaN so we can distinguish "no data yet" from
            # "legitimately zero" (e.g. volume=0 on suspension days).
            arr = np.full(n_days, np.nan, dtype=np.float32)
            if field == "vwap":
                col = ((df["open"] + df["high"] + df["low"] + df["close"]) / 4
                       ).astype(float).values
            elif field == "factor":
                col = np.ones(len(df), dtype=np.float32)
            elif field in df.columns:
                col = df[field].astype(float).values
            else:
                col = np.zeros(len(df), dtype=np.float32)
            for i, d in enumerate(dates):
                if d in date_to_idx:
                    arr[date_to_idx[d]] = col[i]
            # Detect first day with actual data (NaN = stock not yet listed)
            first = next((i for i, v in enumerate(arr) if not np.isnan(v)), 0)
            arr = np.nan_to_num(arr, nan=0.0)
            with open(feat_dir / f"{field}.day.bin", "wb") as f:
                f.write(struct.pack("<f", float(first)))
                f.write(struct.pack(f"<{n_days - first}f", *arr[first:]))

    if QLIB_DATA_DIR.exists():
        shutil.rmtree(QLIB_DATA_DIR)
    QLIB_DATA_DIR.mkdir(parents=True)

    (QLIB_DATA_DIR / "calendars").mkdir()
    (QLIB_DATA_DIR / "calendars" / "day.txt").write_text(
        "\n".join(global_calendar) + "\n"
    )

    inst_lines: list[str] = []
    for code, df in bars_dict.items():
        qsym  = to_qlib(code)
        dates = df["date"].astype(str).tolist()
        write_bin(QLIB_DATA_DIR / "features" / qsym.lower(), df, dates)
        inst_lines.append(f"{qsym}\t{dates[0]}\t{dates[-1]}")

    dates300 = df300["date"].astype(str).tolist()
    write_bin(QLIB_DATA_DIR / "features" / "sh000300", df300, dates300)
    inst_lines.append(f"SH000300\t{dates300[0]}\t{dates300[-1]}")

    inst_dir = QLIB_DATA_DIR / "instruments"
    inst_dir.mkdir()
    (inst_dir / "all.txt").write_text("\n".join(inst_lines) + "\n")
    stock_lines = [l for l in inst_lines if "SH000300" not in l]
    (inst_dir / "custom.txt").write_text("\n".join(stock_lines) + "\n")

    log(f"  ✅ Qlib 数据写入完成")
    log(f"     股票 {len(bars_dict)} 只 + CSI300 benchmark")
    log(f"     全局日历 {n_days} 天  耗时 {time.time()-t1:.1f}s")
    log(f"     目录: {QLIB_DATA_DIR}")

    # ── 阶段 2：Qlib 初始化 ──────────────────────────────────────────

    section("阶段 2 / 8 — Qlib 初始化")

    step("2.1  调用 qlib.init()，注册 binary 数据提供者")
    t1 = time.time()
    from qlib.constant import REG_CN
    import app.research.qlib_factor_store as qfs_mod
    qfs_mod._QLIB_INITIALIZED = False
    qlib.init(provider_uri=str(QLIB_DATA_DIR), region=REG_CN)
    qfs_mod._QLIB_INITIALIZED = True
    log(f"  ✅ Qlib 初始化成功  耗时 {time.time()-t1:.1f}s")

    step("2.2  验证数据可读性（D.features 抽样）")
    from qlib.data import D
    t1 = time.time()
    df_chk = D.features(
        ["SH600519", "SZ000001"],
        ["$close", "$volume"],
        start_time="2023-01-01",
        end_time="2023-03-31",
    )
    log(f"  ✅ D.features 验证: shape={df_chk.shape}  "
        f"close非零={int((df_chk['$close'] > 0).sum())}  "
        f"耗时 {time.time()-t1:.1f}s")

    insts = D.list_instruments(
        D.instruments("custom"),
        start_time=TRAIN_START,
        end_time=TEST_END,
        as_list=True,
    )
    log(f"  ✅ custom market 包含 {len(insts)} 只 instruments")
    log(f"     前3只: {insts[:3]}")

    # ── 阶段 3：Alpha158 因子矩阵 ───────────────────────────────────

    section("阶段 3 / 8 — Alpha158 因子矩阵计算（158个价量因子）")

    # label_expr 可由 alpha_research_config.json 覆盖，默认 T+1 后第2日收益
    LABEL_EXPR = _ar_cfg.get("label_expr", "Ref($close,-2)/Ref($close,-1)-1")

    step("3.1  实例化 Alpha158 DataHandler + 预处理器")
    log("  学习集预处理: Fillna → ProcessInf → DropnaLabel → CSRankNorm(特征) → CSRankNorm(标签)")
    log("  推理集预处理: Fillna → ProcessInf → CSRankNorm(特征) → CSRankNorm(标签)")
    log(f"  标签定义: {LABEL_EXPR}")

    learn_proc = [
        {"class": "Fillna",     "kwargs": {"fields_group": "feature"}},
        {"class": "ProcessInf"},
        {"class": "DropnaLabel"},
        {"class": "CSRankNorm", "kwargs": {"fields_group": "feature"}},
        {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}},
    ]
    infer_proc = [
        {"class": "Fillna",     "kwargs": {"fields_group": "feature"}},
        {"class": "ProcessInf"},
        {"class": "CSRankNorm", "kwargs": {"fields_group": "feature"}},
        {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}},
    ]

    t1 = time.time()
    handler = Alpha158(
        instruments="custom",
        start_time=TRAIN_START,
        end_time=TEST_END,
        fit_start_time=TRAIN_START,
        fit_end_time=TRAIN_END,
        learn_processors=learn_proc,
        infer_processors=infer_proc,
        label=[LABEL_EXPR],
    )
    log(f"  ✅ Alpha158 Handler 初始化完成  耗时 {time.time()-t1:.1f}s")

    step("3.2  构建 DatasetH（三段时序分割）")
    t1 = time.time()
    dataset = DatasetH(
        handler=handler,
        segments={
            "train": (TRAIN_START, TRAIN_END),
            "valid": (VALID_START, VALID_END),
            "test":  (TEST_START,  TEST_END),
        },
    )
    log(f"  ✅ DatasetH 构建完成  耗时 {time.time()-t1:.1f}s")

    step("3.3  检验各段数据维度")
    for seg in ("train", "valid", "test"):
        feat = dataset.prepare(seg, col_set="feature")
        dt   = feat.index.get_level_values("datetime")
        log(f"  {seg:>5}  {feat.shape[0]:>6}行 × {feat.shape[1]:>3}列  "
            f"{dt.min().date()} ~ {dt.max().date()}")

    sample_feat = dataset.prepare("train", col_set="feature")
    log(f"  因子名称: {list(sample_feat.columns[:5])} ... {list(sample_feat.columns[-3:])}")
    log(f"  因子总数: {sample_feat.shape[1]} 个（含标签列）")

    # ── 阶段 4：LGBModel 训练 ───────────────────────────────────────

    section("阶段 4 / 8 — LightGBM 模型训练（QuantaAlpha 超参数）")

    # 默认超参来自 QuantaAlpha，可被 alpha_research_config.json 覆盖
    _defaults = {
        "loss": "mse", "learning_rate": 0.1, "max_depth": 8,
        "num_leaves": 210, "colsample_bytree": 0.8879, "subsample": 0.8789,
        "lambda_l1": 205.6999, "lambda_l2": 580.9768, "num_threads": 4,
        "seed": 42, "early_stopping_rounds": 50, "n_estimators": 500,
        "min_child_samples": 100,
    }
    QLIB_PARAMS = {**_defaults, **_mp}   # config 覆盖默认值

    step("4.1  超参数（QuantaAlpha 默认值，可被 alpha_research_config.json 覆盖）")
    for k, v in QLIB_PARAMS.items():
        log(f"    {k:<30} = {v}")

    step("4.2  执行 model.fit(dataset)  — early stopping 监控验证集")
    t1 = time.time()
    model = LGBModel(**QLIB_PARAMS)
    model.fit(dataset)
    log(f"  ✅ 训练完成  耗时 {time.time()-t1:.1f}s")

    # ── 阶段 5：预测 ────────────────────────────────────────────────

    section("阶段 5 / 8 — 模型预测（测试期评分）")

    step("5.1  生成测试集预测分数")
    t1 = time.time()
    pred = model.predict(dataset, segment="test")
    log(f"  ✅ 预测完成  {len(pred)} 条  耗时 {time.time()-t1:.1f}s")
    log(f"  分数范围: min={pred.min():.4f}  max={pred.max():.4f}  mean={pred.mean():.4f}  std={pred.std():.4f}")

    step("5.2  某日 Top5 股票预览")
    sample_dates = sorted(pred.index.get_level_values("datetime").unique())
    if len(sample_dates) >= 10:
        sd = sample_dates[len(sample_dates)//2]
        try:
            day_pred = pred.xs(sd, level="datetime")
            top5     = day_pred.sort_values(ascending=False).head(5)
            log(f"  {sd.date()} 预测排名前5:")
            for sym, score in top5.items():
                code = sym.replace("SH","").replace("SZ","")
                name = UNIVERSE_NAMES.get(code, sym)
                log(f"    {sym} {name:<8}: {score:.4f}")
        except Exception:
            pass

    step("5.3  IC 统计（预测 vs 实际收益相关性）")
    t1 = time.time()
    try:
        exp_uri = str(MODELS_DIR / "mlflow")
        with R.start(experiment_name="alphaforge_pipeline", uri=exp_uri):
            recorder = R.get_recorder()
            from qlib.workflow.record_temp import SignalRecord, SigAnaRecord
            SignalRecord(model, dataset, recorder).generate()
            SigAnaRecord(recorder).generate()
            ic_df = recorder.load_object("sig_analysis/ic.pkl")
        if ic_df is not None and not ic_df.empty:
            log(f"  ✅ IC 分析完成  耗时 {time.time()-t1:.1f}s")
            log(f"    Pearson  IC    均值 = {ic_df['IC'].mean():.4f}  std = {ic_df['IC'].std():.4f}")
            log(f"    Spearman RankIC 均值 = {ic_df['RankIC'].mean():.4f}  std = {ic_df['RankIC'].std():.4f}")
            log(f"    IC 正向占比 = {(ic_df['IC'] > 0).mean():.1%}")
            log(f"    ICIR = {ic_df['IC'].mean() / (ic_df['IC'].std() + 1e-10):.3f}")
    except Exception as e:
        log(f"  ⚠ IC 统计失败（非致命）: {e}")

    # ── 阶段 6：回测 ────────────────────────────────────────────────

    section("阶段 6 / 8 — 组合回测（TopkDropoutStrategy + qlib_backtest）")

    EXCHANGE_KWARGS = {
        "limit_threshold": 0.095,   # 涨跌停保护（主板±10%，略留余量）
        "deal_price":      "open",   # T+1：次日开盘价成交
        "open_cost":       0.0005,   # 买入手续费 0.05%
        # M1 fix: 印花税自2023-08-28起由0.10%降至0.05%；卖出总成本0.05%+0.05%=0.10%
        "close_cost":      0.0010,   # 卖出 0.05%手续费 + 0.05%印花税（2023年8月降税后）
        "min_cost":        5,        # 最低手续费 5 元
        # M4 note: Qlib SimulatorExecutor 暂不支持独立 slippage 参数；
        # 市场冲击通过 open_cost/close_cost 的保守估计隐式覆盖。
    }

    step("6.1  回测配置")
    log(f"  回测期间  : {TEST_START} ~ {TEST_END}")
    log(f"  初始资金  : {ACCOUNT:,} 元")
    log(f"  基准指数  : SH000300（沪深300）")
    log(f"  持仓上限  : Top {TOPK} 只，等权分配")
    log(f"  每期换出  : 最多 {N_DROP} 只（n_drop 控制换手率）")
    log(f"  成交价格  : 次日开盘价（T+1）")
    log(f"  买入手续费: {EXCHANGE_KWARGS['open_cost']:.2%}")
    log(f"  卖出手续费: {EXCHANGE_KWARGS['close_cost']:.2%}（0.05%手续费+0.05%印花税，2023-08-28降税后）")
    log(f"  涨跌停限制: ±{EXCHANGE_KWARGS['limit_threshold']:.1%}（封板时跳过成交）")

    step("6.2  执行 qlib_backtest")
    t1 = time.time()
    portfolio_metric_dict, indicator_dict = qlib_backtest(
        executor={
            "class":       "SimulatorExecutor",
            "module_path": "qlib.backtest.executor",
            "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True},
        },
        strategy={
            "class":       "TopkDropoutStrategy",
            "module_path": "qlib.contrib.strategy.signal_strategy",
            "kwargs": {"signal": pred, "topk": TOPK, "n_drop": N_DROP},
        },
        start_time=TEST_START,
        end_time=TEST_END,
        account=ACCOUNT,
        benchmark="SH000300",
        exchange_kwargs=EXCHANGE_KWARGS,
    )
    log(f"  ✅ 回测完成  耗时 {time.time()-t1:.1f}s")

    step("6.3  净值数据概览")
    pmd_1day = portfolio_metric_dict["1day"]
    port_df  = pmd_1day[0] if isinstance(pmd_1day, tuple) else pmd_1day

    trading_days = len(port_df)
    final_value  = port_df["account"].iloc[-1]
    log(f"  模拟交易天数: {trading_days} 天")
    log(f"  最终账户价值: {final_value:,.0f} 元（初始 {ACCOUNT:,} 元）")
    log(f"  账户净增: {final_value - ACCOUNT:+,.0f} 元  ({(final_value/ACCOUNT - 1):.2%})")

    # ── 阶段 7：绩效分析 ────────────────────────────────────────────

    section("阶段 7 / 8 — 绩效分析")

    step("7.1  超额收益序列")
    excess   = port_df["return"] - port_df["bench"]
    strat_cr = (1 + port_df["return"]).cumprod()
    bench_cr = (1 + port_df["bench"]).cumprod()

    log(f"  策略累计收益: {strat_cr.iloc[-1] - 1:+.2%}")
    log(f"  基准累计收益: {bench_cr.iloc[-1] - 1:+.2%}")
    log(f"  超额累计收益: {strat_cr.iloc[-1]/bench_cr.iloc[-1] - 1:+.2%}")

    step("7.2  核心风险收益指标")
    ann_ret  = float(port_df["return"].mean()) * 252
    ret_vol  = float(port_df["return"].std())  * (252 ** 0.5)
    sharpe   = ann_ret / ret_vol if ret_vol > 1e-10 else 0.0
    cum      = (1 + port_df["return"]).cumprod()
    mdd      = float(((cum - cum.cummax()) / cum.cummax()).min())
    ann_exc  = float(excess.mean()) * 252
    exc_vol  = float(excess.std())  * (252 ** 0.5)
    ir       = ann_exc / exc_vol if exc_vol > 1e-10 else 0.0
    win_rate = float((port_df["return"] > port_df["bench"]).mean())
    ann_bench = float(port_df["bench"].mean()) * 252

    log(f"  {'指标':<30} {'数值':>10}")
    log(f"  {'─' * 42}")
    log(f"  {'年化收益率（策略）':<28} {ann_ret:>+10.2%}")
    log(f"  {'年化收益率（基准）':<28} {ann_bench:>+10.2%}")
    log(f"  {'年化波动率':<30} {ret_vol:>10.2%}")
    log(f"  {'最大回撤':<30} {mdd:>10.2%}")
    log(f"  {'夏普比率':<30} {sharpe:>10.3f}")
    log(f"  {'年化超额收益':<30} {ann_exc:>+10.2%}")
    log(f"  {'信息比率（IR）':<29} {ir:>10.3f}")
    log(f"  {'日胜率（策略>基准）':<28} {win_rate:>10.1%}")

    # ── 阶段 8：汇总报告 ────────────────────────────────────────────

    total_elapsed = time.time() - PIPELINE_START
    section("阶段 8 / 8 — Pipeline 完成，汇总报告")

    print()
    print("  ┌─────────────────────────────────────────────────────────────────┐")
    print("  │          AlphaForge × QuantaAlpha Pipeline 结果汇总              │")
    print("  ├─────────────────────────────────────────────────────────────────┤")
    print(f"  │  测试期      {TEST_START} ~ {TEST_END}                       │")
    print(f"  │  股票池      {len(bars_dict)} 只沪深300核心成分股（Alpha158 158个因子）  │")
    print(f"  │  选股策略    TopkDropout(topk={TOPK}, n_drop={N_DROP})                       │")
    print(f"  │  初始资金    {ACCOUNT:>12,} 元                               │")
    print("  ├─────────────────────────────────────────────────────────────────┤")
    print(f"  │  年化收益率  {ann_ret:>+10.2%}  （基准 {ann_bench:>+.2%}）               │")
    print(f"  │  最大回撤    {mdd:>+10.2%}                                       │")
    print(f"  │  夏普比率    {sharpe:>10.3f}                                       │")
    print(f"  │  年化超额    {ann_exc:>+10.2%}  vs SH000300                       │")
    print(f"  │  信息比率    {ir:>10.3f}                                       │")
    print(f"  │  日超额胜率  {win_rate:>10.1%}                                       │")
    print("  ├─────────────────────────────────────────────────────────────────┤")
    print(f"  │  总耗时      {total_elapsed:>10.1f}s                                      │")
    print("  └─────────────────────────────────────────────────────────────────┘")
    print()
    log(f"✅  Pipeline 全部完成  总耗时 {total_elapsed:.1f}s")
