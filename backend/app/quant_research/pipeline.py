"""Main pipeline: data → Alpha158 → LGBModel → backtest → report.

Refactored from scripts/run_pipeline_full.py.  All globals replaced by RunConfig.
"""

from __future__ import annotations

import json
import os
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import numpy as np
import pandas as pd

from app.quant_research.config import RunConfig
from app.quant_research.data import fetch_bars, fetch_benchmark, write_qlib_data, to_qlib_sym, filter_tradeable_universe
from app.quant_research.report import build_report

# Root of the repository (two levels above backend/)
_REPO_DIR = Path(__file__).parent.parent.parent.parent
_SCRIPTS_DIR = _REPO_DIR / "scripts"
_RUNS_DIR = _REPO_DIR / "runs"


# ──────────────────────────────────────────────────────────────────────────────
# Logging helpers (internal)
# ──────────────────────────────────────────────────────────────────────────────

def _log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _section(title: str) -> None:
    print()
    print("=" * 70)
    print(f"  {title}")
    print("=" * 70)


def _step(title: str) -> None:
    print()
    print(f"  ▶ {title}")
    print("  " + "-" * 50)


# ──────────────────────────────────────────────────────────────────────────────
# Public entry point
# ──────────────────────────────────────────────────────────────────────────────

def run(config: RunConfig) -> dict[str, Any]:
    """Run the full QuantAlpha pipeline and return a metrics dict.

    Stages:
        1. Data preparation (AkShare → Qlib binary)
        2. Qlib init
        3. Alpha158 DataHandler + preprocessors
        4. DatasetH (train/valid/test splits)
        5. LGBModel.fit(dataset)
        6. model.predict(dataset, segment="test")
        7. qlib_backtest (TopkDropoutStrategy, T+1 open)
        8. Risk analysis + report generation

    Returns:
        {
            "annualized_return": float,
            "sharpe_ratio":      float,
            "max_drawdown":      float,
            "information_ratio": float,
            "win_rate":          float,
            "report_path":       str,
        }

    Raises:
        RuntimeError: if qlib_backtest fails.
    """
    pipeline_start = time.time()

    run_id = config.run_id or datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    config.run_id = run_id

    output_dir = _RUNS_DIR / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save config snapshot
    config.to_json(str(output_dir / "config.json"))

    # ── Stage 0: Import Qlib ──────────────────────────────────────────────
    _section("阶段 0 / 8 — 环境与依赖检查")
    _log("正在加载 Qlib 核心模块...")

    import qlib
    from qlib.contrib.model.gbdt import LGBModel
    from qlib.contrib.strategy.signal_strategy import TopkDropoutStrategy
    from qlib.backtest import backtest as qlib_backtest
    from qlib.contrib.data.handler import Alpha158
    from qlib.data.dataset import DatasetH
    from qlib.workflow import R

    _log(f"  Qlib {qlib.__version__} 所有核心模块加载成功")

    QLIB_DATA_DIR = Path(os.environ.get("QLIB_DATA_DIR", "~/.qlib/qlib_data/cn_data")).expanduser()

    # ── Stage 1: Data preparation ─────────────────────────────────────────
    _section("阶段 1 / 8 — 市场数据准备（AkShare → Qlib binary）")

    DATA_START = "2016-01-01"
    DATA_END   = config.test_end

    # Resolve universe
    _step("1.0  解析股票池")
    universe_raw = _resolve_universe(config)
    _log(f"  股票池: {len(universe_raw)} 只")

    universe_qlib = [to_qlib_sym(c) for c in universe_raw]

    _step("1.1  从本地缓存加载历史行情")
    bars_dict: dict[str, pd.DataFrame] = {}
    t1 = time.time()
    for code in universe_raw:
        df = fetch_bars(code, DATA_START, DATA_END)
        if not df.empty and len(df) >= 200:
            bars_dict[code] = df
            _log(f"    {code}: {len(df):>4} 条  "
                 f"{df['date'].min()} ~ {df['date'].max()}")
        else:
            _log(f"    {code}: 数据不足（{len(df)} 条）")

    _log(f"  共加载 {len(bars_dict)}/{len(universe_raw)} 只  耗时 {time.time()-t1:.1f}s")

    # ── P0: Filter untradeable stocks ─────────────────────────────────────
    # LE-3 fix: always call filter even if boolean flags are all False — numeric
    # filters (min_price, min_avg_volume_m) must still apply unconditionally.
    bars_dict, excl = filter_tradeable_universe(
        bars_dict,
        filter_st=config.filter_st,
        filter_suspended=config.filter_suspended,
        filter_new_listing=config.filter_new_listing,
        min_price=config.min_price,
        min_avg_volume_m=config.min_avg_volume_m,
    )
    total_excl = sum(len(v) for v in excl.values())
    if total_excl:
        _log(f"  P0 过滤: 剩余 {len(bars_dict)} 只（排除 {total_excl} 只）")
        for reason, codes in excl.items():
            if codes:
                _log(f"    {reason}: {len(codes)} 只 → {codes[:5]}{'...' if len(codes)>5 else ''}")

    if not bars_dict:
        raise RuntimeError("No valid stock data loaded — cannot proceed.")

    _step("1.2  获取沪深300指数（benchmark）")
    t1 = time.time()
    bench_df = fetch_benchmark(DATA_START, DATA_END)
    _log(f"  沪深300: {len(bench_df)} 条  "
         f"{bench_df['date'].min()} ~ {bench_df['date'].max()}  "
         f"耗时 {time.time()-t1:.1f}s")

    _step("1.3-1.4  构建全局日历 + 写入 Qlib binary")
    t1 = time.time()
    global_calendar, qlib_symbols = write_qlib_data(bars_dict, bench_df, QLIB_DATA_DIR)
    _log(f"  全局日历: {len(global_calendar)} 个交易日  "
         f"{global_calendar[0]} ~ {global_calendar[-1]}")
    _log(f"  写入 {len(bars_dict)} 只股票 + CSI300  耗时 {time.time()-t1:.1f}s")
    _log(f"  目录: {QLIB_DATA_DIR}")

    # ── Stage 2: Qlib init ────────────────────────────────────────────────
    _section("阶段 2 / 8 — Qlib 初始化")

    _step("2.1  调用 qlib.init()")
    t1 = time.time()
    from qlib.constant import REG_CN
    qlib.init(provider_uri=str(QLIB_DATA_DIR), region=REG_CN)
    _log(f"  Qlib 初始化成功  耗时 {time.time()-t1:.1f}s")

    _step("2.2  验证数据可读性")
    from qlib.data import D
    t1 = time.time()
    # Use two stocks that are almost certainly in the universe
    check_syms = universe_qlib[:2] if len(universe_qlib) >= 2 else universe_qlib
    df_chk = D.features(
        check_syms,
        ["$close", "$volume"],
        start_time=config.test_start,
        end_time=config.test_end,
    )
    _log(f"  D.features 验证: shape={df_chk.shape}  耗时 {time.time()-t1:.1f}s")

    insts = D.list_instruments(
        D.instruments("custom"),
        start_time=config.train_start,
        end_time=config.test_end,
        as_list=True,
    )
    _log(f"  custom market 包含 {len(insts)} 只 instruments")

    # ── Stage 3: DataHandler (factor_source determines which feature set) ─────
    src = config.factor_source
    _section(f"阶段 3 / 8 — 因子矩阵计算 (factor_source={src})")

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

    _step(f"3.1  实例化 DataHandler (source={src})")
    _log(f"  标签定义: {config.label_expr}")
    _log(f"  fit_start_time={config.train_start}  fit_end_time={config.train_end}")
    if src != "alpha158":
        _log(f"  自定义因子数: {len(config.custom_factor_exprs)}")

    t1 = time.time()
    handler = _build_handler(config, learn_proc, infer_proc)
    _log(f"  DataHandler 初始化完成  耗时 {time.time()-t1:.1f}s")

    _step("3.2  构建 DatasetH（三段时序分割）")
    t1 = time.time()
    dataset = DatasetH(
        handler=handler,
        segments={
            "train": (config.train_start, config.train_end),
            "valid": (config.valid_start, config.valid_end),
            "test":  (config.test_start,  config.test_end),
        },
    )
    _log(f"  DatasetH 构建完成  耗时 {time.time()-t1:.1f}s")

    _step("3.3  检验各段数据维度")
    for seg in ("train", "valid", "test"):
        feat = dataset.prepare(seg, col_set="feature")
        dt   = feat.index.get_level_values("datetime")
        _log(f"  {seg:>5}  {feat.shape[0]:>6}行 × {feat.shape[1]:>3}列  "
             f"{dt.min().date()} ~ {dt.max().date()}")

    # ── Stage 4: LGBModel training ────────────────────────────────────────
    _section("阶段 4 / 8 — LightGBM 模型训练（QuantaAlpha 超参数）")

    _step("4.1  超参数")
    for k, v in config.model_params.items():
        _log(f"    {k:<30} = {v}")

    _step("4.2  执行 model.fit(dataset)")
    t1 = time.time()
    model = LGBModel(**config.model_params)
    model.fit(dataset)
    _log(f"  训练完成  耗时 {time.time()-t1:.1f}s")

    # ── Stage 5: Prediction ───────────────────────────────────────────────
    _section("阶段 5 / 8 — 模型预测（测试期评分）")

    _step("5.1  生成测试集预测分数")
    t1 = time.time()
    pred = model.predict(dataset, segment="test")
    _log(f"  预测完成  {len(pred)} 条  耗时 {time.time()-t1:.1f}s")
    _log(f"  分数范围: min={pred.min():.4f}  max={pred.max():.4f}  "
         f"mean={pred.mean():.4f}  std={pred.std():.4f}")

    _step("5.2  某日 Top5 股票预览")
    sample_dates = sorted(pred.index.get_level_values("datetime").unique())
    if len(sample_dates) >= 10:
        sd = sample_dates[len(sample_dates) // 2]
        try:
            day_pred = pred.xs(sd, level="datetime")
            top5 = day_pred.sort_values(ascending=False).head(5)
            _log(f"  {sd.date()} 预测排名前5:")
            for sym, score in top5.items():
                _log(f"    {sym}: {score:.4f}")
        except Exception:
            pass

    _step("5.3  IC 统计（非致命）")
    t1 = time.time()
    _models_dir = Path("/tmp/alphaforge_pipeline_models")
    _models_dir.mkdir(parents=True, exist_ok=True)
    try:
        exp_uri = str(_models_dir / "mlflow")
        with R.start(experiment_name="alphaforge_pipeline", uri=exp_uri):
            recorder = R.get_recorder()
            from qlib.workflow.record_temp import SignalRecord, SigAnaRecord
            SignalRecord(model, dataset, recorder).generate()
            SigAnaRecord(recorder).generate()
            ic_df = recorder.load_object("sig_analysis/ic.pkl")
        if ic_df is not None and not ic_df.empty:
            _log(f"  IC 分析完成  耗时 {time.time()-t1:.1f}s")
            _log(f"    Pearson  IC    均值 = {ic_df['IC'].mean():.4f}  "
                 f"std = {ic_df['IC'].std():.4f}")
            _log(f"    Spearman RankIC 均值 = {ic_df['RankIC'].mean():.4f}  "
                 f"std = {ic_df['RankIC'].std():.4f}")
            _log(f"    IC 正向占比 = {(ic_df['IC'] > 0).mean():.1%}")
            _log(f"    ICIR = {ic_df['IC'].mean() / (ic_df['IC'].std() + 1e-10):.3f}")
    except Exception as e:
        _log(f"  IC 统计失败（非致命）: {e}")

    # ── Stage 6: Backtest ─────────────────────────────────────────────────
    _section("阶段 6 / 8 — 组合回测（TopkDropoutStrategy + qlib_backtest）")

    EXCHANGE_KWARGS = {
        "limit_threshold": 0.095,
        "deal_price":      "open",
        "open_cost":       0.0005,
        # M1 fix: stamp duty reduced 2023-08-28; sell total = 0.05% + 0.05% = 0.10%
        "close_cost":      0.0010,
        "min_cost":        5,
    }

    # ── P1: Position cap — ensure single stock weight ≤ max_single_position ──
    effective_topk = config.topk
    if config.max_single_position > 0:
        min_topk_for_cap = int(np.ceil(1.0 / config.max_single_position))
        if effective_topk < min_topk_for_cap:
            _log(f"  P1 仓位上限: topk {effective_topk} → {min_topk_for_cap} "
                 f"(满足单股 ≤ {config.max_single_position:.0%} 约束)")
            effective_topk = min_topk_for_cap

    _step("6.1  回测配置")
    _log(f"  回测期间  : {config.test_start} ~ {config.test_end}")
    _log(f"  初始资金  : {config.account:,} 元")
    _log(f"  持仓上限  : Top {effective_topk} 只")
    _log(f"  每期换出  : 最多 {config.n_drop} 只")
    _log(f"  成交价格  : 次日开盘价（T+1）")

    _step("6.2  执行 qlib_backtest")
    t1 = time.time()
    try:
        portfolio_metric_dict, indicator_dict = qlib_backtest(
            executor={
                "class":       "SimulatorExecutor",
                "module_path": "qlib.backtest.executor",
                "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True},
            },
            strategy={
                "class":       "TopkDropoutStrategy",
                "module_path": "qlib.contrib.strategy.signal_strategy",
                "kwargs": {
                    "signal": pred,
                    "topk":   effective_topk,
                    "n_drop": config.n_drop,
                },
            },
            start_time=config.test_start,
            end_time=config.test_end,
            account=config.account,
            benchmark="SH000300",
            exchange_kwargs=EXCHANGE_KWARGS,
        )
    except Exception as exc:
        raise RuntimeError(f"qlib_backtest failed: {exc}") from exc

    _log(f"  回测完成  耗时 {time.time()-t1:.1f}s")

    _step("6.3  净值数据概览")
    pmd_1day = portfolio_metric_dict["1day"]
    port_df  = pmd_1day[0] if isinstance(pmd_1day, tuple) else pmd_1day

    trading_days = len(port_df)
    final_value  = port_df["account"].iloc[-1]
    _log(f"  模拟交易天数: {trading_days} 天")
    _log(f"  最终账户价值: {final_value:,.0f} 元（初始 {config.account:,} 元）")

    # ── Stage 7: Performance analysis ────────────────────────────────────
    _section("阶段 7 / 8 — 绩效分析")

    _step("7.1  超额收益序列")
    excess   = port_df["return"] - port_df["bench"]
    strat_cr = (1 + port_df["return"]).cumprod()
    bench_cr = (1 + port_df["bench"]).cumprod()

    _log(f"  策略累计收益: {strat_cr.iloc[-1] - 1:+.2%}")
    _log(f"  基准累计收益: {bench_cr.iloc[-1] - 1:+.2%}")
    _log(f"  超额累计收益: {strat_cr.iloc[-1]/bench_cr.iloc[-1] - 1:+.2%}")

    _step("7.2  核心风险收益指标")
    # Sharpe = strategy return / strategy vol (NOT IR)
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
    cum_val  = float(config.account) * strat_cr.iloc[-1]

    _log(f"  {'年化收益率（策略）':<28} {ann_ret:>+10.2%}")
    _log(f"  {'年化收益率（基准）':<28} {ann_bench:>+10.2%}")
    _log(f"  {'年化波动率':<30} {ret_vol:>10.2%}")
    _log(f"  {'最大回撤':<30} {mdd:>10.2%}")
    _log(f"  {'夏普比率':<30} {sharpe:>10.3f}")
    _log(f"  {'年化超额收益':<30} {ann_exc:>+10.2%}")
    _log(f"  {'信息比率（IR）':<29} {ir:>10.3f}")
    _log(f"  {'日胜率（策略>基准）':<28} {win_rate:>10.1%}")

    # ── Stage 8: Report ───────────────────────────────────────────────────
    _section("阶段 8 / 8 — 报告生成")

    metrics = {
        "annualized_return": ann_ret,
        "sharpe_ratio":      sharpe,
        "max_drawdown":      mdd,
        "information_ratio": ir,
        "win_rate":          win_rate,
        # Extra fields used by report.py
        "ann_bench":         ann_bench,
        "ret_vol":           ret_vol,
        "cum_val":           cum_val,
        # ann_exc passed via information_ratio_numerator to avoid overloading IR key
        "information_ratio_numerator": ann_exc,
    }

    report_path = build_report(
        config=config,
        port_df=port_df,
        pred=pred,
        metrics=metrics,
        output_dir=output_dir,
        effective_topk=effective_topk,  # LE-4 fix
    )
    _log(f"  报告已保存: {report_path}")

    # Save metrics.json
    public_metrics = {
        "annualized_return": ann_ret,
        "sharpe_ratio":      sharpe,
        "max_drawdown":      mdd,
        "information_ratio": ir,
        "win_rate":          win_rate,
        "report_path":       str(report_path),
    }
    _metrics_json = json.dumps(public_metrics, indent=2, ensure_ascii=False)
    (output_dir / "metrics.json").write_text(_metrics_json, encoding="utf-8")
    # CB-2 fix: also write to runs/current/ so the skill can read a stable path
    # regardless of the run_id.
    _current_dir = _RUNS_DIR / "current"
    _current_dir.mkdir(parents=True, exist_ok=True)
    (_current_dir / "metrics.json").write_text(_metrics_json, encoding="utf-8")

    total_elapsed = time.time() - pipeline_start
    _log(f"Pipeline 全部完成  总耗时 {total_elapsed:.1f}s")

    return public_metrics


# ──────────────────────────────────────────────────────────────────────────────
# DataHandler factory
# ──────────────────────────────────────────────────────────────────────────────

def _build_handler(config: RunConfig, learn_proc: list, infer_proc: list):
    """Build the appropriate Qlib DataHandler based on config.factor_source.

    factor_source options:
      "alpha158"  — Qlib's built-in Alpha158 (158 price/volume features, default)
      "custom"    — Only the expressions in config.custom_factor_exprs
      "combined"  — Alpha158 (158 features) + custom expressions merged
    """
    from qlib.data.dataset.handler import DataHandlerLP

    # Alpha158 accepts fit_start_time/fit_end_time; base DataHandlerLP does not
    alpha158_kwargs = dict(
        instruments="custom",
        start_time=config.train_start,
        end_time=config.test_end,
        fit_start_time=config.train_start,   # processors fit on train period only
        fit_end_time=config.train_end,
        learn_processors=learn_proc,
        infer_processors=infer_proc,
    )
    # DataHandlerLP base class: fit_start/end not supported — processors fit on
    # full start_time~end_time range (minor limitation vs Alpha158 path)
    dlp_kwargs = dict(
        instruments="custom",
        start_time=config.train_start,
        end_time=config.test_end,
        learn_processors=learn_proc,
        infer_processors=infer_proc,
    )

    if config.factor_source == "alpha158":
        from qlib.contrib.data.handler import Alpha158
        return Alpha158(**alpha158_kwargs, label=[config.label_expr])

    if config.factor_source in ("custom", "combined"):
        if not config.custom_factor_exprs:
            raise ValueError(
                f"factor_source='{config.factor_source}' requires non-empty "
                "custom_factor_exprs in config. "
                "Run eval_factors.py to populate the factor library first."
            )

        if config.factor_source == "custom":
            exprs = list(config.custom_factor_exprs)
            names = [f"F{i:03d}" for i in range(len(exprs))]
        else:
            # "combined": Alpha158 exprs + custom — get Alpha158 feature list
            from qlib.contrib.data.handler import Alpha158 as _A158
            _a = _A158(instruments="custom",
                       start_time=config.train_start, end_time=config.train_start)
            a158_exprs = list(_a.get_feature_config()[0])
            a158_names = list(_a.get_feature_config()[1])
            custom_exprs = list(config.custom_factor_exprs)
            custom_names = [f"CF{i:03d}" for i in range(len(custom_exprs))]
            exprs = a158_exprs + custom_exprs
            names = a158_names + custom_names

        data_loader = {
            "class": "QlibDataLoader",
            "kwargs": {
                "config": {
                    "feature": (exprs, names),
                    "label":   ([config.label_expr], ["label"]),
                },
                "freq": "day",
            },
        }
        return DataHandlerLP(**dlp_kwargs, data_loader=data_loader)

    raise ValueError(
        f"Unknown factor_source='{config.factor_source}'. "
        "Valid values: 'alpha158', 'custom', 'combined'."
    )


# ──────────────────────────────────────────────────────────────────────────────
# Universe resolution
# ──────────────────────────────────────────────────────────────────────────────

_DEFAULT_UNIVERSE = [
    "600519", "000001", "000858", "601318", "600036",
    "600900", "601166", "600276", "000651", "002415",
    "601888", "000333", "002594", "600309", "601012",
    "000568", "002714", "600406", "603259", "601601",
]


def _resolve_universe(config: RunConfig) -> list[str]:
    """Return a list of 6-digit A-share codes for the configured universe."""
    # If universe_codes already cached in config, use them
    if config.universe_codes and len(config.universe_codes) >= 10:
        _log(f"  股票池来自配置缓存: {len(config.universe_codes)} 只")
        return config.universe_codes

    if config.universe == "csi300":
        _log("  正在从 AkShare 获取沪深300成分股...")
        import akshare as ak
        try:
            df300 = ak.index_stock_cons_weight_csindex(symbol="000300")
            codes = df300["成分券代码"].astype(str).str.zfill(6).tolist()
            _log(f"  CSI300: {len(codes)} 只（实时获取）")
            # H1 WARNING: survivorship bias — today's CSI300 constituents used.
            _log("  [H1] 幸存者偏差：使用今日CSI300成分，历史回测不含已退市/已调出股票")
            # Cache in config
            config.universe_codes = codes
            return codes
        except Exception as e:
            _log(f"  CSI300 获取失败 ({e})，使用默认20只")
            return _DEFAULT_UNIVERSE

    # Try to parse as JSON list
    if config.universe.startswith("["):
        try:
            codes = json.loads(config.universe)
            return [str(c).zfill(6) for c in codes]
        except Exception:
            pass

    # Fallback
    return _DEFAULT_UNIVERSE
