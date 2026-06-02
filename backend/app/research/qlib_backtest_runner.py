"""QlibBacktestRunner — full QuantaAlpha pipeline using only Qlib native APIs.

Exact flow from QuantaAlpha's BacktestRunner.run():
  qlib.init → DatasetH(Alpha158) → LGBModel.fit → pred
  → TopkDropoutStrategy → qlib_backtest → risk_analysis → metrics

Config values match QuantaAlpha's configs/backtest.yaml exactly.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

# ── QuantaAlpha exact hyperparams (from configs/backtest.yaml) ─────────────
QLIB_MODEL_PARAMS: dict[str, Any] = {
    "loss": "mse",
    "learning_rate": 0.1,
    "max_depth": 8,
    "num_leaves": 210,
    "colsample_bytree": 0.8879,
    "subsample": 0.8789,
    "lambda_l1": 205.6999,
    "lambda_l2": 580.9768,
    "num_threads": 4,          # reduced from 20 for local
    "seed": 42,
    "early_stopping_rounds": 50,
    "n_estimators": 500,
    "min_child_samples": 100,
}

# ── QuantaAlpha exact exchange config ──────────────────────────────────────
QLIB_EXCHANGE_KWARGS: dict[str, Any] = {
    "limit_threshold": 0.095,   # A-share ~±10% price limit
    "deal_price": "open",        # execute at next-day open (T+1)
    "open_cost": 0.0005,         # 0.05% buy commission
    # M1 fix: stamp duty reduced from 0.10% to 0.05% effective 2023-08-28.
    "close_cost": 0.0010,        # 0.10% sell (0.05% commission + 0.05% stamp duty)
    "min_cost": 5,               # minimum cost per trade (CNY)
}


class QlibBacktestRunner:
    """Full QuantaAlpha backtesting pipeline using Qlib native APIs only.

    Requires Qlib CN data at ~/.qlib/qlib_data/cn_data/ (or custom qlib_dir).
    Use QlibDataWriter.write_bars() to populate data from AkShare cache.
    """

    def __init__(
        self,
        qlib_dir: str = "~/.qlib/qlib_data/cn_data",
        models_dir: str = "/tmp/alphaforge_qlib_models",
    ) -> None:
        self._qlib_dir = qlib_dir
        self._models_dir = models_dir
        Path(models_dir).mkdir(parents=True, exist_ok=True)

        from app.research.qlib_factor_store import _ensure_qlib_init
        self._ready = _ensure_qlib_init(qlib_dir)

    def _write_market_file(self, symbols: list[str], market: str = "custom") -> str:
        """Write a custom market instruments file and return the market name.

        Qlib looks up instruments/{market}.txt when given a market name string.
        Each line: {SYMBOL}\\t{start_date}\\t{end_date}
        """
        inst_dir = Path(self._qlib_dir).expanduser() / "instruments"
        inst_dir.mkdir(parents=True, exist_ok=True)
        market_file = inst_dir / f"{market}.txt"

        # Read all.txt to get date ranges for each symbol
        all_file = inst_dir / "all.txt"
        date_map: dict[str, tuple[str, str]] = {}
        if all_file.exists():
            for line in all_file.read_text().strip().split("\n"):
                parts = line.strip().split("\t")
                if len(parts) >= 3:
                    date_map[parts[0]] = (parts[1], parts[2])

        lines = []
        for sym in symbols:
            start, end = date_map.get(sym, ("2016-01-01", "2024-12-31"))
            lines.append(f"{sym}\t{start}\t{end}")
        market_file.write_text("\n".join(lines) + "\n")
        logger.info("Wrote market file %s with %d symbols", market_file, len(symbols))
        return market

    def run(
        self,
        instruments: str | list[str] = "csi300",
        train_start:  str = "2016-01-01",
        train_end:    str = "2020-12-31",
        valid_start:  str = "2021-01-01",
        valid_end:    str = "2021-12-31",
        test_start:   str = "2022-01-01",
        test_end:     str = "2025-12-26",
        factor_set:   str = "alpha158",
        topk:         int = 50,
        n_drop:       int = 5,
        benchmark:    str = "SH000300",
        account:      float = 100_000_000,
        model_params: dict[str, Any] | None = None,
        experiment_name: str = "alphaforge_qlib",
        label_expr:   str = "Ref($close,-2)/Ref($close,-1)-1",
    ) -> dict[str, Any]:
        """Run the full QuantaAlpha pipeline. Returns metrics dict.

        Raises RuntimeError if Qlib data not initialized.
        """
        if not self._ready:
            raise RuntimeError(
                "Qlib not initialized. Run QlibDataWriter.write_bars() first, "
                "or download CN data to ~/.qlib/qlib_data/cn_data/"
            )

        from qlib.contrib.model.gbdt import LGBModel
        from qlib.data.dataset import DatasetH, DataHandlerLP
        from qlib.contrib.strategy.signal_strategy import TopkDropoutStrategy
        from qlib.backtest import backtest as qlib_backtest
        from qlib.contrib.evaluate import risk_analysis
        from qlib.workflow import R
        from qlib.workflow.record_temp import SignalRecord, SigAnaRecord

        handler_class = "Alpha158" if factor_set == "alpha158" else "Alpha360"
        handler_module = "qlib.contrib.data.handler"

        # Preprocessors — exact match to QuantaAlpha backtest.yaml
        learn_processors = [
            {"class": "Fillna",     "kwargs": {"fields_group": "feature"}},
            {"class": "ProcessInf"},
            {"class": "DropnaLabel"},
            {"class": "CSRankNorm", "kwargs": {"fields_group": "feature"}},
            {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}},
        ]
        infer_processors = [
            {"class": "Fillna",     "kwargs": {"fields_group": "feature"}},
            {"class": "ProcessInf"},
            {"class": "CSRankNorm", "kwargs": {"fields_group": "feature"}},
            {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}},
        ]

        # 1. Resolve instruments: if a list is passed, write a custom market file
        #    and use the market name. Qlib DataHandler requires a market name string,
        #    not a raw list (it looks up instruments/{market}.txt internally).
        if isinstance(instruments, list):
            instruments_arg = self._write_market_file(instruments)
        else:
            instruments_arg = instruments  # already a market name like "csi300" or "all"

        # 1. Build handler directly using Alpha158/Alpha360 constructor
        #    (do NOT wrap in DataHandlerLP — Alpha158 already IS a DataHandlerLP subclass)
        logger.info("Building %s handler (train %s~%s, test %s~%s)…",
                    handler_class, train_start, train_end, test_start, test_end)
        if factor_set == "alpha158":
            from qlib.contrib.data.handler import Alpha158
            handler = Alpha158(
                instruments=instruments_arg,
                start_time=train_start,
                end_time=test_end,
                fit_start_time=train_start,
                fit_end_time=train_end,
                infer_processors=infer_processors,
                learn_processors=learn_processors,
            )
        else:
            from qlib.contrib.data.handler import Alpha360
            handler = Alpha360(
                instruments=instruments_arg,
                start_time=train_start,
                end_time=test_end,
                fit_start_time=train_start,
                fit_end_time=train_end,
                infer_processors=infer_processors,
                learn_processors=learn_processors,
            )
        dataset = DatasetH(
            handler=handler,
            segments={
                "train": (train_start, train_end),
                "valid": (valid_start, valid_end),
                "test":  (test_start,  test_end),
            },
        )

        # 2. Train LGBModel
        params = {**QLIB_MODEL_PARAMS, **(model_params or {})}
        logger.info("Training LGBModel (n_estimators=%d, lr=%.3f)…",
                    params.get("n_estimators", 500), params.get("learning_rate", 0.1))
        model = LGBModel(**params)
        model.fit(dataset)

        # 3. Generate predictions on test set
        pred = model.predict(dataset, segment="test")
        logger.info("Predictions: %d rows", len(pred))

        # 4. IC metrics via SignalRecord + SigAnaRecord
        ic_metrics: dict[str, float] = {}
        try:
            import os
            exp_uri = str(Path(self._models_dir) / "mlflow")
            with R.start(experiment_name=experiment_name, uri=exp_uri):
                recorder = R.get_recorder()
                SignalRecord(model, dataset, recorder).generate()
                SigAnaRecord(recorder).generate()
                ic_df = recorder.load_object("sig_analysis/ic.pkl")
                if ic_df is not None and not ic_df.empty:
                    ic_metrics = {
                        "ic":         float(ic_df["IC"].mean()),
                        "rank_ic":    float(ic_df["RankIC"].mean()),
                        "ic_ir":      float(ic_df["IC"].mean() / (ic_df["IC"].std() + 1e-10)),
                        "rank_ic_ir": float(ic_df["RankIC"].mean() / (ic_df["RankIC"].std() + 1e-10)),
                    }
                    logger.info("IC=%.4f RankIC=%.4f ICIR=%.3f",
                                ic_metrics["ic"], ic_metrics["rank_ic"], ic_metrics["ic_ir"])
        except Exception as exc:
            logger.warning("SignalRecord/SigAnaRecord failed (non-fatal): %s", exc)

        # 5. qlib_backtest with TopkDropoutStrategy
        logger.info("Running qlib_backtest (topk=%d, n_drop=%d, %s~%s)…",
                    topk, n_drop, test_start, test_end)
        try:
            portfolio_metric_dict, indicator_dict = qlib_backtest(
                executor={
                    "class": "SimulatorExecutor",
                    "module_path": "qlib.backtest.executor",
                    "kwargs": {
                        "time_per_step": "day",
                        "generate_portfolio_metrics": True,
                    },
                },
                strategy={
                    "class": "TopkDropoutStrategy",
                    "module_path": "qlib.contrib.strategy.signal_strategy",
                    "kwargs": {
                        "signal": pred,
                        "topk":   topk,
                        "n_drop": n_drop,
                    },
                },
                start_time=test_start,
                end_time=test_end,
                account=account,
                benchmark=benchmark,
                exchange_kwargs=QLIB_EXCHANGE_KWARGS,
            )

            # 6. Extract portfolio DataFrame
            # In Qlib 0.9.7, portfolio_metric_dict["1day"] is a tuple:
            #   (DataFrame with columns [account, return, bench, ...], dict of positions)
            pmd_1day = portfolio_metric_dict["1day"]
            if isinstance(pmd_1day, tuple):
                port_df = pmd_1day[0]
            else:
                port_df = pmd_1day

            # H3 fix: compute Sharpe and IR separately from correct return series.
            #   Sharpe = annualized strategy return / strategy return volatility
            #   IR     = annualized excess return / excess return volatility
            # Previously, both were computed from risk_analysis(excess) and set to
            # analysis_df.loc["information_ratio"], so sharpe_ratio == information_ratio.
            n_days = max(len(port_df), 1)
            excess = port_df["return"] - port_df["bench"]

            # Strategy metrics (for Sharpe)
            ann_ret = (1 + float(port_df["return"].sum())) ** (252 / n_days) - 1
            ret_vol = float(port_df["return"].std()) * (252 ** 0.5)
            sharpe = ann_ret / ret_vol if ret_vol > 1e-10 else 0.0

            # Excess return metrics (for IR and MDD on excess series)
            excess_mean = float(excess.mean()) * 252
            excess_std  = float(excess.std())  * (252 ** 0.5)
            ir = excess_mean / excess_std if excess_std > 1e-10 else 0.0

            cum = (1 + port_df["return"]).cumprod()
            mdd = float(((cum - cum.cummax()) / cum.cummax()).min())

            backtest_metrics: dict[str, float] = {
                "annualized_return": ann_ret,
                "sharpe_ratio":      sharpe,  # strategy return / strategy vol
                "max_drawdown":      mdd,
                "information_ratio": ir,      # excess return / excess vol
            }

        except Exception as exc:
            # H4 fix: raise instead of silently returning zeros.
            # Returning {"sharpe_ratio": 0.0, ...} is indistinguishable from a
            # strategy that genuinely produced zero returns, causing the evolutionary
            # loop to record a failed backtest as a valid result.
            raise RuntimeError(f"qlib_backtest pipeline failed: {exc}") from exc

        return {
            **ic_metrics,
            **backtest_metrics,
            "instruments": instruments,
            "factor_set":  factor_set,
            "topk":        topk,
            "n_drop":      n_drop,
        }
