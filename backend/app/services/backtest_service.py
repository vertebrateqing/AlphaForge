"""Backtest execution service."""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime
from typing import Any

import pandas as pd

from app.backtest.engine import BacktestConfig, BacktestEngine
from app.core.database import get_mongo_db
from app.schemas.backtest import BacktestResultOut, BacktestRunCreate, BacktestRunOut, DailyReturn, TradeRecord

logger = logging.getLogger(__name__)

_RUNS_COLLECTION = "backtest_runs"


class BacktestService:
    """Backtest execution and result management service."""

    def _db(self) -> Any:
        try:
            return get_mongo_db()
        except Exception:
            return None

    async def submit(self, run_in: BacktestRunCreate) -> BacktestRunOut:
        """Submit a backtest task (runs synchronously in background task)."""
        run_id = str(uuid.uuid4())
        now = datetime.utcnow()

        doc: dict[str, Any] = {
            "run_id": run_id,
            "status": "pending",
            "strategy_name": run_in.strategy_name,
            "strategy_params": run_in.strategy_params,
            "universe": run_in.universe,
            "start_date": str(run_in.start_date),
            "end_date": str(run_in.end_date),
            "initial_capital": run_in.initial_capital,
            "commission_rate": run_in.commission_rate,
            "slippage": run_in.slippage,
            "created_at": now,
            "completed_at": None,
            "error": None,
            "metrics": None,
            "daily_returns": [],
            "trades": [],
        }

        db = self._db()
        if db is not None:
            try:
                await db[_RUNS_COLLECTION].insert_one(doc)
            except Exception as exc:
                logger.warning("Failed to persist backtest run: %s", exc)

        # Run backtest asynchronously in a thread pool
        asyncio.create_task(self._run_async(run_id, run_in))

        return BacktestRunOut(
            run_id=run_id,
            status="pending",
            strategy_name=run_in.strategy_name,
            start_date=str(run_in.start_date),
            end_date=str(run_in.end_date),
            created_at=now,
        )

    async def _run_async(self, run_id: str, run_in: BacktestRunCreate) -> None:
        """Execute backtest in thread pool and update MongoDB."""
        db = self._db()
        try:
            # Update status to running
            if db is not None:
                await db[_RUNS_COLLECTION].update_one(
                    {"run_id": run_id}, {"$set": {"status": "running"}}
                )

            # Fetch market data
            from app.services.data_service import DataService
            data_svc = DataService()
            universe = run_in.universe if run_in.universe else ["600519", "000001"]

            bars_data: dict[str, pd.DataFrame] = {}
            for symbol in universe:
                bars = await data_svc.get_bars(
                    symbol,
                    str(run_in.start_date),
                    str(run_in.end_date),
                )
                if bars:
                    bars_data[symbol] = pd.DataFrame([b.model_dump() for b in bars])

            if not bars_data:
                raise ValueError(f"No market data found for universe: {universe}")

            # Run backtest
            config = BacktestConfig(
                strategy_name=run_in.strategy_name,
                strategy_params=run_in.strategy_params or {},
                universe=universe,
                start_date=str(run_in.start_date),
                end_date=str(run_in.end_date),
                initial_capital=run_in.initial_capital,
                commission_rate=run_in.commission_rate,
                stamp_duty_rate=getattr(run_in, "stamp_duty_rate", 0.001),
                slippage=run_in.slippage,
            )

            # Auto-register strategies
            _ensure_strategies_registered()

            # Fetch benchmark returns for IR/alpha/beta
            from app.backtest.metrics import fetch_benchmark_returns
            benchmark_sym = getattr(run_in, "benchmark", "sh000300")
            benchmark_rets = await asyncio.get_event_loop().run_in_executor(
                None,
                fetch_benchmark_returns,
                benchmark_sym,
                str(run_in.start_date),
                str(run_in.end_date),
            )

            loop = asyncio.get_event_loop()
            engine = BacktestEngine(bars_data)
            result = await loop.run_in_executor(None, engine.run, config)

            # Re-compute metrics with benchmark
            from app.backtest.metrics import compute_metrics
            result.metrics.update(
                compute_metrics(result.daily_values, result.trades, benchmark_rets)
            )

            # Format results
            daily_returns_docs = [
                {"date": d["date"], "value": d["value"], "return_pct": d.get("return_pct", 0.0)}
                for d in result.daily_values
            ]
            trades_docs = result.trades

            # Persist results
            if db is not None:
                await db[_RUNS_COLLECTION].update_one(
                    {"run_id": run_id},
                    {
                        "$set": {
                            "status": "completed",
                            "completed_at": datetime.utcnow(),
                            "metrics": result.metrics,
                            "daily_returns": daily_returns_docs,
                            "trades": trades_docs,
                            "final_positions": result.final_positions,
                        }
                    },
                )

        except Exception as exc:
            logger.error("Backtest run %s failed: %s", run_id, exc, exc_info=True)
            if db is not None:
                try:
                    await db[_RUNS_COLLECTION].update_one(
                        {"run_id": run_id},
                        {"$set": {"status": "failed", "error": str(exc), "completed_at": datetime.utcnow()}},
                    )
                except Exception:
                    pass

    async def get_run(self, run_id: str) -> BacktestRunOut | None:
        """Get run status by ID."""
        db = self._db()
        if db is None:
            return None
        try:
            doc = await db[_RUNS_COLLECTION].find_one({"run_id": run_id}, {"_id": 0})
            if not doc:
                return None
            return BacktestRunOut(
                run_id=doc["run_id"],
                status=doc["status"],
                strategy_name=doc.get("strategy_name", ""),
                start_date=doc.get("start_date", ""),
                end_date=doc.get("end_date", ""),
                created_at=doc.get("created_at", datetime.utcnow()),
                completed_at=doc.get("completed_at"),
                error=doc.get("error"),
                metrics_json=doc.get("metrics"),
            )
        except Exception as exc:
            logger.error("get_run failed: %s", exc)
            return None

    async def list_runs(self, limit: int = 50, offset: int = 0) -> list[BacktestRunOut]:
        """List all backtest runs sorted by creation time desc."""
        db = self._db()
        if db is None:
            return []
        try:
            cursor = (
                db[_RUNS_COLLECTION]
                .find({}, {"_id": 0, "daily_returns": 0, "trades": 0})
                .sort("created_at", -1)
                .skip(offset)
                .limit(limit)
            )
            docs = await cursor.to_list(length=limit)
            result = []
            for doc in docs:
                result.append(BacktestRunOut(
                    run_id=doc["run_id"],
                    status=doc["status"],
                    strategy_name=doc.get("strategy_name", ""),
                    start_date=doc.get("start_date", ""),
                    end_date=doc.get("end_date", ""),
                    created_at=doc.get("created_at", datetime.utcnow()),
                    completed_at=doc.get("completed_at"),
                    error=doc.get("error"),
                    metrics_json=doc.get("metrics"),
                ))
            return result
        except Exception as exc:
            logger.error("list_runs failed: %s", exc)
            return []

    async def get_result(self, run_id: str) -> BacktestResultOut | None:
        """Get full backtest result by run ID."""
        db = self._db()
        if db is None:
            return None
        try:
            doc = await db[_RUNS_COLLECTION].find_one({"run_id": run_id}, {"_id": 0})
            if not doc:
                return None

            daily_returns = [
                DailyReturn(
                    date=d["date"],
                    value=float(d.get("value", 0)),
                    return_pct=float(d.get("return_pct", 0)),
                )
                for d in doc.get("daily_returns", [])
            ]

            trades = []
            for t in doc.get("trades", []):
                try:
                    trades.append(TradeRecord(
                        date=t["date"],
                        symbol=t["symbol"],
                        side=t["side"],
                        price=float(t.get("price", 0)),
                        quantity=float(t.get("shares", 0)),
                        commission=float(t.get("commission", 0)),
                        pnl=float(t.get("pnl", 0)) if t.get("pnl") is not None else None,
                    ))
                except Exception:
                    pass

            return BacktestResultOut(
                run_id=run_id,
                status=doc["status"],
                metrics=doc.get("metrics") or {},
                daily_returns=daily_returns,
                trades=trades,
                positions_history=[],
            )
        except Exception as exc:
            logger.error("get_result failed: %s", exc)
            return None


def _ensure_strategies_registered() -> None:
    """Auto-register built-in strategies."""
    try:
        from app.strategy.registry import StrategyRegistry
        registry = StrategyRegistry()
        registry.load_builtin()
    except Exception as exc:
        logger.warning("Strategy auto-register failed: %s", exc)


async def run_sync(config: BacktestRunCreate) -> "BacktestResultOut":
    """Module-level convenience for running synchronously (for testing)."""
    import uuid
    svc = BacktestService()
    run_id = str(uuid.uuid4())
    await svc._run_async(run_id, config)
    result = await svc.get_result(run_id)
    if result is None:
        from app.schemas.backtest import BacktestResultOut
        from app.backtest.metrics import _empty_metrics
        result = BacktestResultOut(
            run_id=run_id,
            status="failed",
            metrics=_empty_metrics(),
            daily_returns=[],
            trades=[],
            positions_history=[],
        )
    return result
