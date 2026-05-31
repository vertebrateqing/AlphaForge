"""StockFilter: hard rule-based filtering for the selection pipeline."""

from __future__ import annotations

import logging
from datetime import datetime

import pandas as pd

from app.schemas.selection import FilterConfig

logger = logging.getLogger(__name__)


class StockFilter:
    """Hard filter: exclude stocks that fail any enabled rule.

    Rules are applied independently; a stock must pass ALL enabled rules.
    """

    def filter(
        self,
        universe: list[str],
        bars: dict[str, pd.DataFrame],
        config: FilterConfig,
        instrument_meta: dict[str, dict[str, object]] | None = None,
    ) -> list[str]:
        """Return filtered universe.

        Args:
            universe: Candidate stock symbols.
            bars: symbol -> DataFrame(date, open, high, low, close, volume[, amount]).
            config: FilterConfig controlling which rules are active.
            instrument_meta: symbol -> {name: str, list_date: str YYYY-MM-DD}.

        Returns:
            List of symbols that pass all enabled filters.
        """
        result: list[str] = []
        for sym in universe:
            if self._passes(sym, bars, config, instrument_meta):
                result.append(sym)
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _passes(
        self,
        sym: str,
        bars: dict[str, pd.DataFrame],
        config: FilterConfig,
        meta: dict[str, dict[str, object]] | None,
    ) -> bool:
        df = bars.get(sym)
        if df is None or df.empty:
            return False

        # Ensure close/volume columns exist
        if "close" not in df.columns or "volume" not in df.columns:
            return False

        last_close = float(df["close"].iloc[-1])
        last_volume = float(df["volume"].iloc[-1])

        # 1. Suspend check
        if config.exclude_suspended and last_volume == 0:
            return False

        # 2. Price range
        if last_close < config.min_price or last_close > config.max_price:
            return False

        # 3. Average turnover (last 20 bars)
        # min_turnover_million is in 万CNY/day (e.g. 3000 = 3000万元/day)
        tail20 = df.tail(20)
        if "amount" in df.columns:
            avg_amount_yuan = float(tail20["amount"].mean())
            # Convert yuan → 万元 by dividing by 1e4
            avg_turnover_wan = avg_amount_yuan / 1e4
        else:
            # volume is in 手 (100 shares); close * volume * 100 = approx yuan
            avg_amount_yuan = float((tail20["close"] * tail20["volume"] * 100).mean())
            avg_turnover_wan = avg_amount_yuan / 1e4
        if avg_turnover_wan < config.min_turnover_million:
            return False

        # 4. Recent 5-day return: need at least 6 bars
        if len(df) >= 6:
            close_arr = df["close"].values
            recent_return = float(close_arr[-1]) / float(close_arr[-6]) - 1.0
            if recent_return > config.max_recent_return_5d:
                return False

        # 5. ST / special treatment
        if config.exclude_st and meta is not None:
            sym_meta = meta.get(sym)
            if sym_meta is not None:
                name = str(sym_meta.get("name", ""))
                if "ST" in name:
                    return False

        # 6. Listing age
        if meta is not None:
            sym_meta = meta.get(sym)
            if sym_meta is not None:
                list_date_str = str(sym_meta.get("list_date", ""))
                if list_date_str:
                    try:
                        list_dt = datetime.strptime(list_date_str, "%Y-%m-%d")
                        # Use last bar date as reference
                        last_date_str = str(df["date"].iloc[-1]) if "date" in df.columns else ""
                        if last_date_str:
                            ref_dt = datetime.strptime(last_date_str[:10], "%Y-%m-%d")
                        else:
                            ref_dt = datetime.utcnow()
                        days_listed = (ref_dt - list_dt).days
                        if days_listed < config.min_listing_days:
                            return False
                    except (ValueError, TypeError):
                        logger.debug("Could not parse list_date for %s", sym)

        return True
