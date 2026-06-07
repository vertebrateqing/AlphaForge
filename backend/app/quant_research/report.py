"""Report generation: monthly performance table, holdings simulation, Markdown output.

Extracted from scripts/run_pipeline_full.py stages 7.3–7.6.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from app.quant_research.config import RunConfig


def build_report(
    config: "RunConfig",
    port_df: pd.DataFrame,
    pred: pd.Series,
    metrics: dict[str, Any],
    output_dir: Path,
    effective_topk: int | None = None,
    yearly_data: list[dict] | None = None,
    trade_records: list[dict] | None = None,
    stock_names: dict[str, str] | None = None,
) -> Path:
    """Generate a Markdown report and write it to output_dir/report.md.

    Args:
        config:         RunConfig for this run (used for header metadata)
        port_df:        Daily portfolio DataFrame with columns [return, bench, account].
        pred:           Prediction Series indexed by (datetime, instrument).
        metrics:        Dict with keys: annualized_return, sharpe_ratio, etc.
        output_dir:     Directory where report.md will be written.
        effective_topk: LE-4 fix — actual topk used in backtest after P1 position cap
                        may increase config.topk.  Defaults to config.topk if None.
        yearly_data:    Optional list of yearly performance dicts from _compute_yearly_metrics.
        trade_records:  Optional list of trade dicts from _reconstruct_trades.
        stock_names:    Optional dict mapping Qlib symbol (SH/SZ prefix) to stock name.

    Returns:
        Path to the written report.md file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "report.md"

    ann_ret   = metrics.get("annualized_return", 0.0)
    ann_bench = metrics.get("ann_bench", 0.0)
    ann_exc   = metrics.get("information_ratio_numerator", ann_ret - ann_bench)
    ret_vol   = metrics.get("ret_vol", 0.0)
    mdd       = metrics.get("max_drawdown", 0.0)
    sharpe    = metrics.get("sharpe_ratio", 0.0)
    ir        = metrics.get("information_ratio", 0.0)
    win_rate  = metrics.get("win_rate", 0.0)
    cum_val   = metrics.get("cum_val", config.account)

    strat_cr = (1 + port_df["return"]).cumprod()
    bench_cr = (1 + port_df["bench"]).cumprod()

    # ── Stage 7.3: Monthly performance table ─────────────────────────────
    monthly_data = _compute_monthly(port_df, config.account)

    # ── Stage 7.4: Monthly holdings simulation ────────────────────────────
    # LE-4 fix: use effective_topk (may differ from config.topk after P1 cap)
    _topk = effective_topk if effective_topk is not None else config.topk
    monthly_holdings = _simulate_holdings(pred, _topk, config.n_drop)

    # ── Stage 7.5: Key-date model score snapshots ─────────────────────────
    test_dates = sorted(pred.index.get_level_values("datetime").unique())
    sample_idx = list(range(0, len(test_dates), max(1, len(test_dates) // 4)))[:4]
    final_portfolio: set[str] = (
        set(monthly_holdings[-1]["holdings"]) if monthly_holdings else set()
    )

    # ── Stage 7.6: Build Markdown ─────────────────────────────────────────
    md_lines: list[str] = [
        "# AlphaForge 回测报告",
        "",
        f"**Run ID**: `{config.run_id}`  ",
        f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M')}  ",
        f"**配置**: topk={_topk}{f' (P1调整自{config.topk})' if _topk != config.topk else ''}, "
        f"n_drop={config.n_drop}, "
        f"lr={config.model_params.get('learning_rate')}, "
        f"n_est={config.model_params.get('n_estimators')}, "
        f"account={config.account:,.0f}元  ",
        f"**训练期**: {config.train_start} ~ {config.train_end}  ",
        f"**验证期**: {config.valid_start} ~ {config.valid_end}  ",
        f"**测试期**: {config.test_start} ~ {config.test_end}  ",
        "",
        "## 核心指标汇总",
        "",
        "| 指标 | 数值 |",
        "|------|------|",
        f"| 年化收益率（策略） | {ann_ret:+.2%} |",
        f"| 年化收益率（基准） | {ann_bench:+.2%} |",
        f"| 年化超额收益 | {ann_exc:+.2%} |",
        f"| 年化波动率 | {ret_vol:.2%} |",
        f"| 最大回撤 | {mdd:+.2%} |",
        f"| 夏普比率 | {sharpe:.3f} |",
        f"| 信息比率 (IR) | {ir:.3f} |",
        f"| 日超额胜率 | {win_rate:.1%} |",
        f"| 期末总资产 | {cum_val:,.0f} 元 |",
        f"| 绝对盈亏 | {cum_val - config.account:+,.0f} 元 |",
        f"| 总收益率 | {(cum_val / config.account - 1):+.2%} |",
        "",
    ]

    # ── Yearly summary ────────────────────────────────────────────────────
    if yearly_data:
        md_lines += [
            "## 年度收益汇总",
            "",
            "| 年份 | 策略收益 | 基准收益 | 超额收益 | 最大回撤 | 夏普比率 | 年末资产(元) |",
            "|------|---------|---------|---------|---------|---------|------------|",
        ]
        for y in yearly_data:
            md_lines.append(
                f"| {y['year']} | {y['ret']:+.2%} | {y['bench']:+.2%} | "
                f"{y['excess']:+.2%} | {y['mdd']:.2%} | {y['sharpe']:.3f} | "
                f"{y['value_end']:,.0f} |"
            )
        md_lines.append("")

    md_lines += [
        "## 月度收益明细",
        "",
        "| 月份 | 策略收益 | 基准收益 | 超额 | 月内MDD | 月末净值 | 月末资产(元) |",
        "|------|---------|---------|------|---------|---------|------------|",
    ]

    for m in monthly_data:
        md_lines.append(
            f"| {m['month']} | {m['ret']:+.2%} | {m['bench']:+.2%} | "
            f"{m['excess']:+.2%} | {m['mdd']:+.2%} | "
            f"{m['value_end'] / config.account:.4f} | {m['value_end']:,.0f} |"
        )

    total_ret = strat_cr.iloc[-1] - 1
    bench_total = bench_cr.iloc[-1] - 1
    excess_total = strat_cr.iloc[-1] / bench_cr.iloc[-1] - 1
    md_lines += [
        f"| **合计** | **{total_ret:+.2%}** | **{bench_total:+.2%}** | "
        f"**{excess_total:+.2%}** | **{mdd:+.2%}** | "
        f"**{strat_cr.iloc[-1]:.4f}** | **{cum_val:,.0f}** |",
        "",
        "## 月度持仓变化",
        "",
    ]

    _snames = stock_names or {}

    for mh in monthly_holdings:
        md_lines.append(f"### {mh['month']}（选股日：{mh['date']}）")
        md_lines.append("")
        if mh["added"]:
            added_fmt = [f"{s}({_snames.get(s, '')})" if _snames.get(s) else s
                         for s in mh["added"]]
            md_lines.append(f"**▲ 新增**: {', '.join(added_fmt)}")
        if mh["removed"]:
            removed_fmt = [f"{s}({_snames.get(s, '')})" if _snames.get(s) else s
                           for s in mh["removed"]]
            md_lines.append(f"**▼ 移除**: {', '.join(removed_fmt)}")
        md_lines.append("")
        md_lines.append("| 股票代码 | 股票名称 | 模型评分 |")
        md_lines.append("|---------|---------|---------|")
        for sym, sc in zip(mh["holdings"], mh["scores"]):
            name = _snames.get(sym, "")
            md_lines.append(f"| {sym} | {name} | {sc:+.4f} |")
        md_lines.append("")

    # Key-date Top-15 snapshots
    if sample_idx:
        md_lines += ["## 关键日期模型 Top-15 评分", ""]
        for i in sample_idx:
            dt = test_dates[i]
            try:
                snap = (
                    pred.xs(dt, level="datetime")
                    .dropna()
                    .sort_values(ascending=False)
                    .head(15)
                )
            except KeyError:
                continue
            md_lines.append(f"### {dt.date()}")
            md_lines.append("")
            md_lines.append("| 排名 | 代码 | 模型分数 | 是否持仓 |")
            md_lines.append("|------|------|---------|---------|")
            for rank, (sym, sc) in enumerate(snap.items(), 1):
                in_port = "持仓" if sym in final_portfolio else ""
                md_lines.append(f"| #{rank} | {sym} | {sc:+.4f} | {in_port} |")
            md_lines.append("")

    # ── Per-year top-50 transactions ──────────────────────────────────────
    if trade_records:
        md_lines += ["## 交易记录（各年前50笔）", ""]

        # Group trades by year
        from collections import defaultdict
        trades_by_year: dict[str, list[dict]] = defaultdict(list)
        for t in trade_records:
            year = t["date"][:4]
            trades_by_year[year].append(t)

        for year in sorted(trades_by_year.keys()):
            year_trades = trades_by_year[year]
            top50 = year_trades[:50]
            md_lines += [
                f"### {year} 年（共 {len(year_trades)} 笔交易，展示前50笔）",
                "",
                "| 交易日 | 股票代码 | 股票名称 | 方向 | 价格(元) | 股数 | 手续费(元) | 剩余现金(元) | 持仓数 |",
                "|--------|---------|---------|------|---------|------|----------|------------|------|",
            ]
            for t in top50:
                md_lines.append(
                    f"| {t['date']} | {t['stock_code']} | {t['stock_name']} | "
                    f"{t['action']} | {t['price']:,.3f} | {t['shares']:,} | "
                    f"{t['commission']:,.2f} | {t['cash']:,.2f} | {t['n_holdings']} |"
                )
            md_lines.append("")

    report_path.write_text("\n".join(md_lines), encoding="utf-8")
    return report_path


# ──────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────────────────────

def _compute_monthly(port_df: pd.DataFrame, account: float) -> list[dict]:
    """Compute monthly performance breakdown (stage 7.3)."""
    pdf = port_df.copy()
    pdf.index = pd.to_datetime(pdf.index)
    pdf["_ym"] = pdf.index.to_period("M")

    monthly_data: list[dict] = []
    cum_val = float(account)

    for ym, grp in pdf.groupby("_ym"):
        m_ret   = float((1 + grp["return"]).prod() - 1)
        m_bench = float((1 + grp["bench"]).prod() - 1)
        cum_val_before = cum_val
        cum_val *= (1 + m_ret)
        _cum = (1 + grp["return"]).cumprod()
        m_mdd = float(((_cum - _cum.cummax()) / _cum.cummax()).min())
        monthly_data.append({
            "month":       str(ym),
            "ret":         m_ret,
            "bench":       m_bench,
            "excess":      m_ret - m_bench,
            "mdd":         m_mdd,
            "value_start": cum_val_before,
            "value_end":   cum_val,
            "days":        len(grp),
        })

    return monthly_data


def _simulate_holdings(
    pred: pd.Series,
    topk: int,
    n_drop: int,
) -> list[dict]:
    """Simulate monthly TopkDropoutStrategy holdings (stage 7.4).

    Replays the same selection logic as Qlib's TopkDropoutStrategy so that
    the report shows what the strategy actually held each month.
    """
    test_dates = sorted(pred.index.get_level_values("datetime").unique())

    # Find first trading day of each month
    month_first: dict[str, "pd.Timestamp"] = {}
    for dt in test_dates:
        ym = dt.strftime("%Y-%m")
        if ym not in month_first:
            month_first[ym] = dt

    portfolio: set[str] = set()
    monthly_holdings: list[dict] = []

    for ym in sorted(month_first.keys()):
        dt = month_first[ym]
        try:
            day_sc = pred.xs(dt, level="datetime").dropna()
        except KeyError:
            continue

        ranked = day_sc.sort_values(ascending=False)

        if not portfolio:
            new_port = set(ranked.head(topk).index.tolist())
            added: set[str] = new_port
            removed: set[str] = set()
        else:
            held_sc  = day_sc.reindex(list(portfolio)).dropna()
            to_drop  = set(held_sc.sort_values().head(n_drop).index.tolist())
            kept     = portfolio - to_drop
            cands    = [s for s in ranked.index if s not in kept]
            to_add   = set(cands[: max(topk - len(kept), 0)])
            added    = to_add
            removed  = to_drop
            new_port = kept | to_add

        portfolio = new_port
        scores = day_sc.reindex(list(portfolio)).sort_values(ascending=False)

        monthly_holdings.append({
            "month":    ym,
            "date":     str(dt.date()),
            "holdings": list(scores.index),
            "scores":   list(scores.values),
            "added":    sorted(added),
            "removed":  sorted(removed),
        })

    return monthly_holdings
