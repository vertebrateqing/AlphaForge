#!/usr/bin/env python3
"""Label data diagnostic: distribution, NaN rate, CSRankNorm validity."""
import os, sys, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent / "backend"))


def main():
    import numpy as np
    import pandas as pd
    from pathlib import Path

    from app.quant_research.config import RunConfig
    from app.quant_research.pipeline import _build_handler
    from app.quant_research.walk_forward import _MonthConfig

    cfg = RunConfig.from_json("runs/current/config.json")
    cfg.wf_validation_months = 3

    TRAIN_START = "2020-10-02"
    TRAIN_END   = "2025-10-02"
    VALID_START = "2025-10-03"
    VALID_END   = "2025-12-31"
    PRED_END    = "2026-01-31"

    import qlib
    from qlib.constant import REG_CN
    from qlib.data.dataset import DatasetH
    from qlib.data.dataset.handler import DataHandlerLP

    qlib.init(provider_uri=str(Path("~/.qlib/qlib_data/cn_data").expanduser()),
              region=REG_CN)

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
    ]

    month_cfg = _MonthConfig(base=cfg, train_start=TRAIN_START,
                             train_end=TRAIN_END, test_end=PRED_END)
    handler = _build_handler(month_cfg, learn_proc, infer_proc)
    dataset = DatasetH(
        handler=handler,
        segments={
            "train": (TRAIN_START, TRAIN_END),
            "valid": (VALID_START, VALID_END),
            "test":  ("2026-01-01", PRED_END),
        },
    )

    df_tr_raw = dataset.prepare("train", col_set=["label"], data_key=DataHandlerLP.DK_R)
    df_va_raw = dataset.prepare("valid", col_set=["label"], data_key=DataHandlerLP.DK_R)
    df_tr     = dataset.prepare("train", col_set=["feature","label"], data_key=DataHandlerLP.DK_L)
    df_va     = dataset.prepare("valid", col_set=["feature","label"], data_key=DataHandlerLP.DK_L)

    y_tr_raw = df_tr_raw["label"].squeeze()
    y_va_raw = df_va_raw["label"].squeeze()
    y_tr     = df_tr["label"].squeeze()
    y_va     = df_va["label"].squeeze()

    def section(t):
        print(f"\n{'='*62}\n  {t}\n{'='*62}")

    def stats(name, s):
        c = s.dropna()
        qs = c.quantile([0.01,0.05,0.25,0.5,0.75,0.95,0.99])
        print(f"\n  [{name}]  n={len(c):,}  NaN={s.isna().mean()*100:.2f}%")
        print(f"    mean={c.mean():.6f}  std={c.std():.6f}  "
              f"skew={c.skew():.3f}  kurt={c.kurt():.3f}")
        print(f"    p1={qs[0.01]:.4f}  p25={qs[0.25]:.4f}  "
              f"p50={qs[0.50]:.4f}  p75={qs[0.75]:.4f}  p99={qs[0.99]:.4f}")
        print(f"    正={( c>0).mean()*100:.1f}%  负={(c<0).mean()*100:.1f}%  "
              f"|>10%|={(c.abs()>0.10).mean()*100:.1f}%  "
              f"|>20%|={(c.abs()>0.20).mean()*100:.1f}%")

    section(f"RAW label  (label_expr={cfg.label_expr})")
    stats("Train RAW", y_tr_raw)
    stats("Valid RAW", y_va_raw)

    section("CSRankNorm 后标签分布")
    stats("Train NORM", y_tr)
    stats("Valid NORM", y_va)

    section("逐日截面统计（NORM：mean≈0, std≈1 ?）")
    for series, label in [(y_tr, "Train NORM"), (y_va, "Valid NORM")]:
        dates = series.index.get_level_values("datetime")
        g     = series.groupby(dates)
        means, stds, cnts = g.mean(), g.std(), g.count()
        print(f"\n  {label}  ({dates.min().date()} ~ {dates.max().date()}, "
              f"{len(means)}交易日)")
        print(f"    每日均值: {means.mean():.5f} ± {means.std():.5f}  "
              f"[{means.min():.4f}, {means.max():.4f}]")
        print(f"    每日 std: {stds.mean():.5f} ± {stds.std():.5f}  "
              f"[{stds.min():.4f}, {stds.max():.4f}]")
        print(f"    每日样本: {cnts.mean():.0f} ± {cnts.std():.0f}  "
              f"[{cnts.min()}, {cnts.max()}]")
        bad = (stds < 0.9).sum()
        if bad:
            print(f"    ⚠ std < 0.9 的日期: {bad} 天")

    section("日期边界 & 泄露检查")
    tr_dates = y_tr_raw.index.get_level_values("datetime")
    va_dates = y_va_raw.index.get_level_values("datetime")
    print(f"  Train 最后5日: {sorted(set(tr_dates))[-5:]}")
    print(f"  Valid  前5日: {sorted(set(va_dates))[:5]}")
    overlap = set(tr_dates) & set(va_dates)
    print(f"  重叠天数: {len(overlap)}  {'⚠ 有重叠！' if overlap else '✅ 无重叠'}")

    section("Train 末10日 raw label（确认数据完整性）")
    for d in sorted(set(tr_dates))[-10:]:
        sub = y_tr_raw[tr_dates == d].dropna()
        print(f"  {d.date()}  n={len(sub):3d}  "
              f"mean={sub.mean():+.4f}  std={sub.std():.4f}  "
              f"[{sub.min():.3f}, {sub.max():.3f}]")

    section("Valid raw 极端值（|label|>0.3）")
    extreme = y_va_raw[y_va_raw.abs() > 0.3]
    if len(extreme):
        ed = extreme.index.get_level_values("datetime")
        print(f"  极端值: {len(extreme)} ({len(extreme)/len(y_va_raw)*100:.2f}%)")
        for d, cnt in extreme.groupby(ed).count().items():
            if cnt > 3:
                print(f"    {d.date()}  {cnt} 只")
    else:
        print("  ✅ 无|label|>0.3极端值")

    section("关键问题：Valid MSE > 1.0 的数学根因")
    import numpy as np
    y_va_arr = y_va.values
    # Random predictor MSE ≈ Var(label)
    var_label = float(np.nanvar(y_va_arr))
    print(f"  Valid label variance (全局)  : {var_label:.6f}")
    print(f"  随机预测的期望 MSE            : {var_label:.6f}")
    print(f"  若 MSE > {var_label:.4f}，说明模型预测 比随机猜测 还差")
    # Per-date variance
    va_dates_arr = y_va.index.get_level_values("datetime")
    per_date_var = y_va.groupby(va_dates_arr).var()
    print(f"  逐日 label variance: {per_date_var.mean():.6f} ± {per_date_var.std():.6f}")
    print(f"    (CSRankNorm 后每日 var 应 ≈ 1/(1 + 1/n) ≈ 0.997 for n=300)")


if __name__ == "__main__":
    main()
