#!/usr/bin/env python3
"""Evaluate Qlib DSL factor expressions via cross-regime IC metrics.

接受标准（全部必须满足）：
  1. 全期 |RankICIR| ≥ 0.1
  2. 牛市期（2019-21, 2024）|RankICIR| ≥ 0.05
  3. 熊市期（2018, 2022, 2023）|RankICIR| ≥ 0.05
  4. 牛熊 IC 方向一致
  5. 批量回测门槛：IC通过的因子暂存库，积累 ≥ _BATCH_GATE_SIZE 个后
     同时对比 combined(Alpha158 + 所有候选) vs Alpha158 基线。
     ΔSharpe > 0 则本批全部入库，否则逐个排查贡献负数的因子。

用法：
    python scripts/eval_factors.py \\
        --config runs/current/config.json \\
        --factors '["expr1", "expr2"]' \\
        --hypothesis "..." \\
        --phase original

    # 强制立即触发批量回测（不等积累）：
    python scripts/eval_factors.py ... --force-backtest-gate
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from app.quant_research.config import RunConfig
from app.quant_research.data import to_qlib_sym
from app.quant_research.factor_mining import evaluate_factors, evaluate_factors_cross_regime
from app.quant_research.factor_library import FactorLibrary, make_entry

_RUNS_DIR         = Path(__file__).parent.parent / "runs"
_FULL_THRESHOLD   = 0.1
_REGIME_THRESHOLD = 0.05
_BATCH_GATE_SIZE  = 5       # 积累多少个候选因子后才触发一次批量回测
_BASELINE_CACHE   = _RUNS_DIR / "current" / "_baseline_cache.json"  # 基线结果缓存


def _get_baseline_sharpe(config_path: str) -> tuple[float, dict]:
    """获取 Alpha158 基线 Sharpe，优先读缓存。

    缓存键 = config 中影响回测的核心字段哈希。
    当训练/验证/测试时间窗口、股票池、模型超参不变时，基线结果确定性不变，无需重跑。
    """
    cfg = json.load(open(config_path))
    # 缓存键：影响基线结果的字段
    cache_key_fields = {
        k: cfg.get(k) for k in [
            "train_start", "train_end", "valid_start", "valid_end",
            "test_start", "test_end", "topk", "n_drop", "label_expr",
            "wf_validation_months", "wf_expanding_window",
        ]
    }
    cache_key_fields["model_params"] = json.dumps(cfg.get("model_params", {}), sort_keys=True)
    cache_key_fields["universe_hash"] = hashlib.md5(
        json.dumps(sorted(cfg.get("universe_codes", [])), sort_keys=True).encode()
    ).hexdigest()[:8]
    cache_key = hashlib.md5(json.dumps(cache_key_fields, sort_keys=True).encode()).hexdigest()

    # 读缓存
    if _BASELINE_CACHE.exists():
        try:
            cached = json.loads(_BASELINE_CACHE.read_text())
            if cached.get("cache_key") == cache_key:
                print(f"  ✓ 使用缓存基线: Sharpe={cached['metrics'].get('sharpe_ratio', '?'):+.3f}  "
                      f"Ann={cached['metrics'].get('annualized_return', 0):+.2%}")
                return cached["metrics"].get("sharpe_ratio", -999.0), cached["metrics"]
        except Exception:
            pass

    # 重跑基线
    print("  运行 Alpha158 基线（首次或参数变更）...")
    _, metrics = _run_backtest_job(config_path, "alpha158", [], "baseline", "baseline")

    # 写缓存
    _BASELINE_CACHE.write_text(json.dumps(
        {"cache_key": cache_key, "metrics": metrics, "config_snapshot": cache_key_fields},
        indent=2, ensure_ascii=False
    ))
    return metrics.get("sharpe_ratio", -999.0), metrics


# ── 并行回测运行器 ────────────────────────────────────────────────────────────

def _run_backtest_job(config_path: str, factor_source: str, custom_exprs: list[str],
                      label: str, tmp_suffix: str) -> tuple[str, dict]:
    """在独立子进程中运行 pipeline，返回 (label, metrics)。"""
    cfg = json.load(open(config_path))
    cfg["factor_source"] = factor_source
    cfg["custom_factor_exprs"] = custom_exprs
    cfg["run_id"] = f"_eval_{tmp_suffix}"

    tmp_cfg = str(_RUNS_DIR / "current" / f"_eval_{tmp_suffix}_cfg.json")
    json.dump(cfg, open(tmp_cfg, "w"), indent=2, ensure_ascii=False)

    r = subprocess.run(
        [sys.executable, str(Path(__file__).parent / "run.py"), "--config", tmp_cfg],
        capture_output=True, text=True,
        cwd=str(Path(__file__).parent.parent),
    )
    # metrics 写到 runs/<run_id>/metrics.json
    metrics_path = _RUNS_DIR / f"_eval_{tmp_suffix}" / "metrics.json"
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text())
    else:
        m = {}

    # 清理临时目录
    import shutil
    tmp_run = _RUNS_DIR / f"_eval_{tmp_suffix}"
    if tmp_run.exists():
        shutil.rmtree(tmp_run, ignore_errors=True)
    Path(tmp_cfg).unlink(missing_ok=True)

    return label, m


def _run_backtest_parallel(config_path: str, exprs_map: dict[str, list[str]]) -> dict[str, dict]:
    """并行跑多个回测任务，返回 {label: metrics}。

    exprs_map: {"baseline": [], "combined_5": [expr1,...], ...}
    baseline 键（空列表）自动走缓存，不重新运行。
    """
    results: dict[str, dict] = {}
    jobs = []
    for label, exprs in exprs_map.items():
        if not exprs:  # baseline — 走缓存
            _, m = _get_baseline_sharpe(config_path)
            results[label] = m
            continue
        fs = "alpha158" if not exprs else "combined"
        suffix = label.replace(" ", "_")
        jobs.append((config_path, fs, exprs, label, suffix))

    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = {pool.submit(_run_backtest_job, *j): j[3] for j in jobs}
        for fut in as_completed(futures):
            label, m = fut.result()
            results[label] = m
            sharpe = m.get("sharpe_ratio", float("nan"))
            print(f"  [{label}] 完成  Sharpe={sharpe:+.3f}", flush=True)

    return results


# ── 批量回测门槛 ──────────────────────────────────────────────────────────────

def _run_batch_backtest_gate(
    config_path: str,
    library: FactorLibrary,
    candidate_ids: list[str],
) -> tuple[int, dict]:
    """批量验证：Alpha158 vs Alpha158 + 所有候选因子。

    策略：
      1. 并行跑基线和 combined（所有候选）
      2. 若 ΔSharpe > 0，全部入库
      3. 若 ΔSharpe ≤ 0，逐个去掉贡献最小的因子，直到剩余集合 ΔSharpe > 0 或全部淘汰
         （贪心后向消除）

    Returns: (入库数量, 对比指标 dict)
    """
    all_exprs = [library._data["factors"][fid]["expression"]
                 for fid in candidate_ids if fid in library._data["factors"]]

    if not all_exprs:
        return 0, {}

    print(f"\n{'─'*60}")
    print(f"  批量回测门槛：{len(all_exprs)} 个候选因子")
    print(f"  获取基线（缓存优先）+ 并行运行实验组...")

    # 基线走缓存，实验组并行跑
    base_s_cached, base_cached = _get_baseline_sharpe(config_path)
    res = _run_backtest_parallel(config_path, {"combined_all": all_exprs})
    res["baseline"] = base_cached

    base     = res.get("baseline", {})
    combined = res.get("combined_all", {})
    base_s   = base.get("sharpe_ratio", -999.0)
    comb_s   = combined.get("sharpe_ratio", -999.0)
    delta    = comb_s - base_s

    _print_comparison(base, combined, f"Alpha158 基线", f"combined({len(all_exprs)}因子)")

    if delta > 0:
        # 全部通过
        print(f"\n  ✅ 批量通过 ΔSharpe={delta:+.3f} — {len(all_exprs)} 个因子全部入库")
        for fid in candidate_ids:
            if fid in library._data["factors"]:
                expr = library._data["factors"][fid]["expression"]
                library.update_backtest(expr, comb_s,
                                        combined.get("annualized_return", 0),
                                        combined.get("max_drawdown", 0))
        return len(all_exprs), {"base_sharpe": base_s, "comb_sharpe": comb_s,
                                "base_ann": base.get("annualized_return", 0),
                                "comb_ann": combined.get("annualized_return", 0),
                                "base_mdd": base.get("max_drawdown", 0),
                                "comb_mdd": combined.get("max_drawdown", 0)}

    # ΔSharpe ≤ 0：贪心后向消除
    print(f"\n  ΔSharpe={delta:+.3f} ≤ 0，启动后向消除...")
    remaining_ids = list(candidate_ids)
    remaining_exprs = list(all_exprs)

    while remaining_exprs:
        best_improvement = -float("inf")
        best_idx = -1

        # 并行测试去掉每个因子后的效果
        leave_one_out_jobs: dict[str, list[str]] = {}
        for i, expr in enumerate(remaining_exprs):
            subset = [e for j, e in enumerate(remaining_exprs) if j != i]
            leave_one_out_jobs[f"loo_{i}"] = subset

        loo_results = _run_backtest_parallel(config_path, leave_one_out_jobs)

        for i, expr in enumerate(remaining_exprs):
            loo_s = loo_results.get(f"loo_{i}", {}).get("sharpe_ratio", -999.0)
            improvement = loo_s - base_s
            if improvement > best_improvement:
                best_improvement = improvement
                best_idx = i

        if best_improvement > 0:
            # 去掉 best_idx 这个因子后 Sharpe > baseline，说明这个因子有害
            bad_expr = remaining_exprs.pop(best_idx)
            bad_fid  = remaining_ids.pop(best_idx)
            library._data["factors"].pop(bad_fid, None)
            library._data["metadata"]["total_factors"] = len(library._data["factors"])
            library._save()
            print(f"  ❌ 淘汰：{bad_expr[:55]}（去掉后 ΔSharpe={best_improvement:+.3f}）")
            # 用最优子集继续检验
            if remaining_exprs:
                final_res = _run_backtest_parallel(config_path, {"baseline": [], "combined_final": remaining_exprs})
                final_s = final_res.get("combined_final", {}).get("sharpe_ratio", -999.0)
                if final_s - base_s > 0:
                    break  # 剩余集合已通过
        else:
            # 没有单个因子可以通过去掉来改善，全部淘汰
            print(f"  ❌ 全部候选因子无法产生正向增量，清空库")
            for fid in remaining_ids:
                library._data["factors"].pop(fid, None)
            library._data["metadata"]["total_factors"] = len(library._data["factors"])
            library._save()
            remaining_exprs = []
            remaining_ids = []
            break

    accepted = len(remaining_exprs)
    if accepted > 0:
        print(f"  ✅ 后向消除后 {accepted} 个因子入库")
        for fid in remaining_ids:
            if fid in library._data["factors"]:
                expr = library._data["factors"][fid]["expression"]
                library.update_backtest(expr, base_s + best_improvement,
                                        combined.get("annualized_return", 0),
                                        combined.get("max_drawdown", 0))

    return accepted, {"base_sharpe": base_s, "eliminated": len(candidate_ids) - accepted}


def _print_comparison(base: dict, comb: dict, base_label: str, comb_label: str) -> None:
    base_s = base.get("sharpe_ratio", float("nan"))
    base_a = base.get("annualized_return", float("nan"))
    base_m = base.get("max_drawdown", float("nan"))
    comb_s = comb.get("sharpe_ratio", float("nan"))
    comb_a = comb.get("annualized_return", float("nan"))
    comb_m = comb.get("max_drawdown", float("nan"))
    print(f"  {'指标':<14} {base_label:>20} {comb_label:>16} {'Δ':>8}")
    print(f"  {'─'*62}")
    print(f"  {'Sharpe':<14} {base_s:>+20.3f} {comb_s:>+16.3f} {comb_s-base_s:>+8.3f}")
    print(f"  {'年化收益':<14} {base_a:>+20.2%} {comb_a:>+16.2%} {comb_a-base_a:>+8.2%}")
    print(f"  {'最大回撤':<14} {base_m:>20.2%} {comb_m:>16.2%} {comb_m-base_m:>+8.2%}")


# ── 主入口 ────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="因子跨市场环境 IC 评估")
    parser.add_argument("--config",              required=True)
    parser.add_argument("--factors",             required=True, help="JSON 表达式数组")
    parser.add_argument("--hypothesis",          default="")
    parser.add_argument("--phase",               default="original")
    parser.add_argument("--trajectory-id",       default="")
    parser.add_argument("--out-dir",             default="runs/current")
    parser.add_argument("--no-regime-filter",    action="store_true")
    parser.add_argument("--no-backtest-gate",    action="store_true",
                        help="跳过回测门槛（IC通过后直接入库）")
    parser.add_argument("--force-backtest-gate", action="store_true",
                        help="立即触发批量回测，不等积累到 _BATCH_GATE_SIZE")
    args = parser.parse_args()

    cfg = RunConfig.from_json(args.config)
    try:
        expressions: list[str] = json.loads(args.factors)
    except json.JSONDecodeError as exc:
        print(f"ERROR: --factors 必须是合法 JSON 数组。收到: {args.factors!r}", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    instruments = [to_qlib_sym(c) for c in cfg.universe_codes] if cfg.universe_codes else []
    if not instruments:
        print("ERROR: universe_codes 为空 — 请先运行 pipeline", file=sys.stderr)
        sys.exit(1)

    regime_filter = not args.no_regime_filter
    print(f"\n评估 {len(expressions)} 个表达式（{'跨市场环境' if regime_filter else '全期'} IC）...")
    print(f"全期: {cfg.train_start} ~ {cfg.valid_end}")
    print(f"牛市期: 2019-21, 2024  |  熊市期: 2018, 2022, 2023\n")

    # ── IC 评估 ───────────────────────────────────────────────────────────────
    if regime_filter:
        results = evaluate_factors_cross_regime(
            expressions=expressions,
            instruments=instruments,
            label_expr=cfg.label_expr,
        )
    else:
        raw = evaluate_factors(
            expressions=expressions,
            instruments=instruments,
            train_start=cfg.train_start,
            valid_end=cfg.valid_end,
            label_expr=cfg.label_expr,
        )
        results = [
            {**r, "cross_regime_stable": abs(r.get("rank_icir", 0)) >= _FULL_THRESHOLD,
             "regime_consistency": "", "bull_rank_icir": 0.0, "bear_rank_icir": 0.0}
            for r in raw
        ]

    # ── 打印结果 ──────────────────────────────────────────────────────────────
    hdr = f"{'Expression':<46} {'RICIR':>7} {'Bull':>7} {'Bear':>7} {'Days':>5}  Status"
    print(hdr)
    print("─" * len(hdr))

    ic_passed: list[dict] = []
    for r in results:
        ricir  = r.get("rank_icir", 0.0)
        bull   = r.get("bull_rank_icir", 0.0)
        bear   = r.get("bear_rank_icir", 0.0)
        days   = r.get("n_days", 0)
        stable = r.get("cross_regime_stable", False)
        cons   = r.get("regime_consistency", "")

        if r.get("error"):
            status = "ERROR"
        elif regime_filter:
            if abs(ricir) >= _FULL_THRESHOLD and stable:
                status = f"IC_PASS({cons[:3].upper()})"
                ic_passed.append(r)
            elif abs(ricir) >= _FULL_THRESHOLD:
                status = "REGIME_FAIL"
            else:
                status = "REJECT"
        else:
            if abs(ricir) >= _FULL_THRESHOLD:
                status = "IC_PASS"
                ic_passed.append(r)
            else:
                status = "REJECT"

        print(f"{r.get('expression','')[:44]:<46} {ricir:>+7.3f} {bull:>+7.3f} "
              f"{bear:>+7.3f} {days:>5}  {status}")

    print(f"\nIC 通过: {len(ic_passed)}/{len(results)}"
          f"（|RankICIR|>={_FULL_THRESHOLD} + 跨市场环境稳定）")

    eval_output = {
        "config": args.config,
        "hypothesis": args.hypothesis,
        "phase": args.phase,
        "trajectory_id": args.trajectory_id,
        "regime_filter": regime_filter,
        "threshold": _FULL_THRESHOLD,
        "regime_threshold": _REGIME_THRESHOLD,
        "results": results,
        "accepted_count": 0,
    }

    eval_path = out_dir / "factor_eval.json"

    if not ic_passed:
        eval_path.write_text(json.dumps(eval_output, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Results written to: {eval_path}")
        return

    # ── 暂存入库（provisional） ───────────────────────────────────────────────
    library = FactorLibrary(_RUNS_DIR / "factor_library.json")
    newly_added: list[str] = []

    for r in ic_passed:
        fid   = hashlib.md5(r["expression"].strip().encode()).hexdigest()
        entry = make_entry(
            expression=r["expression"],
            hypothesis=args.hypothesis,
            phase=args.phase,
            metrics=r,
            trajectory_id=args.trajectory_id,
            notes=(f"regime={r.get('regime_consistency','')} "
                   f"bull={r.get('bull_rank_icir',0):+.3f} "
                   f"bear={r.get('bear_rank_icir',0):+.3f}"),
        )
        entry.bull_rank_icir      = r.get("bull_rank_icir",      0.0)
        entry.bear_rank_icir      = r.get("bear_rank_icir",      0.0)
        entry.cross_regime_stable = r.get("cross_regime_stable", False)
        entry.regime_consistency  = r.get("regime_consistency",  "")

        if library.add(entry):
            newly_added.append(fid)
            print(f"  暂存入库: {r['expression'][:55]}"
                  f"  [bull={r.get('bull_rank_icir',0):+.3f} bear={r.get('bear_rank_icir',0):+.3f}]")
        else:
            print(f"  重复因子，跳过: {r['expression'][:55]}")

    if not newly_added:
        eval_path.write_text(json.dumps(eval_output, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Results written to: {eval_path}")
        return

    print(f"\n库现有因子（含候选）: {library.total()}")

    # ── 判断是否触发批量回测门槛 ──────────────────────────────────────────────
    if args.no_backtest_gate:
        final_accepted = len(newly_added)
        print(f"  跳过回测门槛，{final_accepted} 个因子正式入库")
    elif library.total() >= _BATCH_GATE_SIZE or args.force_backtest_gate:
        print(f"\n  触发批量回测门槛（库中 {library.total()} 个候选，阈值 {_BATCH_GATE_SIZE}）")
        # 取库中所有因子（不只是本轮新增）一起验证
        all_candidate_ids = list(library._data["factors"].keys())
        final_accepted, bt_summary = _run_batch_backtest_gate(
            args.config, library, all_candidate_ids
        )
        eval_output["batch_backtest"] = bt_summary
    else:
        final_accepted = 0
        remaining = _BATCH_GATE_SIZE - library.total()
        print(f"\n  等待批量回测门槛（还需 {remaining} 个候选因子才触发，当前 {library.total()}/{_BATCH_GATE_SIZE}）")
        print(f"  候选因子已暂存入库，下次 eval 时若积累到 {_BATCH_GATE_SIZE} 个将自动触发批量验证")
        final_accepted = len(newly_added)  # provisional 视为 accepted，待后续验证

    eval_output["accepted_count"] = final_accepted
    eval_path.write_text(json.dumps(eval_output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResults written to: {eval_path}")
    print(f"Accepted: {final_accepted}/{len(ic_passed)} (IC pass + 回测门槛)")

    # ── 库摘要 ────────────────────────────────────────────────────────────────
    if library.total() > 0:
        best = library.get_best(n=5, metric="rank_icir")
        print(f"\nTop library factors (|RankICIR|):")
        for i, e in enumerate(best, 1):
            regime_info = (f" [{e.regime_consistency}  bull={e.bull_rank_icir:+.3f} "
                           f"bear={e.bear_rank_icir:+.3f}]" if e.bull_rank_icir != 0 else "")
            print(f"  {i}. {e.rank_icir:+.3f}{regime_info}  {e.expression[:50]}")


if __name__ == "__main__":
    main()
