#!/usr/bin/env python3
"""并行年度训练协调器。

将 2021-2026 年的月度模型训练并行化：
  - 6 个子进程同时训练各自年份的月份
  - 所有进程写入同一个断点目录（文件名不冲突）
  - 全部完成后，运行一次合并回测

用法：
    python scripts/run_parallel.py --config runs/current/config.json [--max-workers N]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def _train_year(year: int, base_config_path: str, log_dir: str) -> tuple[int, int, str]:
    """在独立子进程中训练单个年份的所有月份，返回 (year, exit_code, log_path)。"""
    cfg = json.loads(Path(base_config_path).read_text())
    cfg["year_only"] = year
    cfg["backtest_only"] = False

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=f"_year{year}.json", delete=False, dir=log_dir
    ) as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
        tmp_cfg = f.name

    log_path = str(Path(log_dir) / f"train_year_{year}.log")
    env = {**os.environ, "MLFLOW_ALLOW_FILE_STORE": "true"}

    with open(log_path, "w") as lf:
        result = subprocess.run(
            [sys.executable, str(Path(__file__).parent / "run.py"), "--config", tmp_cfg],
            stdout=lf,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=str(Path(__file__).parent.parent),
        )

    Path(tmp_cfg).unlink(missing_ok=True)
    return year, result.returncode, log_path


def main() -> None:
    parser = argparse.ArgumentParser(description="并行年度训练 + 合并回测")
    parser.add_argument("--config", required=True, help="RunConfig JSON 路径")
    parser.add_argument("--max-workers", type=int, default=6, help="最大并行进程数（默认6）")
    parser.add_argument("--years", nargs="+", type=int, default=None,
                        help="指定要训练的年份（默认 2021-2026）")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    test_start_year = int(cfg.get("test_start", "2021-01-01")[:4])
    test_end_year   = int(cfg.get("test_end",   "2026-05-31")[:4])
    years = args.years or list(range(test_start_year, test_end_year + 1))

    run_id  = cfg.get("run_id", "parallel_run")
    log_dir = str(Path(__file__).parent.parent / "runs" / run_id / "parallel_logs")
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    log.info(f"并行训练: {len(years)} 个年份 {years}，最大并行数={args.max_workers}")
    log.info(f"日志目录: {log_dir}")

    # ── Phase 1a: 第一个年份顺序运行（写 Qlib binary 数据）────────────────
    t0 = time.time()
    failed = []

    first_year, rest_years = years[0], years[1:]
    log.info(f"  Phase 1a: 顺序运行年份 {first_year}（含数据准备）...")
    y1, rc1, lp1 = _train_year(first_year, args.config, log_dir)
    status1 = "✅" if rc1 == 0 else "❌"
    log.info(f"  {status1} 年份 {y1} 完成 (exit={rc1})  日志: {lp1}")
    if rc1 != 0:
        failed.append(y1)

    # ── Phase 1b: 其余年份并行训练（Qlib binary 已存在，跳过重建）────────
    if rest_years:
        log.info(f"  Phase 1b: 并行运行年份 {rest_years}（最大并行数={args.max_workers}）...")
        with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
            futures = {
                pool.submit(_train_year, year, args.config, log_dir): year
                for year in rest_years
            }
            for fut in as_completed(futures):
                year = futures[fut]
                try:
                    y, rc, log_path = fut.result()
                    status = "✅" if rc == 0 else "❌"
                    log.info(f"  {status} 年份 {y} 完成 (exit={rc})  日志: {log_path}")
                    if rc != 0:
                        failed.append(y)
                except Exception as exc:
                    log.error(f"  ❌ 年份 {year} 异常: {exc}")
                    failed.append(year)

    if failed:
        log.error(f"以下年份训练失败: {failed}，仍尝试运行回测...")

    log.info(f"所有年份训练耗时 {time.time() - t0:.1f}s")

    # ── Phase 2: 合并回测 ─────────────────────────────────────────────────
    log.info("开始合并回测（backtest_only=True）...")
    bt_cfg = json.loads(Path(args.config).read_text())
    bt_cfg["year_only"]     = 0
    bt_cfg["backtest_only"] = True

    bt_log = str(Path(log_dir) / "backtest_final.log")
    with tempfile.NamedTemporaryFile(
        mode="w", suffix="_backtest.json", delete=False, dir=log_dir
    ) as f:
        json.dump(bt_cfg, f, ensure_ascii=False, indent=2)
        bt_cfg_path = f.name

    env = {**os.environ, "MLFLOW_ALLOW_FILE_STORE": "true"}
    with open(bt_log, "w") as lf:
        r = subprocess.run(
            [sys.executable, str(Path(__file__).parent / "run.py"), "--config", bt_cfg_path],
            stdout=lf, stderr=subprocess.STDOUT, env=env,
            cwd=str(Path(__file__).parent.parent),
        )

    Path(bt_cfg_path).unlink(missing_ok=True)

    if r.returncode == 0:
        log.info(f"✅ 回测完成！日志: {bt_log}")
        # 打印最终结果
        with open(bt_log) as f:
            lines = f.readlines()
        for line in lines[-30:]:
            print(line, end="")
    else:
        log.error(f"❌ 回测失败 (exit={r.returncode})，查看日志: {bt_log}")


if __name__ == "__main__":
    main()
