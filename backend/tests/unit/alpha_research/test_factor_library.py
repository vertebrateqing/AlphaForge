"""Tests for FactorLibrary — persistence, deduplication, filtering."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from app.alpha_research.factor_library import FactorLibrary, FactorRecord
from app.research.factor_store import FactorStore


def _make_record(
    name: str = "momentum_20d",
    expression: str = "close/close.shift(20)-1",
    rank_ic: float = 0.04,
    ic_ir: float = 0.3,
    category: str = "llm_generated",
) -> FactorRecord:
    fid = hashlib.md5((name + expression).encode()).hexdigest()
    return FactorRecord(
        factor_id=fid,
        name=name,
        expression=expression,
        code=f"def compute(bars):\n    return bars['close'].pct_change(20)",
        description="A momentum factor",
        hypothesis="Momentum predicts returns",
        category=category,
        trajectory_id="traj_001",
        parent_ids=[],
        evolution_phase="original",
        round_idx=0,
        rank_ic=rank_ic,
        ic_ir=ic_ir,
        backtest_sharpe=1.2,
        backtest_mdd=-0.15,
        n_eval_dates=120,
        quality_passed=True,
        quality_severity="none",
        created_at="2026-01-01T00:00:00",
        updated_at="2026-01-01T00:00:00",
    )


class TestFactorLibraryAddGet:
    def test_add_and_get(self, tmp_path: Path) -> None:
        lib = FactorLibrary(tmp_path / "factors.json")
        rec = _make_record()
        fid = lib.add(rec)
        assert fid == rec.factor_id
        retrieved = lib.get(fid)
        assert retrieved is not None
        assert retrieved.name == rec.name

    def test_get_nonexistent_returns_none(self, tmp_path: Path) -> None:
        lib = FactorLibrary(tmp_path / "factors.json")
        assert lib.get("nonexistent_id") is None

    def test_deduplication_upserts_not_duplicates(self, tmp_path: Path) -> None:
        lib = FactorLibrary(tmp_path / "factors.json")
        rec = _make_record(rank_ic=0.04)
        lib.add(rec)

        # Same name + expression → same factor_id → should update
        updated = _make_record(rank_ic=0.08)
        assert updated.factor_id == rec.factor_id  # confirm same MD5

        lib.add(updated)
        all_recs = lib.list()
        # Should still have exactly 1 entry
        assert len(all_recs) == 1
        assert all_recs[0].rank_ic == 0.08

    def test_different_factors_both_stored(self, tmp_path: Path) -> None:
        lib = FactorLibrary(tmp_path / "factors.json")
        lib.add(_make_record(name="factor_a", expression="close.pct_change()"))
        lib.add(_make_record(name="factor_b", expression="volume.rolling(5).mean()"))
        assert len(lib.list()) == 2


class TestFactorLibraryList:
    def setup_method(self) -> None:
        pass

    def test_list_all(self, tmp_path: Path) -> None:
        lib = FactorLibrary(tmp_path / "factors.json")
        for i in range(5):
            lib.add(_make_record(
                name=f"factor_{i}",
                expression=f"close.shift({i})",
                rank_ic=0.01 * (i + 1),
            ))
        assert len(lib.list()) == 5

    def test_list_filter_by_category(self, tmp_path: Path) -> None:
        lib = FactorLibrary(tmp_path / "factors.json")
        lib.add(_make_record(name="f1", expression="e1", category="llm_generated"))
        lib.add(_make_record(name="f2", expression="e2", category="builtin"))
        lib.add(_make_record(name="f3", expression="e3", category="builtin"))

        builtin = lib.list(category="builtin")
        assert len(builtin) == 2

        llm = lib.list(category="llm_generated")
        assert len(llm) == 1

    def test_list_filter_by_min_rank_ic(self, tmp_path: Path) -> None:
        lib = FactorLibrary(tmp_path / "factors.json")
        lib.add(_make_record(name="f1", expression="e1", rank_ic=0.01))
        lib.add(_make_record(name="f2", expression="e2", rank_ic=0.05))
        lib.add(_make_record(name="f3", expression="e3", rank_ic=0.10))

        passing = lib.list(min_rank_ic=0.04)
        assert len(passing) == 2

    def test_list_sort_by_rank_ic(self, tmp_path: Path) -> None:
        lib = FactorLibrary(tmp_path / "factors.json")
        lib.add(_make_record(name="f1", expression="e1", rank_ic=0.01))
        lib.add(_make_record(name="f2", expression="e2", rank_ic=0.10))
        lib.add(_make_record(name="f3", expression="e3", rank_ic=0.05))

        sorted_list = lib.list(sort_by="rank_ic")
        ics = [r.rank_ic for r in sorted_list]
        assert ics == sorted(ics, reverse=True)

    def test_list_limit(self, tmp_path: Path) -> None:
        lib = FactorLibrary(tmp_path / "factors.json")
        for i in range(10):
            lib.add(_make_record(name=f"f{i}", expression=f"e{i}"))
        assert len(lib.list(limit=3)) == 3


class TestFactorLibraryTopN:
    def test_top_n_by_rank_ic(self, tmp_path: Path) -> None:
        lib = FactorLibrary(tmp_path / "factors.json")
        for i in range(5):
            lib.add(_make_record(name=f"f{i}", expression=f"e{i}", rank_ic=0.01 * (i + 1)))
        top3 = lib.top_n(3, metric="rank_ic")
        assert len(top3) == 3
        # Should be top 3 by rank_ic
        assert top3[0].rank_ic >= top3[1].rank_ic >= top3[2].rank_ic

    def test_top_n_by_ic_ir(self, tmp_path: Path) -> None:
        lib = FactorLibrary(tmp_path / "factors.json")
        lib.add(_make_record(name="f1", expression="e1", rank_ic=0.01, ic_ir=0.5))
        lib.add(_make_record(name="f2", expression="e2", rank_ic=0.05, ic_ir=0.1))
        top1 = lib.top_n(1, metric="ic_ir")
        assert top1[0].ic_ir == 0.5

    def test_top_n_fewer_than_n(self, tmp_path: Path) -> None:
        lib = FactorLibrary(tmp_path / "factors.json")
        lib.add(_make_record())
        top5 = lib.top_n(5)
        assert len(top5) == 1


class TestFactorLibraryPersistence:
    def test_save_and_reload(self, tmp_path: Path) -> None:
        path = tmp_path / "factors.json"
        lib = FactorLibrary(path)
        rec = _make_record()
        lib.add(rec)
        lib.save()

        # Reload from disk
        lib2 = FactorLibrary(path)
        retrieved = lib2.get(rec.factor_id)
        assert retrieved is not None
        assert retrieved.name == rec.name
        assert retrieved.rank_ic == rec.rank_ic

    def test_auto_save_on_add(self, tmp_path: Path) -> None:
        path = tmp_path / "factors.json"
        lib = FactorLibrary(path)
        lib.add(_make_record())
        # File should exist after add
        assert path.exists()

    def test_load_missing_file_is_empty(self, tmp_path: Path) -> None:
        lib = FactorLibrary(tmp_path / "nonexistent.json")
        assert lib.list() == []

    def test_json_version_field(self, tmp_path: Path) -> None:
        import json
        path = tmp_path / "factors.json"
        lib = FactorLibrary(path)
        lib.add(_make_record())
        lib.save()
        data = json.loads(path.read_text())
        assert "version" in data
        assert "factors" in data


class TestFactorLibraryToFactorStore:
    def test_to_factor_store_registers_passing(self, tmp_path: Path) -> None:
        lib = FactorLibrary(tmp_path / "factors.json")
        # Add factors with different rank_ic
        lib.add(_make_record(name="f_good", expression="e_good", rank_ic=0.05))
        lib.add(_make_record(name="f_bad", expression="e_bad", rank_ic=0.005))

        store = FactorStore(db=None)
        initial_count = len(store.list_factors())
        count = lib.to_factor_store(store, min_rank_ic=0.02)
        assert count == 1
        assert len(store.list_factors()) == initial_count + 1

    def test_to_factor_store_returns_count(self, tmp_path: Path) -> None:
        lib = FactorLibrary(tmp_path / "factors.json")
        for i in range(3):
            lib.add(_make_record(
                name=f"f{i}",
                expression=f"e{i}",
                rank_ic=0.05,
            ))
        store = FactorStore(db=None)
        count = lib.to_factor_store(store, min_rank_ic=0.01)
        assert count == 3
