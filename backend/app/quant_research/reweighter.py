"""指数衰减样本 reweighter：近期数据权重高，远期数据权重低.

半衰期 halflife_months 控制衰减速度：
  - halflife=12：距截止日12个月的样本权重是最新样本的 0.5 倍
  - halflife=24：距截止日24个月的样本权重是最新样本的 0.5 倍（衰减更慢）
  - halflife=0 ：禁用，等权

用法：
    reweighter = ExponentialDecayReweighter(
        train_end="2025-05-31",
        halflife_months=12,
    )
    model.fit(dataset, reweighter=reweighter)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from qlib.model.base import Reweighter


class ExponentialDecayReweighter(Reweighter):
    """按距训练截止日的月数做指数衰减加权.

    weight(t) = exp(-λ × months_back)
    λ = ln(2) / halflife_months

    距截止日越近权重越高，所有权重归一化到 [0.1, 1.0] 区间后传给 LightGBM。
    """

    def __init__(self, train_end: str, halflife_months: int = 12) -> None:
        self.train_end = pd.Timestamp(train_end)
        self.halflife_months = halflife_months
        if halflife_months > 0:
            self._lambda = np.log(2) / halflife_months
        else:
            self._lambda = 0.0

    def reweight(self, data: pd.DataFrame) -> np.ndarray:
        """返回每个样本的权重数组，shape=(len(data),)."""
        if self._lambda == 0.0:
            return np.ones(len(data), dtype=np.float32)

        # datetime level of MultiIndex — convert to numpy to avoid Index arithmetic
        dates = pd.DatetimeIndex(data.index.get_level_values("datetime"))
        days_back = np.array((self.train_end - dates).days, dtype=np.float32)
        months_back = np.clip(days_back / 30.44, 0, None)

        weights = np.exp(-self._lambda * months_back).astype(np.float32)

        # 归一化到 [0.1, 1.0]，防止远期样本权重过低导致信息完全丢失
        w_min, w_max = float(weights.min()), float(weights.max())
        if w_max > w_min:
            weights = 0.1 + 0.9 * (weights - w_min) / (w_max - w_min)

        return weights
