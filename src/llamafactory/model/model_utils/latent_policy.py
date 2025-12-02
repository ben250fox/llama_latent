import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


class LatentPolicy(nn.Module):
    """Stable CoLaR latent policy with diagonal Gaussian head."""

    def __init__(self, feature_size: int, intermediate_size: int, deterministic: bool = False):
        super().__init__()
        self.deterministic = deterministic

        self.mean_head = nn.Sequential(
            nn.Linear(feature_size, intermediate_size),
            nn.GELU(),
            nn.Linear(intermediate_size, feature_size),
        )
        self.logstd_head = nn.Sequential(
            nn.Linear(feature_size, intermediate_size),
            nn.GELU(),
            nn.Linear(intermediate_size, feature_size),
        )

        self.logstd_min = -5.0
        self.logstd_max = 2.0

    def forward(self, hidden: torch.Tensor) -> Normal:

        # ---- 1. 修复 hidden 中可能的 NaN / Inf ----
        hidden = torch.nan_to_num(hidden, nan=0.0, posinf=1e6, neginf=-1e6)

        # ---- 2. 计算 mean 和 log_std ----
        mean = self.mean_head(hidden)
        log_std = self.logstd_head(hidden).clamp(self.logstd_min, self.logstd_max)

        # 再次保证没有 NaN
        mean = torch.nan_to_num(mean, nan=0.0, posinf=1e6, neginf=-1e6)
        log_std = torch.nan_to_num(log_std, nan=0.0, posinf=1e6, neginf=-1e6)

        # ---- 3. 更稳定的 std 计算（softplus + clamp）----
        # exp() 容易 overflow，但 softplus 不会
        std = F.softplus(log_std) + 1e-6
        std = std.clamp(min=1e-6, max=1e3)

        # ---- 4. 浮点安全性：Normal 内部最好用 float32 以避免 fp16 溢出 ----
        # mean = mean.to(dtype=torch.float32)
        # std = std.to(dtype=torch.float32)

        return Normal(mean, std)
