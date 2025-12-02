# Optional CoLaR policy module export (defined when integrated)
try:
    from .latent_policy import LatentPolicy  # type: ignore  # noqa: F401
except Exception:
    pass


