"""Small training entry points for the CAPG and CAFE modules."""


def train_capg(*args, **kwargs):
    from .capg_trainer import train_capg as _train_capg

    return _train_capg(*args, **kwargs)


def train_cafe(*args, **kwargs):
    from .cafe_trainer import train_cafe as _train_cafe

    return _train_cafe(*args, **kwargs)


__all__ = ["train_capg", "train_cafe"]
