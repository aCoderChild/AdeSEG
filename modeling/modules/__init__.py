"""Public module APIs with detector code loaded only when requested."""


def __getattr__(name):
    if name in {"FGPI", "FGPIConfig"}:
        from modeling.modules.fgpi import FGPI, FGPIConfig

        return {"FGPI": FGPI, "FGPIConfig": FGPIConfig}[name]
    if name in {"CAPG", "CAPGConfig"}:
        from modeling.modules.CAPG import CAPG, CAPGConfig

        return {"CAPG": CAPG, "CAPGConfig": CAPGConfig}[name]
    if name == "LeanCMSAReader":
        from modeling.modules.CAFE import LeanCMSAReader

        return LeanCMSAReader
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["FGPI", "FGPIConfig", "CAPG", "CAPGConfig", "LeanCMSAReader"]
