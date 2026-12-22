"""DuplexTurn SDK.

Pure-CPU imports (`DuplexTurnNanoONNX`, `load_nano_onnx`, `whisper_log_mel`, `StreamingTurnDetector`,
`TwoStageTrigger`, `TurnPrediction`, `decode_vap`) never import PyTorch. GPU model symbols
(`DuplexTurnModel`, `load_model`, `DuplexTurnUltraModel`, `load_ultra_model`) are loaded lazily on first access.
"""
from .core import (
    BARGEIN_CLASSES,
    EOU_CLASSES,
    FUTURE_BINS,
    SR,
    TurnPrediction,
    TwoStageTrigger,
    decode_vap,
)
from .nano import DuplexTurnNanoONNX, NanoStreamState, causal_peak_mel_chunk, load_nano_onnx, whisper_log_mel
from .streaming import StreamingTurnDetector

__all__ = [
    "BARGEIN_CLASSES",
    "EOU_CLASSES",
    "FUTURE_BINS",
    "SR",
    "DuplexTurnNanoONNX",
    "NanoStreamState",
    "StreamingTurnDetector",
    "TurnPrediction",
    "TwoStageTrigger",
    "causal_peak_mel_chunk",
    "decode_vap",
    "load_nano_onnx",
    "whisper_log_mel",
]


def __getattr__(name: str):
    if name in ("DuplexTurnModel", "load_model"):
        try:
            from . import model as _model
        except ImportError as exc:
            raise ImportError(
                f"`duplexturn.{name}` requires PyTorch GPU dependencies. "
                "Install them with: pip install 'duplexturn[gpu]'"
            ) from exc
        return getattr(_model, name)
    if name in ("DuplexTurnUltraModel", "load_ultra_model"):
        try:
            from . import ultra as _ultra
        except ImportError as exc:
            raise ImportError(
                f"`duplexturn.{name}` requires Ultra GPU dependencies. "
                "Install them with: pip install 'duplexturn[ultra]'"
            ) from exc
        return getattr(_ultra, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
