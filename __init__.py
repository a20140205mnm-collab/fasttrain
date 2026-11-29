"""fasttrain: Unsloth와 함께 쓰는 학습 처리량 튜너.

반드시 다른 라이브러리(transformers, trl, peft)보다 먼저 import 할 것.
Unsloth 패치가 먼저 적용되어야 하기 때문에 여기서 가장 먼저 import 한다.
"""
try:
    import unsloth  # noqa: F401
except Exception:
    pass

from .core import Cfg, train, tune, profile_data, hw  # noqa: E402

__all__ = ["Cfg", "train", "tune", "profile_data", "hw"]
__version__ = "0.1.0"
