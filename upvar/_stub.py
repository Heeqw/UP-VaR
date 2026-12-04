"""占位实现的登记处（P5）。

骨架里每个“还没真正实现”的函数/类都挂着 ``@stub("Px")``：

* 被调用时发出一次 ``StubWarning``，提醒结果来自占位实现；
* ``python -m upvar.stubs`` 按负责人列出还剩哪些占位；
* ``run_experiments.py`` 会把本次用到的占位写进日志。

**实现完自己的函数后，把装饰器删掉即可。** 不要改函数签名（见 tests/test_interfaces.py）。
"""
from __future__ import annotations

import functools
import inspect
import warnings

__all__ = ["stub", "StubWarning", "registered", "called", "reset_called"]


class StubWarning(UserWarning):
    """调用了占位实现。"""


_REGISTRY: dict[str, str] = {}   # "module.qualname" -> owner
_CALLED: set[str] = set()


def _key(obj) -> str:
    return f"{obj.__module__}.{obj.__qualname__}"


def _mark(key: str) -> None:
    if key not in _CALLED:
        _CALLED.add(key)
        warnings.warn(f"{key} 仍是占位实现（负责人 {_REGISTRY[key]}），结果不可用于论文",
                      StubWarning, stacklevel=3)


def stub(owner: str):
    """把函数或类标记为占位实现。owner 取 'P1'…'P5'。"""
    def deco(obj):
        key = _key(obj)
        _REGISTRY[key] = owner
        if inspect.isclass(obj):
            orig_init = obj.__init__

            @functools.wraps(orig_init)
            def __init__(self, *a, **kw):
                _mark(key)
                orig_init(self, *a, **kw)
            obj.__init__ = __init__
            obj.__is_stub__ = True
            return obj

        @functools.wraps(obj)
        def wrapper(*a, **kw):
            _mark(key)
            return obj(*a, **kw)
        wrapper.__is_stub__ = True
        return wrapper
    return deco


def registered() -> dict[str, str]:
    """当前已导入模块中仍是占位的对象 → 负责人。"""
    return dict(_REGISTRY)


def called() -> list[str]:
    """本进程里实际被调用过的占位对象。"""
    return sorted(_CALLED)


def reset_called() -> None:
    _CALLED.clear()
