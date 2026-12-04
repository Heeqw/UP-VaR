"""UP-VaR：在 Basel 99% 水平上免调参的在线共形 VaR。

模块归属见 README.md；接口签名冻结在 tests/test_interfaces.py。
"""
__version__ = "0.1.0"


def utf8_console() -> None:
    """让 Windows 控制台（默认 cp1252/gbk）也能打印中文。各脚本入口调用一次。"""
    import sys
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
