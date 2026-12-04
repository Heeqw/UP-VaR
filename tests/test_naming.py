"""方法命名约定的测试（P5）。"""
from __future__ import annotations

import pytest

from upvar.naming import lr_name, methods_for, parse_method


def test_up_names():
    s = parse_method("UP-S-log-std")
    assert (s.family, s.base, s.correction, s.domain, s.score) == ("online", "UP", "S", "log", "std")
    assert parse_method("UP-none-lin-ret").correction == "none"


@pytest.mark.parametrize("name, family, base", [
    ("KT", "online", "KT"), ("KT-S-log", "online", "KT"), ("SFOGD0.1", "online", "SFOGD"),
    ("ACI0.001", "online", "ACI"), ("DtACI-raw", "online", "DtACI"), ("DtACI-cap", "online", "DtACI"),
    ("HS250", "baseline", "HS"), ("RM", "baseline", "RM"), ("GARCHt", "baseline", "GARCHt"),
    ("ORACLE", "oracle", "ORACLE"),
])
def test_other_names(name, family, base):
    s = parse_method(name)
    assert (s.family, s.base) == (family, base)


@pytest.mark.parametrize("bad", ["UP-S-log", "UP-K-lin-std", "SFOGD", "DtACI", "up-S-log-std", ""])
def test_bad_names(bad):
    with pytest.raises(ValueError):
        parse_method(bad)


def test_config_method_groups(cfg):
    every = methods_for(list(cfg["methods"]), cfg)
    assert "UP-S-log-std" in every and len(every) == len(set(every))
    assert cfg["methods"]["sfogd"] == [lr_name("SFOGD", x) for x in cfg["online"]["sfogd_lrs"]]
    assert cfg["methods"]["aci"] == [lr_name("ACI", x) for x in cfg["online"]["aci_lrs"]]
    for e, spec in cfg["experiments"].items():
        methods_for(spec["groups"], cfg)
        for p in spec["periods"]:
            assert p == "test" or p in cfg["periods"], f"{e} 引用了未定义的区间 {p}"
