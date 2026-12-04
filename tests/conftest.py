"""全组共用的 pytest fixture（P5）。

    cfg         —— 仓库根目录的 config.yaml
    syn_panel   —— 小号合成 panel（T=700，SYN-garch 格式），供各模块在合成数据上自查
"""
from __future__ import annotations

import pytest

from upvar.io import load_config


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def syn_panel(cfg):
    from upvar.io import canonicalize, validate
    from upvar.synthetic import garch_t_panel
    p = garch_t_panel(T=700, seed=cfg["seed"])
    validate(p, "panel_syn", test_start=cfg["test_start"])
    return canonicalize(p, "panel_syn")
