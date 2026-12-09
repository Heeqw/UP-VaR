"""端到端冒烟测试（P5）：合成数据从 panel 一路跑到检验，所有输出过格式检查，第二次运行全部命中缓存。"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import yaml

from upvar.io import ROOT, load_config, read_csv

METHODS = "UP-S-log-std,UP-S-lin-std,UP-none-lin-std,DtACI-raw,DtACI-cap,SFOGD1,RM,HS250,GARCHt,ORACLE"


def _run(*args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "run_experiments.py"), *args],
                          capture_output=True, text=True, encoding="utf-8", cwd=ROOT)


def test_syn_end_to_end(tmp_path: Path):
    cfg = load_config()
    cfg["paths"] = {"panel": str(tmp_path / "panel"), "results": str(tmp_path / "results"),
                    "heldout_results": str(tmp_path / "results_heldout")}
    cfg["syn"]["T"] = 700
    cpath = tmp_path / "config.yaml"
    cpath.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")

    p = _run("--exp", "all", "--set", "syn", "--config", str(cpath), "--methods", METHODS)
    assert p.returncode == 0, p.stdout + p.stderr
    res = tmp_path / "results"
    for t in cfg["synthetic"]:
        v = read_csv(res / "var" / f"{t}.csv", "var")
        assert set(v["method"]) == set(METHODS.split(","))
        assert set(v["vol"]) == {"ewma", "garch"}                  # E1 + E6
    tests = read_csv(res / "tests" / "var_tests.csv", "var_tests")
    assert set(tests["set"]) == {"syn"} and set(tests["period"]) == {"test"}
    read_csv(res / "tests" / "dm.csv", "dm")

    again = _run("--exp", "all", "--set", "syn", "--config", str(cpath), "--methods", METHODS)
    assert again.returncode == 0 and "需要计算 0" in again.stdout, again.stdout + again.stderr

    figs = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_figures.py"), "--config", str(cpath)],
                          capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    assert figs.returncode == 0, figs.stdout + figs.stderr


def test_heldout_locked_until_released(tmp_path: Path):
    """M3 之前（heldout_released: false）留出集默认锁住；公布之后（仓库当前配置）照常运行。"""
    cfg = load_config()
    cfg["heldout_released"] = False
    cpath = tmp_path / "config_pre_m3.yaml"
    cpath.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    p = _run("--exp", "E1", "--set", "heldout", "--dry-run", "--config", str(cpath), "--results-dir", str(tmp_path / "r"))
    assert p.returncode == 0
    assert "VaR 任务 0 个" in p.stdout and "--unlock-heldout" in p.stdout

    cfg["heldout_released"] = True
    cpath.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    p = _run("--exp", "E1", "--set", "heldout", "--dry-run", "--config", str(cpath), "--results-dir", str(tmp_path / "r"))
    assert p.returncode == 0 and "VaR 任务 0 个" not in p.stdout and "--unlock-heldout" not in p.stdout
