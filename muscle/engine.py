import ast
import json
import logging
import math
import os
import pickle

from matplotlib.figure import Figure
import pandas as pd

from core.config import config
from download_data import expected_csv_paths
from muscle import sandbox
from muscle.time_theory import load_and_prep_data

logger = logging.getLogger(__name__)

TRADE_RESULTS = ("Win", "Loss", "Closed")

ALLOWED_MODULE = "muscle.smc_alphabet"
FORBIDDEN_NAMES = {
    "eval", "exec", "compile", "open", "__import__", "getattr", "setattr", "delattr",
    "globals", "locals", "vars", "dir", "input", "breakpoint", "help", "exit", "quit",
    "memoryview", "type", "object", "super", "classmethod", "staticmethod", "property",
}
FORBIDDEN_ATTRS = {
    "eval", "query", "pipe", "style", "plot", "hist", "boxplot",
    "tofile", "dump", "dumps", "save", "load", "format", "format_map",
}
FORBIDDEN_ATTR_PREFIXES = ("_", "to_", "read_")

DATA_CACHE: dict[str, pd.DataFrame] = {}


def load_data_to_cache() -> None:
    if sandbox.bwrap_path():
        logger.info("Sandbox: bubblewrap active (no network, read-only minimal filesystem).")
    elif os.name != "nt":
        logger.warning("bubblewrap not found! Install it with: sudo apt install bubblewrap")

    paths = expected_csv_paths()
    logger.info("Loading M5 market data into RAM...")
    new_cache: dict[str, pd.DataFrame] = {}
    for asset, path in paths.items():
        new_cache[asset] = load_and_prep_data(path)

    DATA_CACHE.clear()
    DATA_CACHE.update(new_cache)
    logger.info("Market data cache ready.")


def get_cache_stats() -> dict[str, str]:
    stats: dict[str, str] = {}
    for asset, df in DATA_CACHE.items():
        if df is None or df.empty:
            stats[asset] = "empty"
        else:
            start_d = df.index[0].strftime("%Y-%m-%d")
            end_d = df.index[-1].strftime("%Y-%m-%d")
            stats[asset] = f"{len(df)} candles ({start_d} .. {end_d})"
    return stats


def _is_finite_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def validate_strategy_shape(code_str: str) -> str | None:
    try:
        tree = ast.parse(code_str)
    except SyntaxError as exc:
        return f"Syntax error: {exc.msg}"

    chain_calls = 0
    loops = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
            if name == "find_smt_chain":
                chain_calls += 1
        elif isinstance(node, (ast.For, ast.While)):
            loops.append(node)

    if any(isinstance(node, ast.While) for node in loops):
        return "while loops are forbidden. Use a single for loop over find_smt_chain."
    if chain_calls > 1:
        return (
            "find_smt_chain may only be called once. "
            "Pass chained levels as a list, e.g. ['true_date', 'macro_q']."
        )
    for node in loops:
        body = node.body + getattr(node, "orelse", [])
        for child in body:
            if any(isinstance(inner, (ast.For, ast.While)) for inner in ast.walk(child)):
                return "Nested loops are forbidden."
    if len(loops) > 1:
        return "Use exactly one loop over SMT chains (no second pass over history)."
    return None


def validate_strategy_safety(code_str: str) -> str | None:
    try:
        tree = ast.parse(code_str)
    except SyntaxError as exc:
        return f"Syntax error: {exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            return "Bare imports are forbidden. Only `from muscle.smc_alphabet import *` is allowed."
        if isinstance(node, ast.ImportFrom) and (node.module != ALLOWED_MODULE or node.level):
            return (
                f"Forbidden import: {node.module}. "
                "Only `from muscle.smc_alphabet import *` is allowed."
            )
        if isinstance(node, ast.Name) and (node.id in FORBIDDEN_NAMES or node.id.startswith("__")):
            return f"Forbidden identifier: {node.id}"
        if isinstance(node, ast.Attribute):
            attr = node.attr
            if attr in FORBIDDEN_ATTRS or attr.startswith(FORBIDDEN_ATTR_PREFIXES):
                return f"Forbidden attribute: .{attr}"
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name.startswith("__"):
            return f"Forbidden definition name: {node.name}"
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await)):
            return "global, nonlocal, and async constructs are not allowed in strategy code."
    return None


def _run_in_sandbox(code_str: str, strategy_config: dict) -> tuple[float | None, list | None, str | None, str | None]:
    """Returns (final_deposit, trades, error_message, alert_message)."""
    payload = pickle.dumps({"code": code_str, "config": strategy_config, "data": DATA_CACHE})
    try:
        stdout, stderr, returncode, timed_out = sandbox.run(payload)
    except (OSError, sandbox.SandboxError) as exc:
        alert = f"Sandbox failed to launch: {exc}"
        logger.error(alert)
        return None, None, alert, alert

    if timed_out:
        return (
            None,
            None,
            f"Strategy exceeded the {sandbox.TIMEOUT_SEC}s execution timeout and was terminated.",
            None,
        )

    lines = stdout.decode("utf-8", errors="replace").strip().splitlines()
    if not lines:
        stderr_txt = stderr.decode("utf-8", errors="replace")
        if "bwrap" in stderr_txt:
            alert = f"bubblewrap is installed but failed to start:\n{stderr_txt[-400:]}"
            logger.error(alert)
            return None, None, alert, alert
        return None, None, f"Strategy process exited with code {returncode}:\n{stderr_txt[-400:]}", None

    try:
        result = json.loads(lines[-1])
    except json.JSONDecodeError:
        return None, None, "Strategy process did not return valid JSON.", None

    if not isinstance(result, dict):
        return None, None, "Strategy process returned a non-dict JSON payload.", None
    if result.get("error"):
        return None, None, str(result["error"]), None

    deposit, trades = result.get("deposit"), result.get("trades")
    if not _is_finite_number(deposit) or not isinstance(trades, list):
        return None, None, "run_strategy must return (finite_deposit, trades_list).", None

    for trade in trades:
        if (
            not isinstance(trade, dict)
            or trade.get("result") not in TRADE_RESULTS
            or not _is_finite_number(trade.get("balance_change"))
        ):
            return (
                None,
                None,
                "trades must contain only finite Win, Loss, or Closed dicts from simulate_trade_with_rm.",
                None,
            )

    return float(deposit), trades, None, None


def validate_config(strategy_config: object) -> str | None:
    if not isinstance(strategy_config, dict):
        return "config must be a dictionary."
    for key in ("deposit", "risk_pct", "tp_ratio"):
        value = strategy_config.get(key)
        if not _is_finite_number(value):
            return f"{key} must be a finite number."
    if strategy_config["risk_pct"] <= 0 or strategy_config["risk_pct"] > 0.10:
        return "risk_pct must be > 0 and <= 0.10 (10%)."
    if strategy_config["tp_ratio"] <= 0:
        return "tp_ratio must be greater than 0."
    if strategy_config["deposit"] <= 0:
        return "deposit must be greater than 0."
    return None


def _render_equity_plot(equity: list[float], plot_path: str) -> None:
    """Thread-safe equity curve rendering using Figure (no global pyplot state)."""
    fig = Figure(figsize=(10, 5), facecolor="#121212")
    ax = fig.add_subplot(111)
    ax.plot(equity, color="#00ffcc", linewidth=2)
    ax.set_title("Equity Curve", color="white", pad=20)
    ax.set_facecolor("#121212")
    ax.tick_params(colors="white")
    ax.grid(color="#333333", linestyle="--", linewidth=0.5)
    fig.savefig(plot_path, bbox_inches="tight", facecolor=fig.get_facecolor())


def run_backtest(code_str: str, strategy_config: dict) -> dict:
    validation_error = validate_config(strategy_config)
    if validation_error:
        return {"error": f"Invalid strategy config: {validation_error}"}

    if not isinstance(code_str, str):
        return {"error": "Blocked before execution:\ncode must be a string."}

    safety_error = validate_strategy_safety(code_str)
    if safety_error:
        logger.warning("Strategy code rejected (safety): %s", safety_error)
        return {"error": f"Blocked before execution:\n{safety_error}"}

    shape_error = validate_strategy_shape(code_str)
    if shape_error:
        logger.warning("Strategy code rejected (shape): %s", shape_error)
        return {"error": f"Blocked before execution:\n{shape_error}"}

    config.temp_dir.mkdir(parents=True, exist_ok=True)
    plot_path = str(config.temp_dir / "equity.png")
    log_path = str(config.temp_dir / "trades_log.csv")

    final_deposit, trades, run_error, sandbox_alert = _run_in_sandbox(code_str, strategy_config)
    if run_error:
        logger.warning("Strategy failed in sandbox:\n%s", run_error)
        payload = {"error": f"Python execution error:\n{run_error[-400:]}"}
        if sandbox_alert:
            payload["sandbox_alert"] = sandbox_alert
        return payload

    if not trades:
        return {"error": "No trades found. Try relaxing the entry conditions."}

    trades_df = pd.DataFrame(trades)
    trades_df.to_csv(log_path, index=False)

    wins = [t for t in trades if t["result"] == "Win"]
    losses = [t for t in trades if t["result"] == "Loss"]
    closed = [t for t in trades if t["result"] == "Closed"]

    winrate = len(wins) / len(trades) * 100
    total_pnl = final_deposit - strategy_config["deposit"]

    equity = [float(strategy_config["deposit"])]
    current_eq = float(strategy_config["deposit"])
    for t in trades:
        current_eq += float(t["balance_change"])
        equity.append(current_eq)

    peak = equity[0]
    mdd = 0.0
    for val in equity:
        if val > peak:
            peak = val
        dd = (peak - val) / peak if peak > 0 else 0.0
        if dd > mdd:
            mdd = dd

    _render_equity_plot(equity, plot_path)

    return {
        "error": None,
        "total_trades": len(trades),
        "wins": len(wins),
        "losses": len(losses),
        "closed": len(closed),
        "winrate": winrate,
        "final_deposit": final_deposit,
        "total_pnl": total_pnl,
        "mdd": mdd * 100,
        "plot_path": plot_path,
        "log_path": log_path,
    }
