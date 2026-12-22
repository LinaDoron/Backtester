"""
Isolated subprocess executor for LLM-generated strategy code.

The host process sends pickle {'code', 'config', 'data'} over stdin and expects a
single JSON line on stdout: {'deposit': ..., 'trades': [...]} or {'error': '...'}.

The response is strictly JSON — NEVER pickle — because unpickling output from
untrusted code would execute arbitrary code inside the host bot process.
"""
import builtins
import json
import os
import pickle
import sys
import traceback

import muscle.smc_alphabet  # noqa: F401  # Preload so strategy import hits sys.modules

ALLOWED_MODULE = "muscle.smc_alphabet"

SAFE_BUILTIN_NAMES = (
    "abs", "all", "any", "bool", "dict", "enumerate", "filter", "float", "int",
    "isinstance", "len", "list", "map", "max", "min", "print", "range", "reversed",
    "round", "set", "sorted", "str", "sum", "tuple", "zip",
    "Exception", "ValueError", "KeyError", "IndexError", "TypeError", "ZeroDivisionError",
    "True", "False", "None",
)


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0 and name == ALLOWED_MODULE:
        return builtins.__import__(name, globals, locals, fromlist, level)
    raise ImportError(f"Import forbidden: {name}")


def _jsonable(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value)


def _limit_memory() -> None:
    """Linux: enforce virtual address space cap. On Windows the host attaches a Job Object."""
    memory_mb = os.environ.get("SANDBOX_MEMORY_MB")
    if not memory_mb:
        return
    try:
        import resource
    except ImportError:
        return
    limit = int(memory_mb) * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


def main() -> None:
    _limit_memory()
    out = sys.stdout
    payload = pickle.load(sys.stdin.buffer)
    # Redirect strategy print() output to stderr so stdout stays clean JSON
    sys.stdout = sys.stderr

    try:
        safe_builtins = {name: getattr(builtins, name) for name in SAFE_BUILTIN_NAMES}
        safe_builtins["__import__"] = _safe_import
        namespace = {"__builtins__": safe_builtins, "__name__": "strategy"}
        exec(compile(payload["code"], "strategy", "exec"), namespace)
        run_strategy = namespace.get("run_strategy")
        if run_strategy is None:
            raise NameError("Strategy code does not define run_strategy()")
        deposit, trades = run_strategy(payload["data"], payload["config"])
        result = {"deposit": deposit, "trades": list(trades)}
        encoded = json.dumps(result, default=_jsonable, ensure_ascii=False, allow_nan=False)
    except MemoryError:
        mb = os.environ.get("SANDBOX_MEMORY_MB", "?")
        encoded = json.dumps(
            {"error": f"Strategy exceeded the {mb} MB memory limit and was terminated."}
        )
    except ValueError as exc:
        # Catches NaN/Infinity rejected by allow_nan=False or strategy ValueErrors
        encoded = json.dumps({"error": f"{type(exc).__name__}: {exc}"})
    except Exception:
        encoded = json.dumps({"error": traceback.format_exc()}, ensure_ascii=False)

    out.write(encoded + "\n")
    out.flush()


if __name__ == "__main__":
    main()
