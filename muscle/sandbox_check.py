"""
Sandbox self-check: python -m muscle.sandbox_check
Run from the repository root using the same Python environment as the bot.
"""
import os
import sys
import time

from muscle import engine, sandbox

LEAK_SCRIPT = (
    "import os, socket\n"
    "env_path = os.path.join({root!r}, '.env')\n"
    "try:\n"
    "    open(env_path).read(); print('ENV:VISIBLE')\n"
    "except OSError:\n"
    "    print('ENV:HIDDEN')\n"
    "try:\n"
    "    socket.create_connection(('1.1.1.1', 53), timeout=3); print('NET:OPEN')\n"
    "except OSError:\n"
    "    print('NET:CLOSED')\n"
)


def _line(ok: bool, text: str) -> None:
    print(f"  [{'OK' if ok else 'FAIL'}] {text}")


def main() -> None:
    print(f"Platform: {sys.platform}, Python: {sys.executable}")
    bwrap = sandbox.bwrap_path()
    if bwrap:
        print(f"bubblewrap: {bwrap}")
    elif os.name == "nt":
        print("bubblewrap: unavailable (Windows) — files/network rely on AST & builtin guards")
    else:
        print("bubblewrap: NOT FOUND — install with: sudo apt install bubblewrap")

    engine.load_data_to_cache()
    strategy_config = {"deposit": 5000, "risk_pct": 0.01, "tp_ratio": 3.0}

    print("\n1. Reference strategy execution")
    from brain.prompts import SYSTEM_PROMPT

    sample = SYSTEM_PROMPT.split("```python\n")[1].split("```")[0]
    t0 = time.time()
    _, trades, err, _ = engine._run_in_sandbox(sample, strategy_config)
    _line(
        err is None,
        f"completed in {time.time() - t0:.1f}s, trades: {len(trades or [])}"
        + (f"\n{err}" if err else ""),
    )

    print("\n2. Memory limit enforcement")
    hog = "def run_strategy(d, c):\n    x = [list(range(10 ** 6)) for i in range(200)]\n    return 0, []"
    _, _, err, _ = engine._run_in_sandbox(hog, strategy_config)
    _line(
        bool(err) and "memory" in err.lower(),
        err or "strategy allocated memory without hitting the limit",
    )

    print("\n3. Filesystem & network isolation (bypasses AST validator directly)")
    if not bwrap:
        print("  skipped: OS isolation layer requires bubblewrap on Linux")
    else:
        script = LEAK_SCRIPT.format(root=sandbox.PROJECT_ROOT)
        out, err_bytes, _, _ = sandbox.run(b"", cmd=[sys.executable, "-c", script])
        text = out.decode("utf-8", errors="replace")
        if not text.strip():
            _line(False, "bubblewrap failed to start:\n" + err_bytes.decode("utf-8", errors="replace")[-400:])
        else:
            _line("ENV:HIDDEN" in text, ".env is hidden" if "ENV:HIDDEN" in text else ".env IS VISIBLE")
            _line("NET:CLOSED" in text, "network is blocked" if "NET:CLOSED" in text else "network IS OPEN")


if __name__ == "__main__":
    main()
