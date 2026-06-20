"""
Run the whole offline pipeline end-to-end:
  01 fetch  →  02 segment  →  03 gloss  →  04 signbank  →  05 build_timeline

Produces extension/timeline.json, which the Chrome overlay plays back.

  .venv\\Scripts\\python.exe offline\\run_all.py            # normal (keeps gloss edits)
  .venv\\Scripts\\python.exe offline\\run_all.py --regloss  # force re-run the LLM gloss
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402  (also sets BLAS thread caps on import)


def _run(modname, **kw):
    print(f"\n{'='*70}\n▶ {modname}\n{'='*70}")
    mod = importlib.import_module(modname)
    # dispatch to each stage's entry function
    {
        "01_fetch": lambda: mod.fetch(),
        "02_segment": lambda: mod.segment(),
        "03_gloss": lambda: mod.gloss(force=kw.get("regloss", False)),
        "04_signbank": lambda: mod.build(),
        "05_build_timeline": lambda: mod.build(),
    }[modname]()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regloss", action="store_true",
                    help="force the LLM gloss step to re-run (discards hand edits)")
    args = ap.parse_args()
    config.utf8_stdout()

    for stage in ("01_fetch", "02_segment", "03_gloss", "04_signbank", "05_build_timeline"):
        _run(stage, regloss=args.regloss)

    print(f"\n{'='*70}\n✓ DONE — extension/timeline.json is ready.")
    print("  Load extension/ in chrome://extensions (Developer mode) and open")
    print(f"  https://www.youtube.com/watch?v={config.VIDEO_ID}")


if __name__ == "__main__":
    main()
