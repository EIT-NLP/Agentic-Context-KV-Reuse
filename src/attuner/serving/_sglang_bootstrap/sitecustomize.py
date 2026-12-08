"""Zero-fork bootstrap enabling AttunerPICRadixCache inside spawned SGLang workers.

Only activates when ``ATTUNER_SGLANG_PIC_ENABLE=1`` is set in the environment.
"""
import os

if os.environ.get("ATTUNER_SGLANG_PIC_ENABLE") == "1":
    try:
        from attuner.serving.sglang_pic_adapter import install_sglang_pic_hook

        install_sglang_pic_hook()
    except Exception as exc:  # pragma: no cover - defensive worker diagnostic
        import sys

        print(f"[attuner.sglang_bootstrap] Failed to install SGLang PIC hook: {exc}", file=sys.stderr, flush=True)
