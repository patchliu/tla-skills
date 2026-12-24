"""Save text stages only from one Triton CompiledKernel, without launching it."""

from pathlib import Path


def save_ir(kernel, directory):
    """Use a new directory per specialization. Never serialize arbitrary asm entries."""
    asm = kernel.asm
    stages = {}
    for name in ("ttir", "ttadapter"):
        text = asm.get(name)
        if isinstance(text, bytes):
            text = text.decode("utf-8")
        if isinstance(text, str) and text.strip():
            stages[name] = text
    if not stages:
        raise ValueError(f"No text TTIR or TTAdapter in asm. Available keys: {sorted(asm)}")
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    for name, text in stages.items():
        (root / f"{name}.mlir").write_text(text, encoding="utf-8")
    return list(stages)
