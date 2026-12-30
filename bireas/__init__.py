"""BiReAS for continual object detection."""

__all__ = ["run_stage"]


def __getattr__(name):
    if name == "run_stage":
        from .joint import run_stage
        return run_stage
    raise AttributeError(name)
