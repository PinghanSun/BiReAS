"""Detector adaptations of the four comparison methods."""

from .dpfl import DPFL
from .dcfcl import DCFCL
from .demodcl import DeModCL
from .pfeddil import PFedDIL

METHODS = {"DPFL": DPFL, "DCFCL": DCFCL, "DeModCL": DeModCL, "pFedDIL": PFedDIL}


def create(name, models, **options):
    if name not in METHODS:
        raise ValueError(f"Unknown baseline {name!r}. Available methods: {list(METHODS)}")
    return METHODS[name](models, **options)
