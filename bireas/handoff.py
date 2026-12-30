"""Adjust a new peer only. The local branch and existing logits stay intact."""
import math
from dataclasses import replace

NEW_PEER_LOGIT = -math.log(4.0)


def initialize_add(parent, child, edit):
    """Apply the prior before model assembly so state and parameter agree."""
    peer = edit.add
    if (edit.kind != "add" or not peer or edit.remove or peer in parent.C
            or child.C != tuple(sorted((*parent.C, peer)))
            or child.phi != parent.phi or child.z != parent.z or child.h != parent.h):
        raise ValueError("Expected exactly one new peer and unchanged local state")
    logits = dict(child.beta)
    if logits.pop(peer, None) != 0.0 or logits != dict(parent.beta):
        raise ValueError("Existing logits must be inherited and the new logit must start at zero")
    logits[peer] = NEW_PEER_LOGIT
    return replace(child, beta=tuple((key, logits[key]) for key in child.C))
