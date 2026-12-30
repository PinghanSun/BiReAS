"""Cross-family handoff rules and per-stage consistency checks."""
from dataclasses import dataclass, replace
from .decision_audit import replay_choice


@dataclass(frozen=True)
class Handoff:
    name: str
    source: str
    target: str

    def transition(self):
        return {"source": self.source, "target": self.target}


DIRECTIONS = {
    "config_to_peer": Handoff("ConfigToPeer", "configuration", "collaboration"),
    "peer_to_config": Handoff("PeerToConfig", "collaboration", "configuration"),
}


def allows_handoff(policy, target):
    """Return whether the target family can reuse a state from the other family."""
    direction = DIRECTIONS.get(policy)
    return policy != "no_handoff" and (direction is None or target == direction.target)


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def reset_mixing(parent, child, kind):
    """Reset inherited mixing logits in the child and leave the parent unchanged."""
    _check(kind in {"fresh", "refine", "add", "remove", "replace"}, "invalid reset action")
    prior = dict(parent.beta)
    before = dict(child.beta)
    _check(set(before) == set(child.C) and set(prior) == set(parent.C), "incomplete membership")
    _check(all(v == prior.get(k, 0.) for k, v in child.beta), "unexpected pre-reset logit")
    inherited = sorted(set(before).intersection(prior))
    changed = [k for k in inherited if prior[k] != 0.]
    revised = replace(child, beta=tuple((k, 0.) for k, _ in child.beta)) if changed else child
    return revised, dict(inherited=inherited, changed=changed, member_count=len(before))


def verify_mixing(model, child):
    params = {k: v for port in model.ports.values() for k, v in port.beta.items()}
    _check(set(params) == set(child.C), "incorrect assembled membership")
    _check(all(v.requires_grad and v.detach().item() == 0 for v in params.values()),
           "reset mixing parameters must start at zero and stay trainable")


def audit_policy(actions, policy):
    stats = dict(policy=policy, priority=0, full_vs_no_gap=0, full_vs_no_gain=0,
                 config_to_peer=0, peer_to_config=0, peer_to_config_nonempty=0,
                 edits_with_inherited_logits=0, effective_reset_actions=0,
                 effective_reset_values=0, import_count=0)
    for index, action in enumerate(actions, 1):
        _check(action["attempt"] == index and action["status"] == "complete", "incomplete attempt")
        _check(action["no_gap"] == (policy == "no_gap"), "gap flag mismatch")
        if policy != "guarded_gain":
            _check(action["no_gain"] == (policy == "no_gain"), "gain flag mismatch")
        if action["decision"] == "priority":
            pool, constants = action["candidate_pool"], action["priority_constants"]
            expected = replay_choice(pool, constants, no_gap=action["no_gap"], no_gain=action["no_gain"])
            _check(expected == action["proposal"], "recorded decision does not replay")
            full = replay_choice(pool, constants)
            stats["priority"] += 1
            stats["full_vs_no_gap"] += int(full != replay_choice(pool, constants, no_gap=True))
            stats["full_vs_no_gain"] += int(full != replay_choice(pool, constants, no_gain=True))
        imported = action["kind"] == "import"
        stats["import_count"] += int(imported)
        if imported:
            _check(action["child"] == action["imported_checkpoint"], "altered Import")
        cross = (not imported and action["parent_from_stage_revision"]
                 and action["parent_family"] not in ("incumbent", action["child_family"]))
        _check(cross == action["cross_family_parent"], "transition label mismatch")
        if cross:
            source = action["parent_family"]
            target = action["child_family"]
            _check({source, target} == {"configuration", "collaboration"}
                   and allows_handoff(policy, target), "forbidden direction")
            if source == "configuration":
                stats["config_to_peer"] += 1
            else:
                stats["peer_to_config"] += 1
                stats["peer_to_config_nonempty"] += int(bool(action["packages"]))
        trace = action.get("logit_reset")
        if policy != "logit_reset" or imported:
            _check(trace is None, "unexpected reset")
            continue
        _check(trace is not None and trace["member_count"] == len(action["packages"]), "reset evidence")
        retained = set(action["packages"]) - {action["add"]}
        _check(retained == set(trace["inherited"]) and set(trace["changed"]) <= retained,
               "reset on wrong versions")
        stats["edits_with_inherited_logits"] += int(bool(retained))
        stats["effective_reset_actions"] += int(bool(trace["changed"]))
        stats["effective_reset_values"] += len(trace["changed"])
    return stats
