"""Only acknowledged, distinct deployments can be proposed across stages."""

LIMIT = 8


def release_window(previous, audit, deployed, *, remote=False, limit=LIMIT):
    """Return confirmed releases, newest first. Only the audit can confirm a release."""
    if type(limit) is not int or not 1 <= limit <= LIMIT:
        raise ValueError("Retain between one and eight releases")
    if audit.get("deployed") != deployed.hash:
        raise ValueError("Deployment and audit disagree")
    if not audit.get("released"):
        if deployed.hash != audit.get("incumbent"):
            raise ValueError("Failed audit must keep the incumbent")
        return list(previous[:limit])
    if deployed.hash != audit.get("locked") or deployed.hash == audit.get("incumbent"):
        raise ValueError("Release requires a newly activated locked candidate")
    if remote:
        activation = audit.get("activation") or {}
        if activation.get("candidate") != deployed.hash or not activation.get(
            "receipt"
        ):
            raise ValueError("Missing activation acknowledgement")
    return [deployed, *(s for s in previous if s.hash != deployed.hash)][:limit]


def available_releases(window, cache):
    """Skip releases with missing dependencies without extending the history window."""
    return [s for s in window if all(k in cache for k in s.C)]


def restore_releases(store, hashes, incumbent, limit=LIMIT):
    if (
        type(limit) is not int
        or not 1 <= limit <= LIMIT
        or len(hashes) > limit
        or len(set(hashes)) != len(hashes)
        or (hashes and hashes[0] != incumbent.hash)
    ):
        raise ValueError("Invalid release history")
    # Load every checkpoint before pinning the history so a failed restore leaves no partial window.
    window = [store.load(key) for key in hashes]
    store.pin("released", window)
    return window
