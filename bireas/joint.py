"""BiReAS search for one client at one stage."""
from functools import partial
from pathlib import Path

from . import search as bireas_search
from . import engine


def run_stage(backend, incumbent, data, cache, exchange, ledger, config,
              retained=(), evaluator=None, proposal_provider=None, owner="client0",
              *, report):
    """Run a client stage with the full policy or the selected ablation."""
    here = Path(__file__).resolve().parent
    if (Path(engine.__file__).resolve() != here / "engine.py"
            or Path(bireas_search.__file__).resolve() != here / "search.py"):
        raise RuntimeError("Use the BiReAS modules packaged with this entry point")
    fitting = config.get("fitting", {})
    if (config["method"] != "bireas" or config["ablation"] not in bireas_search.JOINT_ABLATIONS
            or config.get("adaptive_gain") is not True
            or config.get("compact_search")
            or config.get("proposal_protocol") != engine.NATIVE_PROPOSALS
            or fitting.get("unit") != "epochs"
            or not bireas_search.joint_budget(config)):
        raise ValueError("Expected the BiReAS main configuration with gain calibration")
    if not callable(report):
        raise TypeError("A stage event reporter is required")
    policy = bireas_search.ARMS["full"]
    # Keep the search policy local to this client and stage.
    search = engine.JointSearch(
        ridge=bireas_search.SharedRidge,
        selector=partial(bireas_search.SearchSelector, policy=policy, report=report),
        factory=partial(bireas_search.SearchFactory, policy=policy, report=report),
    )
    report(dict(event="joint_policy", name="full_cp_weighted_v2", ablation=config["ablation"],
                attempts=config["attempts"], example=config.get("example_profile", False),
                client=data.D.client, stage=data.D.stage))
    return engine.run_stage(
        backend, incumbent, data, cache, exchange, ledger, config,
        retained=retained, evaluator=evaluator, proposal_provider=proposal_provider,
        owner=owner, joint_search=search,
    )
