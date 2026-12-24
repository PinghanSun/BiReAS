"""Isolated BiReAS Full candidate. No queue, job launch or output path on import."""
from functools import partial
from pathlib import Path

import bireas_search
from softcas import engine


def run_stage(backend, incumbent, data, cache, exchange, ledger, config,
              retained=(), evaluator=None, proposal_provider=None, owner="client0",
              *, report):
    """Run one Full stage inside a dedicated worker with the two changes together."""
    here = Path(__file__).resolve().parent
    if (Path(engine.__file__).resolve() != here / "softcas" / "engine.py"
            or Path(bireas_search.__file__).resolve() != here / "bireas_search.py"):
        raise RuntimeError("Isolated Full modules required")
    fitting = config.get("fitting", {})
    if (config["method"] != "softcas" or config["ablation"] != "none"
            or config.get("adaptive_gain") is not True or config["attempts"] != 16
            or config.get("compact_search")
            or config.get("proposal_protocol") != engine.NATIVE_PROPOSALS
            or fitting.get("unit") != "epochs"
            or (fitting.get("stage_epochs"), fitting.get("local_epochs"),
                fitting.get("receiving_epochs")) != (100, 8, 4)):
        raise ValueError("Expected the calibrated original Full main configuration")
    if not callable(report):
        raise TypeError("A stage event reporter is required")
    policy = bireas_search.ARMS["full"]
    # Bind the Full components locally. Parallel clients never replace engine globals.
    search = engine.JointSearch(
        ridge=bireas_search.SharedRidge,
        selector=partial(bireas_search.SearchSelector, policy=policy, report=report),
        factory=partial(bireas_search.SearchFactory, policy=policy, report=report),
    )
    report(dict(event="joint_policy", name="full_cp_undo_v1",
                client=data.D.client, stage=data.D.stage))
    return engine.run_stage(
        backend, incumbent, data, cache, exchange, ledger, config,
        retained=retained, evaluator=evaluator, proposal_provider=proposal_provider,
        owner=owner, joint_search=search,
    )
