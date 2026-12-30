"""BiReAS search policies for one client stage per worker."""
from dataclasses import asdict, dataclass
import json
from types import SimpleNamespace

from bireas.ablations import allows_handoff
from bireas.actions import NATIVE_PROPOSALS
from bireas.adaptive import OnlineScale
from bireas.config import ABLATIONS as JOINT_ABLATIONS
from bireas.controller import Ridge, Selector
from bireas.proposals import ProposalFactory


@dataclass(frozen=True)
class Policy:
    calibration: bool = True
    reuse: bool = True
    stop: bool = True
    tiers: bool = True
    minimum: int = 8
    patience: int = 4
    headroom: float = .001
    probe_attempts: int = 4
    probe_epochs: int = 4


ARMS = {'full': Policy(), 'without_calibration': Policy(calibration=False),
        'without_reuse_policy': Policy(reuse=False), 'without_stop': Policy(stop=False),
        'without_tiers': Policy(tiers=False)}


def best_scored(archive):
    # The archive key is the state hash. It breaks utility ties without
    # serializing the model tensors again.
    key = min(archive.items, key=lambda k: (-archive.items[k].utility, k))
    return archive.items[key]


class SharedRidge(Ridge):
    """Cache predictions by feature vector until the next ridge update."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.memo = {}
        self.hits = 0

    def predict(self, feature):
        key = tuple(feature)
        if key in self.memo:
            self.hits += 1
        else:
            self.memo[key] = super().predict(key)
        return self.memo[key]

    def update(self, feature, target):
        super().update(feature, target)
        self.memo.clear()


def unique_actions(proposals):
    """Deduplicate imports that skip fitting. Fitted actions still depend on their random seeds."""
    seen = set()
    for action in proposals:
        if action.kind == 'import' and action.fidelity == 0:
            key = (action.parent, action.imported.hash, action.estimate)
            if key in seen:
                continue
            seen.add(key)
        yield action


class SearchSelector(Selector):
    def __init__(self, *args, policy, report, **kwargs):
        super().__init__(*args, **kwargs)
        self.options, self.report = policy, report
        self.previous = None
        self.stale = 0
        self.tried = set()

    def choose(self, proposals, archive, ridge, encoder, remaining, cache, catalogue):
        cfg = self.options
        if cfg.calibration != isinstance(self.calibrator, OnlineScale):
            raise ValueError('incorrect gain calibration setting')
        if cfg.reuse:
            # The leader stays the same throughout this ranking pass.
            archive = SimpleNamespace(champion=best_scored(archive), items=archive.items)
        best = archive.champion.utility
        if self.previous:
            count, previous_best, old_reason, kind = self.previous
            if ridge.n == count + 1:
                self.tried.add(kind)
                self.stale = self.stale + 1 if old_reason == 'priority' and best <= previous_best else 0
            else:
                self.stale = 0

        before = len(proposals)
        hits = getattr(ridge, 'hits', 0)
        if cfg.reuse:
            proposals = list(unique_actions(proposals))
        decision, reason = super().choose(proposals, archive, ridge, encoder, remaining, cache, catalogue)

        headroom = None
        # Only check for a plateau once every edit type in the current pool has been tried.
        if (cfg.stop and reason == 'priority' and ridge.n >= cfg.minimum
                and self.stale >= cfg.patience and all(x['kind'] in self.tried for x in self.last_pool)):
            headroom = max(x['parent_utility'] + (0.0 if self.no_gain else x['prediction']) + self.kappa * x['coverage'] - best
                           for x in self.last_pool)
            self.flops += 4 * len(self.last_pool)
            if headroom <= cfg.headroom:
                decision, reason = None, 'validation_plateau'
        if decision:
            action = decision[0]
            self.previous = ridge.n, best, reason, action.kind
        self.report(dict(event='selection', completed=ridge.n, best=best, stale=self.stale,
                         headroom=headroom, reason=reason, admitted=len(self.last_pool),
                         imports_merged=before-len(proposals), prediction_hits=getattr(ridge, 'hits', 0)-hits,
                         selected=decision[0].hash if decision else None,
                         stopped_pool=self.last_pool if reason == 'validation_plateau' else []))
        return decision, reason


def joint_budget(config):
    fit = config["fitting"]
    sizes = (fit["stage_epochs"], fit["local_epochs"], fit["receiving_epochs"])
    if config.get("example_profile"):
        return (config.get("purpose") == "EXAMPLE" and sizes == (4, 1, 1)
                and config["attempts"] == 4)
    supported = (8, 12, 16, 24) if config["ablation"] == "none" else (16,)
    return sizes == (100, 8, 4) and config["attempts"] in supported


class SearchFactory(ProposalFactory):
    def __init__(self, config, backend, exchange, retained=(), *, policy, report):
        super().__init__(config, backend, exchange, retained)
        self.options, self.report = policy, report
        self.offered = set()
        self.handoffs = set()
        fitting = config['fitting']
        if (config['method'] != 'bireas' or config['ablation'] not in JOINT_ABLATIONS
                or config.get('compact_search') or config.get('proposal_protocol') != NATIVE_PROPOSALS
                or config.get('adaptive_gain') != policy.calibration or fitting['unit'] != 'epochs'
                or not joint_budget(config)):
            raise ValueError('invalid Full policy or budget')
        self.report(dict(event='stage', context=config['randomization'], policy=asdict(policy)))

    def _parent(self, archive, family, rng=None):
        # At most one slot per family can inherit the other family's leading state.
        # The remaining slots keep their independent tournament draws.
        if not self.options.reuse or not allows_handoff(self.c["ablation"], family):
            return super()._parent(archive, family, rng)
        leader = best_scored(archive)
        opposite = {'configuration': 'collaboration', 'collaboration': 'configuration'}
        if (family not in self.handoffs and leader.from_stage_revision
                and leader.utility > 0 and leader.family == opposite[family]):
            self.handoffs.add(family)
            return leader
        if hasattr(rng, 'integers'):
            keys = sorted(archive.items)
            pair = [keys[int(rng.integers(len(keys)))] for _ in range(2)]
            return archive.items[min(pair, key=lambda k: (-archive.items[k].utility, k))]
        return super()._parent(archive, family, rng)

    def _fidelity(self, kind, parent, members=None):
        steps = super()._fidelity(kind, parent, members)
        # Leave the first fit unchanged. Later probes normally cover one four-view cycle.
        if (self.options.tiers and kind == 'fresh'
                and 1 <= self.c['_attempt_index'] <= self.options.probe_attempts):
            steps = min(steps, self.options.probe_epochs * self.c['_fit_batches_per_epoch'])
        return steps

    def _offer_refinement(self, proposals, archive, ledger):
        winner = best_scored(archive) if self.options.reuse else archive.champion
        state = winner.state
        meta = json.loads(state.nu)
        batches = self.c['_fit_batches_per_epoch']
        if (not winner.from_stage_revision or winner.utility <= 0 or state.hash in self.offered
                or meta.get('action') != 'fresh' or meta.get('last_fit_steps') != self.options.probe_epochs * batches
                or not state.phi or self.c['_fit_steps_remaining'] < self.c['fitting']['local_epochs'] * batches):
            return None
        for action in proposals:
            if action.kind == 'refine' and action.parent == state.hash:
                self.offered.add(state.hash)
                return state.hash
        seed = int(self._stream('probe.refine').integers(2**63))
        candidate = self._make('refine', seed, state, archive)
        if not candidate.estimate.fits(ledger.remaining()):
            return None
        indices = [i for i, a in enumerate(proposals) if a.type == 'configuration']
        if len(indices) < self.c['proposals_per_type']:
            proposals.append(candidate)
        else:
            # Prefer replacing a refinement so fresh proposals stay in the pool when possible.
            slot = next((i for i in reversed(indices) if proposals[i].kind == 'refine'), indices[-1])
            proposals[slot] = candidate
        self.offered.add(state.hash)
        return state.hash

    def generate(self, archive, ledger):
        self.handoffs.clear()
        proposals = super().generate(archive, ledger)
        offer = self.options.tiers and self.c['ablation'] != 'no_refine'
        offered = self._offer_refinement(proposals, archive, ledger) if offer else None
        self.report(dict(event='proposals', attempt=self.c['_attempt_index']+1,
                         handoff_slots=sorted(self.handoffs), refinement_offered=offered,
                         remaining_steps=self.c['_fit_steps_remaining']))
        return proposals
