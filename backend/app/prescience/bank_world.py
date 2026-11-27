"""A cash ledger and depositor decisions for a synthetic liquidity run."""

from dataclasses import asdict, dataclass

from .forecast_update import probability
from .round_journal import fingerprint
from .world import WorldEvent


def _integer(value, label, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer at least {minimum}")
    return value


def perceived_liquidity_risk(bank_risk, peer_risk, peer_sensitivity=1.0):
    return bank_risk + (1 - bank_risk) * peer_sensitivity * peer_risk


def update_fear(previous, threatened_loss):
    return 0.5 * previous + 0.5 * threatened_loss


@dataclass(frozen=True, slots=True)
class Depositor:
    deposit: int
    cash_need: float
    cash_due_tick: int
    wait_reward: float
    loss_sensitivity: float
    peer_sensitivity: float
    verification_threshold: float = 1.0

    def __post_init__(self):
        _integer(self.deposit, "Deposit", 1)
        _integer(self.cash_due_tick, "Cash deadline")
        for name in ("cash_need", "wait_reward", "loss_sensitivity", "peer_sensitivity", "verification_threshold"):
            probability(getattr(self, name), name)


@dataclass(frozen=True, slots=True)
class Withdrawal:
    actor_id: str
    tick: int
    requested: int
    paid: int


class BankWorld:
    """Actors see earlier requests from their contacts. The ledger clears each tick's requests together."""

    def __init__(self, config, world):
        self.world = world
        self.participants = {actor: Depositor(**data) for actor, data in sorted(config["participants"].items())}
        if not self.participants or self.participants.keys() - world.groups.keys():
            raise ValueError("Bank participants must be world actors")
        self.initial_reserve = _integer(config["liquid_reserve"], "Liquid reserve")
        self.close_tick = _integer(config["close_tick"], "Settlement tick", 1)
        self.appraisal_weight = probability(config["appraisal_weight"], "Appraisal weight")
        self.decision_noise = probability(config.get("decision_noise", 0), "Decision noise")
        self.verification_source = config.get("verification_source_id")
        if self.verification_source is not None and self.verification_source not in world.sources:
            raise ValueError("The bank verification source must exist in the scenario")
        self.verification_delay = _integer(config.get("verification_delay", 1), "Verification delay", 1)
        self.contacts = {
            actor: tuple(peer for peer in self.participants if actor in world.followers[peer])
            for actor in self.participants
        }
        self.reserve = self.initial_reserve
        self.last_tick = -1
        self.failed_at = None
        self.fear = dict.fromkeys(self.participants, 0.0)
        self.withdrawals: dict[str, Withdrawal] = {}
        self.verifications: dict[str, int] = {}

    def _decide(self, actor, depositor, tick, bank_risk):
        peers = self.contacts[actor]
        seen = [peer for peer in peers if peer in self.withdrawals]
        peer_pressure = len(seen) / len(peers) if peers else 0.0
        combined_risk = perceived_liquidity_risk(bank_risk, peer_pressure, depositor.peer_sensitivity)
        feared_loss = combined_risk * depositor.loss_sensitivity
        # Persistent appraisal of threatened savings. The blend and all traits are model assumptions.
        previous_fear = self.fear[actor]
        self.fear[actor] = update_fear(previous_fear, feared_loss)
        urgent_need = depositor.cash_need if tick >= depositor.cash_due_tick else 0.0
        expected_reward = (1 - combined_risk) * depositor.wait_reward
        shock = self.decision_noise * (2 * _draw(self.world.seed_at(tick), tick, actor, "preference") - 1)
        advantage = urgent_need + feared_loss + self.appraisal_weight * self.fear[actor] - expected_reward + shock
        verification_tick = self._verification_tick(tick, actor, bank_risk, depositor.verification_threshold)
        action = "withdraw" if advantage > 0 else "verify" if verification_tick is not None else "wait"
        return {"actor_id": actor, "action": action, "bank_risk_belief": bank_risk, "observed_withdrawals": seen,
                "peer_pressure": peer_pressure, "perceived_risk": combined_risk, "fear_before": previous_fear,
                "fear_after": self.fear[actor], "cash_need": urgent_need, "expected_wait_reward": expected_reward,
                "withdrawal_advantage": advantage, "preference_shock": shock,
                "verification_tick": verification_tick if action == "verify" else None}

    def _verification_tick(self, tick, actor, risk, threshold):
        if self.verification_source is None or actor in self.verifications or 4 * risk * (1 - risk) < threshold:
            return None
        if any(source.id == self.verification_source for source in self.world.visible_evidence(actor)):
            return None
        source = self.world.sources[self.verification_source]
        due = max(tick + self.verification_delay, source.available_tick)
        return due if due < self.close_tick else None

    def advance(self, tick: int, beliefs: dict[str, float]) -> dict:
        if tick != self.last_tick + 1 or not tick < self.close_tick or tick != self.world.tick:
            raise ValueError("Bank decisions must run in world-clock order before settlement")
        decisions = []
        if self.failed_at is None:
            decisions = [self._decide(actor, depositor, tick, probability(beliefs[actor], "Bank risk belief"))
                         for actor, depositor in self.participants.items() if actor not in self.withdrawals]
        for row in decisions:
            if row["action"] == "verify":
                actor, due = row["actor_id"], row["verification_tick"]
                self.world.schedule(WorldEvent(tick=due, kind="release", source_id=self.verification_source,
                                               audience=(actor,)))
                self.verifications[actor] = due

        requests = [row["actor_id"] for row in decisions if row["action"] == "withdraw"]
        requests.sort(key=lambda actor: _draw(self.world.seed_at(tick), tick, actor, "payment-order"))
        cleared = []
        for actor in requests:
            amount = self.participants[actor].deposit
            if self.failed_at is None and amount > self.reserve:
                self.failed_at = tick
            paid = amount if self.failed_at is None else 0
            self.reserve -= paid
            receipt = Withdrawal(actor, tick, amount, paid)
            self.withdrawals[actor] = receipt
            cleared.append(asdict(receipt))
        self.last_tick = tick
        if tick + 1 == self.close_tick:
            self.world.schedule(WorldEvent(tick=self.close_tick, kind="settlement",
                                           outcome=int(self.failed_at is not None)))
        return {"decisions": decisions, "cleared": cleared, "liquid_reserve": self.reserve, "failed_at": self.failed_at}

    def snapshot(self) -> dict:
        return {"last_tick": self.last_tick, "fear": self.fear.copy(), "verifications": self.verifications.copy(),
                "withdrawals": [asdict(row) for row in self.withdrawals.values()]}

    def restore(self, snapshot: dict) -> None:
        self.last_tick = snapshot["last_tick"]
        if (type(self.last_tick) is not int or self.last_tick != min(self.world.tick, self.close_tick - 1)
                or snapshot["fear"].keys() != self.participants.keys()):
            raise ValueError("Bank checkpoint disagrees with the world clock or actors")
        self.fear = {key: probability(value, "Saved fear") for key, value in snapshot["fear"].items()}
        self.verifications = dict(snapshot["verifications"])
        verification_events = (*self.world.timeline, *self.world.pending_events)
        if any(actor not in self.participants or not any(
            event.kind == "release" and event.source_id == self.verification_source
            and event.tick == due and event.audience == (actor,) for event in verification_events
        ) for actor, due in self.verifications.items()):
            raise ValueError("Bank checkpoint is missing a scheduled verification")
        previous_tick = -1
        for row in snapshot["withdrawals"]:
            receipt = Withdrawal(**row)
            actor = receipt.actor_id
            if (actor not in self.participants or actor in self.withdrawals
                    or any(type(value) is not int for value in (receipt.tick, receipt.requested, receipt.paid))
                    or not max(0, previous_tick) <= receipt.tick <= self.last_tick
                    or (self.failed_at is not None and receipt.tick != self.failed_at)
                    or receipt.requested != self.participants[actor].deposit):
                raise ValueError("Invalid withdrawal in bank checkpoint")
            if self.failed_at is None and receipt.requested > self.reserve:
                self.failed_at = receipt.tick
            expected = receipt.requested if self.failed_at is None else 0
            if receipt.paid != expected:
                raise ValueError("Bank checkpoint breaks its cash ledger")
            self.reserve -= receipt.paid
            self.withdrawals[actor] = receipt
            previous_tick = receipt.tick

    def report(self) -> dict:
        return {"initial_reserve": self.initial_reserve, "liquid_reserve": self.reserve, "failed_at": self.failed_at,
                "paid_withdrawals": sum(row.paid > 0 for row in self.withdrawals.values()),
                "unpaid_withdrawals": sum(row.paid == 0 for row in self.withdrawals.values()),
                "withdrawals": [asdict(row) for row in self.withdrawals.values()],
                "balances": {actor: spec.deposit - self.withdrawals[actor].paid if actor in self.withdrawals
                             else spec.deposit for actor, spec in self.participants.items()}}


def _draw(seed, tick, actor, stream):
    return int(fingerprint([seed, tick, actor, stream])[:13], 16) / 16**13
