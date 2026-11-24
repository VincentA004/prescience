import json
from dataclasses import dataclass, replace

import pytest

from app.prescience.actor_brain import NEUTRAL_AFFECT, ActorBrain, BrainProfile, Observation
from app.prescience.state_engine import EMOTIONS

FEAR = tuple(float(emotion == "fear") for emotion in EMOTIONS)


@dataclass(frozen=True)
class InboxEvidence:
    id: str
    claim: str = "weekly-claims"
    origin: str = "agency"
    content: str = "New labor report"
    probability_yes: float | None = 0.8
    reference_probability_yes: float | None = None
    confidence: float = 1.0
    salience: float = 0.5
    affect: tuple[float, ...] = NEUTRAL_AFFECT


def test_affect_changes_attention_and_sharing_without_revising_belief_by_itself():
    researcher = ActorBrain(BrainProfile("analyst", attention_slots=1, affect_sensitivity=0), 0.4)
    impulsive = ActorBrain(BrainProfile("reader", attention_slots=1, affect_sensitivity=1), 0.4)
    release = InboxEvidence("release", salience=0.6)
    rumor = InboxEvidence("rumor", claim="viral-rumor", origin="forum", content="A frightening rumor",
                          probability_yes=None, salience=0.45, affect=FEAR)
    for actor, first, deferred in ((researcher, release, rumor), (impulsive, rumor, release)):
        transition = actor.advance(0, (rumor, release))
        assert transition["observed_source_ids"] == ["rumor", "release"]
        assert transition["attended_source_ids"] == [first.id]
        assert transition["deferred_source_ids"] == [deferred.id]
        assert [item["reason"] for item in transition["attention"]] == ["attended", "attention_limit"]
        assert actor.suggest_share() == first.id
    assert researcher.probability_yes > 0.4
    assert impulsive.probability_yes == 0.4
    assert impulsive.affect[EMOTIONS.index("fear")] == 0.25
    deferred = impulsive.advance(1)
    assert deferred["attended_source_ids"] == ["release"]
    assert impulsive.probability_yes == pytest.approx(researcher.probability_yes)


def test_lineage_is_used_once_for_beliefs_sharing_and_reliability():
    actor = ActorBrain(BrainProfile("analyst", openness=1.0, default_trust=0.5), 0.4)
    direct, copy = InboxEvidence("first"), InboxEvidence("second")
    step = actor.advance(2, (copy, direct, direct))
    assert step["attended_source_ids"] == ["first", "second"]
    assert [item["reason"] for item in step["effects"]] == ["evidence_considered", "repeated_lineage"]
    assert actor.probability_yes == pytest.approx(0.6)
    actor.record_share("second")
    assert actor.suggest_share() is None
    with pytest.raises(ValueError, match="already shared"):
        actor.record_share("first")
    actor.record_feedback("first", False)
    actor.record_feedback("second", False)
    assert actor.trust_for("agency") == pytest.approx(0.4)
    with pytest.raises(ValueError, match="Conflicting feedback"):
        actor.record_feedback("second", True)


def test_rapport_with_a_messenger_changes_trust_in_peer_delivery():
    common = {"agency": 0.75, "neighbor": 0.25}
    a = ActorBrain(BrainProfile("a", openness=1, source_trust=common), 0.5)
    b = ActorBrain(BrainProfile("b", openness=1, source_trust=common), 0.5)
    release = InboxEvidence("release", probability_yes=0.9, reference_probability_yes=0.7)
    direct = a.advance(0, (release,))
    peer = b.advance(0, (Observation(release, via="neighbor"),))
    assert direct["effects"][0]["trust"] == 0.75
    assert peer["effects"][0]["trust"] == pytest.approx(0.1875)
    assert a.probability_yes == pytest.approx(0.65)
    assert b.probability_yes == pytest.approx(0.5375)


def test_restore_keeps_attention_queue_and_continuation_reproducible():
    a = ActorBrain(BrainProfile("citizen", attention_slots=1), 0.4)
    release = InboxEvidence("release", salience=0.8, affect=FEAR)
    other = InboxEvidence("another", claim="independent-claim", origin="other", probability_yes=0.2)
    a.advance(0, (release, other))
    a.record_share("release")
    a.record_feedback("release", True)
    snapshot = a.snapshot()
    restored = ActorBrain.from_snapshot(json.loads(json.dumps(snapshot)))
    assert restored.snapshot() == snapshot
    assert restored.advance(2) == a.advance(2)
    assert restored.snapshot() == a.snapshot()
    after_news = ActorBrain.from_snapshot(snapshot)
    new = InboxEvidence("new", claim="new-report", salience=1.0, probability_yes=0.05)
    after_news.advance(2, (new,))
    assert after_news.probability_yes != a.probability_yes
    assert after_news.affect[EMOTIONS.index("fear")] < snapshot["affect"][EMOTIONS.index("fear")]


def test_a_changed_source_does_not_partially_apply_an_inbox():
    actor = ActorBrain(BrainProfile("citizen"), 0.4)
    release = InboxEvidence("release")
    actor.advance(0, (release,))
    snapshot = actor.snapshot()
    with pytest.raises(ValueError, match="changed content"):
        actor.advance(1, (InboxEvidence("new"), replace(release, content="Changed")))
    assert actor.snapshot() == snapshot
    assert actor.advance(1)["attended_source_ids"] == []
    with pytest.raises(ValueError, match="not attended"):
        actor.record_share("new")
    with pytest.raises(ValueError, match="strictly increase"):
        actor.advance(1)
