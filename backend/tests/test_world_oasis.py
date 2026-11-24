import json
import sqlite3

import pytest

from app.prescience.world_oasis import WorldOasis


@pytest.mark.asyncio
async def test_world_deliveries_use_real_oasis_receipts_and_preserve_lineage(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    database = tmp_path / "world.db"

    async with WorldOasis(database, ["agency", "reporter", "reader", "isolated"]) as social:
        origin = await social.publish("agency", "release", "Advance claims were 205,000.", tick=0)
        assert await social.refresh("reporter", ("release",), tick=0) == ("release",)
        assert await social.refresh("isolated", (), tick=0) == ()
        with pytest.raises(ValueError, match="has not observed"):
            await social.repost("isolated", "unauthorized", "release", tick=1)

        quote = await social.quote("reporter", "commentary", "release", "Above the threshold.", tick=1)
        assert await social.refresh("reader", ("commentary",), tick=1) == ("commentary",)
        observed = social.observed_publication("reader", "release")
        assert observed == "commentary"
        copy = await social.repost("reader", "forward", observed, tick=2)
        assert await social.refresh("isolated", ("forward",), tick=2) == ("forward",)
        assert social.observed_publication("isolated", "release") == "forward"
        actor_ids = social.actor_ids
        assert social.post_ids == {"release": origin, "commentary": quote, "forward": copy}

    with sqlite3.connect(database) as db:
        assert db.execute("SELECT post_id, original_post_id FROM post ORDER BY post_id").fetchall() == [
            (origin, None), (quote, origin), (copy, quote),
        ]
        actual = db.execute("SELECT user_id, created_at, info FROM trace WHERE action = 'refresh' ORDER BY rowid")
        assert [(actor, tick, [post["post_id"] for post in json.loads(info)["posts"]]) for actor, tick, info in actual] == [
            (actor_ids["reporter"], 0, [origin]), (actor_ids["reader"], 1, [quote]), (actor_ids["isolated"], 2, [copy]),
        ]
        assert db.execute("SELECT count(*) FROM trace WHERE action = 'repost'").fetchone() == (1,)


@pytest.mark.asyncio
async def test_world_refuses_stale_ticks_duplicate_publications_and_overwriting_branch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    database = tmp_path / "branch.db"

    async with WorldOasis(database, ["author", "reader"]) as social:
        first = await social.publish("author", "first", "First publication", tick=2)
        second = await social.publish("author", "second", "Second publication", tick=2)
        with pytest.raises(ValueError, match="new nonempty publication ID"):
            await social.publish("author", "first", "Conflicting text", tick=2)
        with pytest.raises(ValueError, match="nondecreasing"):
            await social.refresh("reader", ("first",), tick=1)
        with pytest.raises(ValueError, match="same publication twice"):
            await social.refresh("reader", ("first", "first"), tick=2)
        assert await social.refresh("reader", ("second", "first"), tick=2) == ("second", "first")
        assert social.post_ids == {"first": first, "second": second}

    with pytest.raises(FileExistsError):
        async with WorldOasis(database, ["other"]):
            pass
