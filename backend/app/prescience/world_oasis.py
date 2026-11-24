"""Carry world publications and private feed deliveries through OASIS."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .oasis_compat import fix_quote_feed_renderer


@dataclass(frozen=True)
class _Publication:
    post_id: int
    origin_id: str


class WorldOasis:
    """Use the world's directed delivery schedule with real OASIS social actions.

    One instance represents one branch, in its own database. The caller passes
    the scheduled feed to OASIS, then consumes only that refresh's receipts.
    Operations arrive in world-clock order so branches can replay the same
    publications and exposures without running a second recommendation model.
    """

    def __init__(self, database: Path, actors: Iterable[str]):
        actors = tuple(actors)
        if (not actors or any(not isinstance(actor, str) or not actor.strip() for actor in actors)
                or len(set(actors)) != len(actors)):
            raise ValueError("OASIS requires distinct, nonempty world actor IDs")
        self.database = Path(database)
        self.actor_ids = {actor: number for number, actor in enumerate(sorted(actors))}
        self._platform = None
        self._posts: dict[str, _Publication] = {}
        self._message_ids: dict[int, str] = {}
        self._seen: dict[str, dict[str, None]] = {actor: {} for actor in actors}

    @property
    def post_ids(self) -> dict[str, int]:
        return {message_id: post.post_id for message_id, post in self._posts.items()}

    async def __aenter__(self):
        from oasis import Platform

        if self._platform is not None:
            raise RuntimeError("The OASIS world is already open")
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self.database.touch(exist_ok=False)
        platform = Platform(db_path=str(self.database), recsys_type="twitter", following_post_count=0)
        self._platform = platform
        try:
            fix_quote_feed_renderer(platform)
            render = platform.pl_utils._add_comments_to_posts

            def render_with_delivery_ids(rows):
                # OASIS renders a repost using the original ID. Preserve the
                # actual delivered row so distinct copies have distinct receipts.
                return [dict(post, post_id=row[0]) for row, post in zip(rows, render(rows), strict=True)]

            platform.pl_utils._add_comments_to_posts = render_with_delivery_ids
            for actor, user_id in self.actor_ids.items():
                self._checked(await platform.sign_up(user_id, (actor, actor, "Prescience world actor")), "sign up")
        except BaseException:
            await self.__aexit__(None, None, None)
            raise
        return self

    async def __aexit__(self, *_):
        platform, self._platform = self._platform, None
        if platform is not None:
            platform.db_cursor.close()
            platform.db.close()

    def _platform_at(self, tick: int):
        platform = self._platform
        if platform is None:
            raise RuntimeError("Open the OASIS world before performing actions")
        if type(tick) is not int or tick < platform.sandbox_clock.time_step:
            raise ValueError("OASIS actions must use nondecreasing world ticks")
        platform.sandbox_clock.time_step = tick
        return platform

    @staticmethod
    def _checked(response: dict, action: str) -> dict:
        if not response.get("success"):
            detail = response.get("error") or response.get("message") or "no detail returned"
            raise RuntimeError(f"OASIS could not {action} ({detail})")
        return response

    def _validate_message(self, message_id: str) -> None:
        if not isinstance(message_id, str) or not message_id.strip() or message_id in self._posts:
            raise ValueError("OASIS requires a new nonempty publication ID")

    def _remember_post(self, message_id: str, origin_id: str, response: dict) -> int:
        post_id = response["post_id"]
        if type(post_id) is not int or post_id in self._message_ids:
            raise RuntimeError("OASIS returned an invalid publication receipt")
        self._posts[message_id] = _Publication(post_id, origin_id)
        self._message_ids[post_id] = message_id
        return post_id

    async def publish(self, actor_id: str, message_id: str, text: str, *, tick: int) -> int:
        self._validate_message(message_id)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("OASIS requires nonempty post text")
        user_id = self.actor_ids[actor_id]
        platform = self._platform_at(tick)
        response = self._checked(await platform.create_post(user_id, text), "publish")
        return self._remember_post(message_id, message_id, response)

    async def refresh(self, actor_id: str, message_ids: Iterable[str], *, tick: int) -> tuple[str, ...]:
        user_id = self.actor_ids[actor_id]
        message_ids = tuple(message_ids)
        post_ids = tuple(self._posts[message].post_id for message in message_ids)
        if len(set(post_ids)) != len(post_ids):
            raise ValueError("An OASIS delivery cannot contain the same publication twice")
        platform = self._platform_at(tick)
        with platform.db:
            platform.db.execute("DELETE FROM rec WHERE user_id = ?", (user_id,))
            platform.db.executemany("INSERT INTO rec (user_id, post_id) VALUES (?, ?)",
                                    ((user_id, post_id) for post_id in post_ids))
        # Upstream samples randomly when the count reaches the refresh limit.
        # The world has already selected this feed and its exposure order.
        platform.refresh_rec_post_count = len(post_ids) + 1
        response = await platform.refresh(user_id)
        if not message_ids and response == {"success": False, "message": "No posts found."}:
            return ()
        actual_ids = [post["post_id"] for post in self._checked(response, "refresh")["posts"]]
        if sorted(actual_ids) != sorted(post_ids):
            raise RuntimeError("OASIS refresh did not match the scheduled world delivery")
        for message_id in message_ids:
            self._seen[actor_id][message_id] = None
        return message_ids

    def observed_publication(self, actor_id: str, original_message_id: str) -> str:
        origin_id = self._posts[original_message_id].origin_id
        for message_id in reversed(self._seen[actor_id]):
            if self._posts[message_id].origin_id == origin_id:
                return message_id
        raise ValueError(f"Actor {actor_id!r} has not observed publication {original_message_id!r}")

    def _target(self, actor_id: str, message_id: str, target_id: str) -> _Publication:
        self._validate_message(message_id)
        if target_id not in self._seen[actor_id]:
            raise ValueError(f"Actor {actor_id!r} has not observed publication {target_id!r}")
        return self._posts[target_id]

    async def repost(self, actor_id: str, message_id: str, target_id: str, *, tick: int) -> int:
        target = self._target(actor_id, message_id, target_id)
        platform = self._platform_at(tick)
        response = self._checked(await platform.repost(self.actor_ids[actor_id], target.post_id), "repost")
        return self._remember_post(message_id, target.origin_id, response)

    async def quote(self, actor_id: str, message_id: str, target_id: str, text: str, *, tick: int) -> int:
        target = self._target(actor_id, message_id, target_id)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("OASIS requires nonempty quote text")
        platform = self._platform_at(tick)
        response = self._checked(await platform.quote_post(self.actor_ids[actor_id], (target.post_id, text)), "quote")
        return self._remember_post(message_id, target.origin_id, response)
