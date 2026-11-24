"""Quote feed compatibility for the pinned camel-oasis 0.2.5."""

from copy import copy
from pathlib import Path


def use_recommender_snapshot(snapshot: Path) -> None:
    """Keep the stock OASIS recommender and load its exact model files."""
    from oasis.social_platform import recsys
    from transformers import AutoModel, AutoTokenizer

    def load_tokenizer():
        if recsys.twhin_tokenizer is None:
            recsys.twhin_tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
        return recsys.twhin_tokenizer

    def load_model(device):
        if recsys.twhin_model is None:
            recsys.twhin_model = AutoModel.from_pretrained(str(snapshot), local_files_only=True).to(device)
        return recsys.twhin_model

    recsys.get_twhin_tokenizer = load_tokenizer
    recsys.get_twhin_model = load_model


def fix_quote_feed_renderer(platform) -> None:
    """Give the upstream renderer the quote's own report count and comments."""
    utils = platform.pl_utils
    render = utils._add_comments_to_posts
    # After formatting a quote's text, the ordinary renderer can populate the
    # existing row's counters and comments. Keep the original platform type
    # lookup for all other operations, including repost lineage.
    quote_renderer = copy(utils)
    quote_renderer._get_post_type = lambda _: {"type": "common", "root_post_id": None}

    def render_rows(rows):
        posts = []
        for row in rows:
            post_id, user_id, original_id, content, quote_content, *metadata = row
            if original_id is None or quote_content is None:
                posts.extend(render([row]))
                continue
            author = utils.db.execute("SELECT user_id FROM post WHERE post_id = ?", (original_id,)).fetchone()
            if author is None:
                raise ValueError(f"Quote post {post_id} has no original post {original_id}")
            quote_text = (
                f"User {user_id} quoted a post from User {author[0]}. Quote content: {quote_content}. "
                f"Original Content: {content}"
            )
            posts.extend(quote_renderer._add_comments_to_posts([
                (post_id, user_id, original_id, quote_text, quote_content, *metadata),
            ]))
        return posts

    utils._add_comments_to_posts = render_rows
