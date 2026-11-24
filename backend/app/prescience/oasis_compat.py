"""Quote feed compatibility for the pinned camel-oasis 0.2.5."""

from copy import copy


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
