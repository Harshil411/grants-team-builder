"""The brand stylesheet must survive st.html's HTML sanitiser."""
from __future__ import annotations

import re

from grantteams import brand


def test_stylesheet_has_no_tag_like_text():
    # DOMPurify (behind st.html) deletes a <style> element whose text matches <[/\w], so a
    # comment that names a tag silently removes ALL of the app's styling.
    inner = brand._CSS.split("<style>", 1)[1].rsplit("</style>", 1)[0]
    assert not re.search(r"<[/\w]", inner), "tag-like text in the CSS drops the whole stylesheet"
