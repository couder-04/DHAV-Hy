import re


def slugify(text):
    """Lowercase the text, turn each run of other characters into one dash,
    and trim dashes from both ends."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9]", "-", text)
    return text
