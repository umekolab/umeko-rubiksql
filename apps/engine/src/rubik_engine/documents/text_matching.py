"""Match source text across layout whitespace while retaining original offsets."""
from __future__ import annotations

def source_match(text: str, quote: str, *, width_equivalent: bool = False) -> tuple[int, int] | None:
    def normalized(value):
        # Fold full-width ASCII typography only. Compatibility normalization
        # would also equate circled digits/units with different source symbols.
        return ''.join(chr(ord(char) - 0xFEE0) if '\uff01' <= char <= '\uff5e' else char
                       for char in value) if width_equivalent else value

    wanted = ''.join(char for char in normalized(quote) if not char.isspace())
    if not wanted:
        return None
    characters, positions = [], []
    for index, original in enumerate(text):
        for char in normalized(original):
            if not char.isspace():
                characters.append(char)
                positions.append(index)
    offset = ''.join(characters).find(wanted)
    if offset < 0:
        return None
    return positions[offset], positions[offset + len(wanted) - 1] + 1
