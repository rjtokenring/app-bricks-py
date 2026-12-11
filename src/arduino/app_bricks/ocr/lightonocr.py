# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

"""LightOnOCR 3 on the llama.cpp models runner.

The model is asked with its `grounding` prompt, so it answers with every block of content in
reading order, each one introduced by a placeholder holding its label and its box on a 0-1000
grid of the image:

    ![title](80,70,920,140) Hey, Arduino!

    ![text](80,175,920,225) Nice to meet you!
"""

import re

from .llamacpp import Block, ModelType

PROMPT = "grounding"
# Room for a dense page: a full A4 page of prose is about 900-1,500 tokens.
MAX_TOKENS = 2048
# Blocks whose content was not read from the image: the model writes a description of a
# picture or the data points of a chart in them.
NON_TEXT_LABELS = frozenset({"image", "chart", "header_image", "footer_image"})
GRID = 1000

# A placeholder: label (a trailing "+" marks a block continued from the previous one) and box.
_PLACEHOLDER = re.compile(r"!\[([a-z_]+)\+?\]\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)")


def parse(content: str) -> list[Block]:
    """The text blocks of a grounding answer, with the boxes of their placeholders.

    Blocks with a label of NON_TEXT_LABELS are left out. Text written before the first
    placeholder, the whole answer when it has none, is one block whose box is the whole image.
    """
    placeholders = list(_PLACEHOLDER.finditer(content))
    blocks = [Block(0, placeholders[0].start() if placeholders else len(content), (0.0, 0.0, 1.0, 1.0))]
    for i, placeholder in enumerate(placeholders):
        if placeholder.group(1) in NON_TEXT_LABELS:
            continue
        end = placeholders[i + 1].start() if i + 1 < len(placeholders) else len(content)
        x1, y1, x2, y2 = (int(v) / GRID for v in placeholder.groups()[1:])
        blocks.append(Block(placeholder.end(), end, (x1, y1, x2, y2)))
    return blocks


MODEL_TYPE = ModelType(name="LightOnOCR 3", name_prefix="LightOnOCR-3", prompt=PROMPT, max_tokens=MAX_TOKENS, parse=parse)
