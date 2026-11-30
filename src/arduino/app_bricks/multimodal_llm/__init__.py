# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

from langchain_core.tools import tool
from arduino.app_bricks.llm import LocalModelError
from .local_multimodal_llm import MultimodalLanguageModel

__all__ = ["LocalModelError", "MultimodalLanguageModel", "tool"]
