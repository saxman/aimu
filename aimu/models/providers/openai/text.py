import os
from datetime import date
from typing import Optional

from dotenv import load_dotenv

from ..._internal.deprecations import DeprecatedModel, register_deprecated
from ...base import Model, ModelSpec
from ..openai_compat import CLOUD_DEFAULT_GENERATE_KWARGS, CLOUD_OPENAI_GENERATE_KWARGS, OpenAICompatClient

OPENAI_BASE_URL = "https://api.openai.com/v1"


class OpenAIModel(Model):
    # Every member here is deprecated by OpenAI and shuts down 2027-01-14
    # (https://developers.openai.com/docs/deprecations, verified 2026-12-04). They stay catalogued,
    # against the usual rule of retiring a model when its provider deprecates it, because OpenAI's
    # replacements (the GPT-6 family) need the Responses API for tool calling and this client uses
    # Chat Completions. Until it moves, these are the only OpenAI models an Agent can use tools with.
    # GPT-4o and GPT-4.1 accept audio via input_audio blocks.
    GPT_4O_MINI = ModelSpec("gpt-4o-mini", tools=True, vision=True, audio=True, structured_output=True)
    GPT_4O = ModelSpec("gpt-4o", tools=True, vision=True, audio=True, structured_output=True)
    GPT_4_1 = ModelSpec("gpt-4.1", tools=True, vision=True, audio=True, structured_output=True)
    GPT_4_1_MINI = ModelSpec("gpt-4.1-mini", tools=True, vision=True, audio=True, structured_output=True)


# OpenAI's published shutdowns (https://developers.openai.com/docs/deprecations, verified
# 2026-12-04). OpenAI names GPT-5.6 / GPT-6 models as replacements; those are not catalogued (see
# above), so each entry points at the nearest still-working, tool-capable member instead.
register_deprecated(
    OpenAIModel,
    (
        DeprecatedModel(
            "O3",
            ("o3", "o3-2025-04-16"),
            "GPT_4_1",
            deprecated_on=date(2026, 6, 11),
            retires_on=date(2026, 12, 11),
        ),
        DeprecatedModel(
            "O3_MINI",
            ("o3-mini", "o3-mini-2025-01-31"),
            "GPT_4_1_MINI",
            deprecated_on=date(2026, 4, 22),
            retires_on=date(2026, 10, 23),
        ),
        DeprecatedModel(
            "O4_MINI",
            ("o4-mini", "o4-mini-2025-04-16"),
            "GPT_4_1_MINI",
            deprecated_on=date(2026, 4, 22),
            retires_on=date(2026, 10, 23),
        ),
        DeprecatedModel(
            "GPT_4_1_NANO",
            ("gpt-4.1-nano", "gpt-4.1-nano-2025-04-14"),
            "GPT_4_1_MINI",
            deprecated_on=date(2026, 4, 22),
            retires_on=date(2026, 10, 23),
        ),
    ),
)


class OpenAIClient(OpenAICompatClient):
    """Client for the OpenAI API (GPT models, over Chat Completions).

    Reads OPENAI_API_KEY from the environment (or a .env file).
    """

    MODELS = OpenAIModel

    GENERATE_KWARG_SUPPORT = CLOUD_OPENAI_GENERATE_KWARGS

    DEFAULT_GENERATE_KWARGS = CLOUD_DEFAULT_GENERATE_KWARGS

    # OpenAI's endpoint has no chat-template convention; ``enable_thinking`` is a Qwen/vLLM
    # concept and would be rejected or silently ignored here.
    _SUPPORTS_CHAT_TEMPLATE_KWARGS = False

    def __init__(
        self,
        model: OpenAIModel,
        system_message: Optional[str] = None,
        model_kwargs: Optional[dict] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
    ):
        load_dotenv()
        api_key = os.environ.get("OPENAI_API_KEY", "not-set")
        super().__init__(
            model,
            base_url=OPENAI_BASE_URL,
            api_key=api_key,
            system_message=system_message,
            model_kwargs=model_kwargs,
            timeout=timeout,
            max_retries=max_retries,
        )
