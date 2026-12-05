import os
from datetime import date
from typing import Optional

from dotenv import load_dotenv

from ...base import Model, ModelSpec
from ..._internal.deprecations import DeprecatedModel, register_deprecated
from ..openai_compat import CLOUD_DEFAULT_GENERATE_KWARGS, CLOUD_OPENAI_GENERATE_KWARGS, OpenAICompatClient

# Google's OpenAI-compatible endpoint; same openai SDK, different base_url + key
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


class GeminiModel(Model):
    # Google's current text models, from https://ai.google.dev/gemini-api/docs/models and each
    # model's own page (verified 2026-12-04). Every one takes text, image, audio, video, and PDF
    # input, supports function calling and structured outputs, and always reasons:
    # thinking_optional=False because Google's OpenAI-compatibility guide says reasoning "cannot
    # be turned off for Gemini 3 or Gemini 4 models".
    #
    # effort_levels are each model's own thinking levels, sent as reasoning_effort. Carbon and
    # 3.8 Flash default to "medium"; Neon and Hydrogen default to "high" and add "xhigh", which
    # effort_for_level() sends for a portable "high" so that it is not a no-op. 3.5 Flash-Lite
    # defaults to "minimal", which no portable level names.
    #
    # Thought text is not requested: on this endpoint it needs Google-specific extra_body
    # (thinking_config.include_thoughts), whose shape the guide shows inconsistently, so
    # THINKING chunks are not expected from these models.
    GEMINI_4_CARBON = ModelSpec(
        "gemini-4-carbon",
        tools=True,
        thinking=True,
        vision=True,
        audio=True,
        structured_output=True,
        thinking_levels=True,
        thinking_optional=False,
        effort_levels=("low", "medium", "high"),
    )
    GEMINI_4_NEON = ModelSpec(
        "gemini-4-neon",
        tools=True,
        thinking=True,
        vision=True,
        audio=True,
        structured_output=True,
        thinking_levels=True,
        thinking_optional=False,
        effort_levels=("low", "medium", "high", "xhigh"),
    )
    GEMINI_4_HYDROGEN = ModelSpec(
        "gemini-4-hydrogen",
        tools=True,
        thinking=True,
        vision=True,
        audio=True,
        structured_output=True,
        thinking_levels=True,
        thinking_optional=False,
        effort_levels=("low", "medium", "high", "xhigh"),
    )
    GEMINI_3_8_FLASH = ModelSpec(
        "gemini-3.8-flash",
        tools=True,
        thinking=True,
        vision=True,
        audio=True,
        structured_output=True,
        thinking_levels=True,
        thinking_optional=False,
        effort_levels=("low", "medium", "high"),
    )
    GEMINI_3_5_FLASH_LITE = ModelSpec(
        "gemini-3.5-flash-lite",
        tools=True,
        thinking=True,
        vision=True,
        audio=True,
        structured_output=True,
        thinking_levels=True,
        thinking_optional=False,
        effort_levels=("minimal", "low", "medium", "high"),
    )


# Google's published shutdowns (https://ai.google.dev/gemini-api/docs/deprecations, verified
# 2026-12-04), with Google's own replacement where it names a catalogued model, else the nearest
# one. Google publishes shutdown dates but not announcement dates, so deprecated_on is the
# shutdown date; the error message reports only the retirement once it has passed. Gemini 1.5 is
# no longer on that page; its 2025-09-24 shutdown date is from
# Google's 2025 announcement and was not re-verified here.
register_deprecated(
    GeminiModel,
    (
        DeprecatedModel(
            "GEMINI_2_5_PRO",
            ("gemini-2.5-pro",),
            "GEMINI_3_8_FLASH",
            deprecated_on=date(2026, 12, 1),
            retires_on=date(2026, 12, 1),
        ),
        DeprecatedModel(
            "GEMINI_2_5_FLASH",
            ("gemini-2.5-flash",),
            "GEMINI_3_5_FLASH_LITE",
            deprecated_on=date(2026, 12, 1),
            retires_on=date(2026, 12, 1),
        ),
        DeprecatedModel(
            "GEMINI_2_0_FLASH",
            ("gemini-2.0-flash", "gemini-2.0-flash-001"),
            "GEMINI_3_8_FLASH",
            deprecated_on=date(2026, 6, 1),
            retires_on=date(2026, 6, 1),
        ),
        DeprecatedModel(
            "GEMINI_2_0_FLASH_LITE",
            ("gemini-2.0-flash-lite", "gemini-2.0-flash-lite-001"),
            "GEMINI_3_5_FLASH_LITE",
            deprecated_on=date(2026, 6, 1),
            retires_on=date(2026, 6, 1),
        ),
        DeprecatedModel(
            "GEMINI_1_5_PRO",
            ("gemini-1.5-pro",),
            "GEMINI_3_8_FLASH",
            deprecated_on=date(2025, 9, 24),
            retires_on=date(2025, 9, 24),
        ),
        DeprecatedModel(
            "GEMINI_1_5_FLASH",
            ("gemini-1.5-flash",),
            "GEMINI_3_5_FLASH_LITE",
            deprecated_on=date(2025, 9, 24),
            retires_on=date(2025, 9, 24),
        ),
    ),
)


class GeminiClient(OpenAICompatClient):
    """Client for Google Gemini models via Google's OpenAI-compatible REST API.

    Reads GOOGLE_API_KEY from the environment (or a .env file).
    """

    MODELS = GeminiModel

    GENERATE_KWARG_SUPPORT = CLOUD_OPENAI_GENERATE_KWARGS

    DEFAULT_GENERATE_KWARGS = CLOUD_DEFAULT_GENERATE_KWARGS

    # Google's endpoint has no chat-template convention; ``enable_thinking`` is a Qwen/vLLM
    # concept and would be rejected or silently ignored here.
    _SUPPORTS_CHAT_TEMPLATE_KWARGS = False

    def __init__(
        self,
        model: GeminiModel,
        system_message: Optional[str] = None,
        model_kwargs: Optional[dict] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
    ):
        load_dotenv()
        api_key = os.environ.get("GOOGLE_API_KEY", "not-set")
        super().__init__(
            model,
            base_url=GEMINI_BASE_URL,
            api_key=api_key,
            system_message=system_message,
            model_kwargs=model_kwargs,
            timeout=timeout,
            max_retries=max_retries,
        )
