"""
Built-in general-purpose tools, decorated with ``@tool`` for direct in-process use.

These same callables are registered on the FastMCP server in [aimu/tools/mcp.py](aimu/tools/mcp.py)
so that the tools are available either in-process (``Agent(client, tools=[get_weather, ...])``)
or cross-process (``python -m aimu.tools.mcp``).
"""

from __future__ import annotations

import ast
import contextlib
import datetime
import hashlib
import json
import logging
import math
import operator
import os
import re
import signal
import subprocess
import sys
import tempfile
from html.parser import HTMLParser
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, NamedTuple, Optional, Union
from urllib.parse import quote, urljoin, urlparse
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import requests
from dotenv import load_dotenv

from aimu._window import past_end, window, window_complaint
from aimu.rag.bm25 import bm25_scores
from aimu.events import EventSink, ModelTurnFinished, RunFinished
from aimu.models._internal.chat_state import TRUNCATED_STOP_REASONS

# The leaf module rather than `aimu.models`, whose package __init__ reaches back into `aimu.tools`.
from aimu.models._base.shared import ContextOverflowError, ModelNotInstalledError

# The leaf module rather than `aimu.agents`, for the reason the line above it gives: importing the
# package would force full execution of `aimu.agents` (Agent, OrchestratorAgent, SkillAgent, every
# workflow) while this module is itself mid-import as part of `aimu.tools.__init__`'s
# `from . import builtin`. The leaf imports nothing but `typing`, so there is no cycle here and no
# need for a TYPE_CHECKING guard, which matters: `_check_inbox` below needs the real class at
# runtime, and a guarded name is unresolvable there (and, contrary to what this comment used to
# claim, `get_type_hints` cannot resolve it either, since the import never runs).
from aimu.agents.inbox import Inbox
from aimu.agents._tool_loop import new_run_id
from aimu.tools.context import ToolContext
from aimu.tools.result import ToolResult

from . import _execute_python_worker
from ._documents import DocumentConversionError, html_to_markdown, pdf_to_markdown
from ._pages import OUTLINE_LIMIT, PageStore, chunks, outline
from .decorator import tool

if TYPE_CHECKING:
    # Annotation-only: importing aimu.models (or aimu.memory) here would run it while aimu.tools is mid-import.
    from collections.abc import Collection, Mapping

    from aimu.agents.agent import Agent
    from aimu.memory import DocumentStore
    from aimu.models import BaseModelClient, Model

_logger = logging.getLogger(__name__)

load_dotenv()
SEARXNG_BASE_URL = os.environ.get("SEARXNG_BASE_URL", "http://localhost:8080")


@tool
def echo(echo_string: str) -> str:
    """Returns echo_string."""
    return echo_string


_IANA_HINT = "Use an IANA name such as 'Asia/Tokyo' or 'America/New_York'."


def _resolve_zone(name: str) -> Optional[ZoneInfo]:
    """Returns the zone for an IANA key, or None if the key is unknown or malformed."""
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError, ValueError:
        return None


def _local_zone_key() -> Optional[str]:
    """Best-effort IANA key for the system's zone.

    The stdlib exposes no API for this, so read the TZ environment variable and then
    fall back to the path the /etc/localtime symlink points into. Returns None when
    neither yields a key (notably on Windows), in which case callers report the UTC
    offset and abbreviation alone rather than guessing a zone.
    """
    tz = os.environ.get("TZ")
    if tz:
        return tz

    parts = Path(os.path.realpath("/etc/localtime")).parts
    if "zoneinfo" in parts:
        return "/".join(parts[parts.index("zoneinfo") + 1 :])
    return None


# A wall-clock time a model is likely to emit for a tool that documents ISO 8601: an unpadded hour
# ("2026-08-11T5:00:00") and a 12-hour clock ("2026-08-11 5:00 PM") both fail `fromisoformat`, which
# wants a zero-padded 24-hour time. Both are unambiguous once the date is there, so parse them rather
# than spending a round trip teaching the model to reformat. A date is still required: this tool exists
# for times other than now, so inferring today's date would be a silent guess (that is what
# get_current_date_and_time is for).
_LOOSE_DATETIME = re.compile(
    r"""^(?P<date>\d{4}-\d{2}-\d{2})
        [T ]\s*
        (?P<hour>\d{1,2}):(?P<minute>\d{2})
        (?::(?P<second>\d{2}))?
        (?:\s*(?P<meridiem>[AaPp])\.?[Mm]\.?)?
        \s*(?P<offset>Z|z|[+-]\d{2}:?\d{2})?$""",
    re.VERBOSE,
)


def _parse_datetime(text: str) -> Optional[datetime.datetime]:
    """Parses an ISO-8601 timestamp, tolerating an unpadded hour and a 12-hour clock.

    Returns None when the text is not a timestamp at all, so the caller can return its
    teaching string. Normalizes to a strict ISO string and defers to ``fromisoformat``
    for the actual parse, so calendar validation stays in one place.
    """
    text = text.strip()
    try:
        return datetime.datetime.fromisoformat(text).replace(microsecond=0)
    except ValueError:
        pass

    match = _LOOSE_DATETIME.match(text)
    if match is None:
        return None

    hour = int(match["hour"])
    meridiem = (match["meridiem"] or "").lower()
    if meridiem:
        if not 1 <= hour <= 12:
            return None  # "13:00 PM" is a contradiction, not a time to guess at
        hour = 0 if hour == 12 else hour
        if meridiem == "p":
            hour += 12
    elif hour > 23:
        return None

    offset = (match["offset"] or "").replace("z", "Z")
    normalized = f"{match['date']}T{hour:02d}:{match['minute']}:{match['second'] or '00'}{offset}"
    try:
        return datetime.datetime.fromisoformat(normalized).replace(microsecond=0)
    except ValueError:
        return None


def _format_instant(moment: datetime.datetime, zone_key: Optional[str]) -> str:
    """Renders an aware datetime as an ISO-8601 timestamp annotated with zone and UTC."""
    offset = moment.strftime("%z")
    labels = []
    for label in (zone_key, moment.tzname(), f"UTC{offset[:3]}:{offset[3:]}"):
        if label and label not in labels:
            labels.append(label)

    utc = moment.astimezone(datetime.timezone.utc).isoformat().replace("+00:00", "Z")
    return f"{moment.isoformat()} ({', '.join(labels)}; {utc})"


def _attach_zone(naive: datetime.datetime, zone: ZoneInfo, zone_key: str) -> tuple[datetime.datetime, Optional[str]]:
    """Attaches a zone to a wall-clock time, reporting any DST transition it lands on.

    ZoneInfo resolves both a nonexistent time (the spring-forward gap) and an ambiguous
    one (the fall-back overlap) silently, defaulting to fold=0. That silence is the very
    error a cross-zone calculation needs surfaced, so return a note alongside the result.
    A nonexistent time resolves to the instant ZoneInfo picks, so that a caller is never
    shown a wall-clock reading that did not occur.
    """
    attached = naive.replace(tzinfo=zone)

    resolved = attached.astimezone(datetime.timezone.utc).astimezone(zone)
    if resolved.replace(tzinfo=None) != naive:
        return resolved, (
            f"note: {naive.isoformat()} does not exist in {zone_key} (spring-forward gap); "
            f"interpreted as {resolved.isoformat()}"
        )

    if attached.replace(fold=1).utcoffset() != attached.utcoffset():
        return attached, (
            f"note: {naive.isoformat()} is ambiguous in {zone_key} (clocks repeat); "
            f"interpreted as the first occurrence, {attached.tzname()}"
        )
    return attached, None


@tool
def get_current_date_and_time(timezone: Optional[str] = None) -> str:
    """Returns the current date and time, with its UTC offset and timezone.

    Args:
        timezone: IANA timezone name (e.g. "Asia/Tokyo", "America/New_York") to report
            the time in. Omit for the local timezone.
    """
    if timezone is not None:
        zone = _resolve_zone(timezone)
        if zone is None:
            return f"Unknown timezone: '{timezone}'. {_IANA_HINT}"
        return _format_instant(datetime.datetime.now(zone).replace(microsecond=0), timezone)

    # Prefer building the time from the derived key so the reported zone and offset
    # always agree; astimezone() alone knows the offset but not which zone it is.
    key = _local_zone_key()
    zone = _resolve_zone(key) if key else None
    if zone is None:
        return _format_instant(datetime.datetime.now().astimezone().replace(microsecond=0), None)
    return _format_instant(datetime.datetime.now(zone).replace(microsecond=0), key)


@tool
def convert_time(datetime_str: str, from_timezone: str, to_timezone: str) -> str:
    """Converts a date and time from one timezone to another.

    Both timezones must be IANA names ("America/Los_Angeles"), not abbreviations ("PST")
    or spoken names ("Pacific Time"). Example call:
    convert_time("2026-08-11T05:00:00", "America/Los_Angeles", "Europe/Zurich").

    Handles daylight saving time, and flags times that a DST transition makes
    nonexistent or ambiguous.

    Args:
        datetime_str: Date and time, ISO 8601 preferred (e.g. "2026-11-02T15:00:00").
            A 12-hour clock and an unpadded hour are also accepted ("2026-11-02 3:00 PM").
            The date is required. If the time already carries a UTC offset, that offset
            is used and from_timezone is ignored.
        from_timezone: IANA timezone name the time is given in (e.g. "Europe/Berlin").
        to_timezone: IANA timezone name to convert to (e.g. "America/Denver").
    """
    parsed = _parse_datetime(datetime_str)
    if parsed is None:
        return (
            f"Could not parse '{datetime_str}'. Give a date and a time in ISO 8601 format, e.g. "
            f"'2026-11-02T15:00:00' (a 12-hour clock like '2026-11-02 3:00 PM' also works). "
            f"For the current time, call get_current_date_and_time instead."
        )

    source_zone = _resolve_zone(from_timezone)
    if source_zone is None:
        return f"Unknown timezone: '{from_timezone}'. {_IANA_HINT}"

    target_zone = _resolve_zone(to_timezone)
    if target_zone is None:
        return f"Unknown timezone: '{to_timezone}'. {_IANA_HINT}"

    notes = []
    if parsed.tzinfo is None:
        source, note = _attach_zone(parsed, source_zone, from_timezone)
        if note:
            notes.append(note)
        source_key = from_timezone
    else:
        offset = parsed.strftime("%z")
        notes.append(f"note: from_timezone ignored; input carried offset {offset[:3]}:{offset[3:]}")
        source = parsed
        source_key = None

    lines = [
        _format_instant(source, source_key),
        f"-> {_format_instant(source.astimezone(target_zone), to_timezone)}",
    ]
    return "\n".join(lines + notes)


_WMO_DESCRIPTIONS = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    77: "Snow grains",
    80: "Slight showers",
    81: "Moderate showers",
    82: "Violent showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


@tool
def get_weather(location: str) -> str:
    """Returns the current weather for a given location.

    Args:
        location: City name or coordinates (e.g. "London", "48.8566,2.3522").
    """
    try:
        # Resolve location name to coordinates via Open-Meteo geocoding
        coord_match = re.match(r"^(-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?)$", location)
        if coord_match:
            lat, lon = float(coord_match.group(1)), float(coord_match.group(2))
            city, country = location, ""
        else:
            geo = requests.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": location, "count": 1},
                timeout=10,
            )
            geo.raise_for_status()
            results = geo.json().get("results")
            if not results:
                return f"Location not found: {location}"
            lat = results[0]["latitude"]
            lon = results[0]["longitude"]
            city = results[0]["name"]
            country = results[0].get("country", "")

        response = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
            },
            timeout=10,
        )
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as e:
        return f"Error fetching weather: {e}"

    current = data["current"]
    desc = _WMO_DESCRIPTIONS.get(current["weather_code"], f"WMO code {current['weather_code']}")
    temp_c = current["temperature_2m"]
    feels_c = current["apparent_temperature"]
    humidity = current["relative_humidity_2m"]
    wind_kmph = current["wind_speed_10m"]
    location_str = f"{city}, {country}".strip(", ")
    return (
        f"{desc}, {temp_c}°C (feels like {feels_c}°C) in {location_str}. Humidity: {humidity}%, Wind: {wind_kmph} km/h."
    )


# What `calculate` evaluates, as an allowlist over Python's own syntax tree. It used to be
# `eval(expression, {"__builtins__": {}})`, which is not containment: an empty builtins dict still
# leaves every object's class reachable, and `().__class__.__base__.__subclasses__()` walks from there
# to `os`. Since `calculate` is in ALL_TOOLS, that was code execution for any caller, including every
# client of `python -m aimu.tools.mcp`. Walking the tree means nothing runs that is not listed here.
_CALCULATE_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_CALCULATE_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
# Integers are exact and unbounded, so `9**9**9` would hold the process for as long as it took to
# build a number of 370 million digits. The cap is checked before a power is computed and after every
# other step, and it sits under Python's own 4,300-digit limit on printing an int, so a result that
# passes it can always be returned.
_CALCULATE_MAX_BITS = 10_000
# `round` is the one allowed function whose cost hides inside the call: rounding an int to `ndigits`
# computes 10**-ndigits first, so `round(1, -10**8)` runs for minutes on two tiny arguments that no
# result check would ever see. Past a few hundred digits either way there is nothing left to round.
_CALCULATE_MAX_ROUND_DIGITS = 400


class _CalculateError(ValueError):
    pass


def _bounded_round(number, ndigits=None):
    if ndigits is not None and abs(ndigits) > _CALCULATE_MAX_ROUND_DIGITS:
        raise _CalculateError(
            f"round() accepts ndigits between -{_CALCULATE_MAX_ROUND_DIGITS} and {_CALCULATE_MAX_ROUND_DIGITS}"
        )
    return round(number, ndigits)


_CALCULATE_NAMES = {
    "abs": abs,
    "round": _bounded_round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "log10": math.log10,
    "floor": math.floor,
    "ceil": math.ceil,
    "pi": math.pi,
    "e": math.e,
}


def _bounded(value):
    if isinstance(value, int) and value.bit_length() > _CALCULATE_MAX_BITS:
        raise _CalculateError("the result is too large (more than about 3,000 digits)")
    # A fractional power of a negative number is complex in Python: `(-8)**(1/3)` is not -2.
    if isinstance(value, complex):
        raise _CalculateError("the result is not a real number (a fractional power of a negative number?)")
    return value


def _evaluate_arithmetic(node: ast.AST):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.Name) and isinstance(_CALCULATE_NAMES.get(node.id), float):
        return _CALCULATE_NAMES[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _CALCULATE_UNARY_OPERATORS:
        return _bounded(_CALCULATE_UNARY_OPERATORS[type(node.op)](_evaluate_arithmetic(node.operand)))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitXor):
        # The one operator worth naming: a model writes `2^10` meaning a power, and Python reads it as
        # XOR and answers 8, a wrong number that looks exactly like a right one.
        raise _CalculateError("`^` is bitwise XOR in Python, not a power; write `**` (2**10 is 1024)")
    if isinstance(node, ast.BinOp) and type(node.op) in _CALCULATE_BINARY_OPERATORS:
        left = _evaluate_arithmetic(node.left)
        right = _evaluate_arithmetic(node.right)
        if isinstance(node.op, ast.Pow) and isinstance(left, int) and isinstance(right, int):
            if abs(left) > 1 and left.bit_length() * right > _CALCULATE_MAX_BITS:
                raise _CalculateError("the result is too large (more than about 3,000 digits)")
        return _bounded(_CALCULATE_BINARY_OPERATORS[type(node.op)](left, right))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and callable(_CALCULATE_NAMES.get(node.func.id))
        and not node.keywords
    ):
        arguments = [_evaluate_arithmetic(argument) for argument in node.args]
        return _bounded(_CALCULATE_NAMES[node.func.id](*arguments))
    unsupported = ast.unparse(node)
    if len(unsupported) > 80:
        unsupported = unsupported[:77] + "..."
    raise _CalculateError(
        f"{unsupported!r} is not supported. Use numbers, + - * / // % **, parentheses, and "
        f"{', '.join(_CALCULATE_NAMES)}; use execute_python for anything else"
    )


@tool
def calculate(expression: str) -> str:
    """Evaluates an arithmetic expression and returns the result.

    Python arithmetic syntax: numbers, + - * / // % ** and parentheses. `**` is a power and `^` is
    not; `%` is the remainder, not a percentage (write 15% of 200 as 0.15 * 200). Also accepts the
    functions abs, round, min, max, sqrt, exp, log, log10, floor, ceil, and the constants pi and e.
    Nothing else: no variables, units, or other functions. Use execute_python for anything more.

    Args:
        expression: The expression to evaluate, e.g. "(1250 * 1.08) / 12" or "round(2**0.5, 4)".
    """
    try:
        return str(_evaluate_arithmetic(ast.parse(expression, mode="eval").body))
    except SyntaxError as e:
        return f"Error: could not parse the expression as arithmetic ({e.msg})"
    except OverflowError:
        return "Error: the result is too large to represent as a float"
    except Exception as e:
        return f"Error: {e}"


# Restricted-exec logic (the shared "run this code, capture stdout + last expression"
# behavior for both execute_python backends) lives in the dependency-free
# _execute_python_worker leaf module -- see its docstring for why the subprocess
# backend can't just `import aimu.tools.builtin` in the child. Re-exported here mainly
# so existing callers/tests that reached for `_SANDBOX_ALLOWLIST` on this module still
# find it.
_SANDBOX_ALLOWLIST = _execute_python_worker.SANDBOX_ALLOWLIST


@tool
def execute_python_in_process(code: str) -> str:
    """Execute Python code in this process and return its output. Explicit opt-in.

    NOT A SECURITY BOUNDARY: this is isolation, not containment, and weaker isolation
    than `execute_python` (the default execute-code tool) -- code here shares this
    process's memory, imports, and environment variables (including any API keys sitting
    in os.environ), a hang blocks this process indefinitely, and a crash takes it down
    too. It runs with restricted builtins and an import allowlist, which stops accidents,
    not a determined attempt: a one-line expression reaches `subprocess.Popen` through the
    type hierarchy, and the filesystem through an allowlisted module's transitive
    attributes. Use this only for trusted code where the subprocess startup cost of
    `execute_python` matters; gate it with `tool_approval` otherwise, and reach for a
    container when you need real containment.

    Captures stdout and the value of the last expression. Pre-imports math, statistics,
    json, re, itertools, functools, datetime, zoneinfo, and numpy/pandas/scipy/matplotlib
    when installed.

    Args:
        code: Python code to execute.
    """
    return _execute_python_worker.run_restricted(code)


_EXECUTE_PYTHON_TIMEOUT_S = 10
# RLIMIT_AS caps the child's total address space. Genuinely enforced on Linux;
# best-effort elsewhere (macOS/XNU refuses to lower it at all -- confirmed
# independently via a plain shell's `ulimit -v`, so this is a platform limitation, not
# a bug here -- and Windows has no rlimit mechanism to speak of). See
# _build_execute_python_worker_source(): the child sets this itself, inside a
# try/except that reports failure back over stderr rather than raising, so a platform
# that can't enforce it degrades to "no cap" instead of refusing to run at all.
_EXECUTE_PYTHON_MEMORY_LIMIT_BYTES = 512 * 1024 * 1024
_EXECUTE_PYTHON_OUTPUT_LIMIT_BYTES = 20_000

# A private, unlikely-to-collide marker: written to the child's stderr by the rlimit
# try/except in the worker source when the memory cap could not be applied. The parent
# strips it out of the visible error text and turns it into a one-time logging warning
# (_warn_once_execute_python) instead of a docstring nobody reads at runtime.
_MEMORY_CAP_UNAVAILABLE_MARKER = "__AIMU_EXECUTE_PYTHON_MEMORY_CAP_UNAVAILABLE__"

# The directory this module lives in, baked in as a literal at import time. The worker
# script inserts it at the front of the child's sys.path so `import _execute_python_worker`
# resolves there directly -- independent of PYTHONPATH, site-packages, or the child's
# cwd (a throwaway temp directory), all of which the scrubbed environment and isolated
# cwd would otherwise break for a PYTHONPATH-based install or an unbuilt source checkout.
_EXECUTE_PYTHON_WORKER_DIR = str(Path(__file__).resolve().parent)


def _build_execute_python_worker_source() -> str:
    """Build the ``-c`` script for the execute_python child.

    Sets the memory cap as the very first thing the child does, before importing
    anything (including the allowlisted third-party modules `run_restricted` preloads,
    which are exactly the kind of heavy allocation the cap exists to bound) -- and
    never imports the `aimu` package (see `_execute_python_worker`'s module docstring).
    """
    limit = _EXECUTE_PYTHON_MEMORY_LIMIT_BYTES
    return (
        "import sys\n"
        f"sys.path.insert(0, {_EXECUTE_PYTHON_WORKER_DIR!r})\n"
        "try:\n"
        "    import resource\n"
        f"    resource.setrlimit(resource.RLIMIT_AS, ({limit}, {limit}))\n"
        "except Exception:\n"
        f"    sys.stderr.write({_MEMORY_CAP_UNAVAILABLE_MARKER + chr(10)!r})\n"
        "import _execute_python_worker\n"
        "sys.stdout.write(_execute_python_worker.run_restricted(sys.stdin.read()))\n"
    )


_EXECUTE_PYTHON_WORKER_SOURCE = _build_execute_python_worker_source()

# Environment variables passed through to the execute_python child. Everything else in
# this process's os.environ -- API keys included -- is deliberately left behind; only
# what the interpreter and the allowlisted libraries need to start is kept. Notably
# absent on purpose: PYTHONPATH. The child never needs it (see _EXECUTE_PYTHON_WORKER_DIR
# above), and leaving it out narrows the environment further.
_EXECUTE_PYTHON_ENV_ALLOWLIST = (
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "SYSTEMROOT",
    "SystemRoot",
    "COMSPEC",
    "TEMP",
    "TMP",
    "PYTHONIOENCODING",
)


def _execute_python_env() -> dict:
    """A minimal environment for the execute_python child: enough to start Python and
    import the allowlisted libraries, nothing else. This process's environment
    variables -- API keys included -- are never passed through. (Credentials living in
    *files* -- a `.env`, `~/.aws/credentials`, and so on -- are a different story; see
    `execute_python`'s docstring.)
    """
    return {name: value for name in _EXECUTE_PYTHON_ENV_ALLOWLIST if (value := os.environ.get(name)) is not None}


# What a command's environment adds to execute_python's allowlist. A Python snippet needs
# an interpreter to start; a command needs to look like it is running in a shell, which is
# a slightly larger set and a deliberately small one. Still absent, and the reason this is
# an allowlist rather than a denylist of secret-looking names: everything else in this
# process's environment, API keys included. `run_command("env")` therefore cannot lift a
# credential into a model's context.
_COMMAND_ENV_ALLOWLIST = _EXECUTE_PYTHON_ENV_ALLOWLIST + (
    "SHELL",
    "TERM",
    "TZ",
    "USER",
    "LOGNAME",
)


def _command_env(passthrough: tuple[str, ...] = ()) -> dict:
    """The environment for a `run_command` child: the allowlist, plus names the host asked for.

    *passthrough* is how a capability stays real without the default being unsafe. A host
    that wants `gh` or `git push` over ssh to work names `GH_TOKEN` or `SSH_AUTH_SOCK`
    itself (see `make_command_tool`); nothing here guesses that a variable is wanted, so
    naming one does not admit its neighbors. A name that is unset produces no key at all,
    rather than an empty-string value, since `SSH_AUTH_SOCK=""` misleads ssh in a way a
    missing variable does not.
    """
    names = _COMMAND_ENV_ALLOWLIST + tuple(passthrough)
    return {name: value for name in names if (value := os.environ.get(name)) is not None}


_execute_python_warned: set = set()


def _warn_once_execute_python(message: str) -> None:
    """Log *message* at WARNING the first time only.

    Mirrors `_ChatStateMixin._warn_once` (aimu/models/_internal/chat_state.py), which
    exists for the same reason: repeating the same warning on every call in an agent
    loop would just be noise. This is a module-level set rather than an instance
    attribute because `execute_python` is a plain function, not a client with `self`
    to hold the "have I warned" state.
    """
    if message in _execute_python_warned:
        return
    _execute_python_warned.add(message)
    _logger.warning(message)


def _strip_memory_cap_marker(stderr_text: str) -> str:
    """Remove the memory-cap-unavailable marker from *stderr_text* if present, firing a
    one-time discoverable warning first. Previously this failure was swallowed by a
    bare `except: pass` with the degradation documented only in a private docstring --
    discoverable by reading source, not by anyone actually running the tool.
    """
    if _MEMORY_CAP_UNAVAILABLE_MARKER in stderr_text:
        _warn_once_execute_python(
            "execute_python: could not apply the POSIX memory cap on this platform "
            "(RLIMIT_AS is not enforceable here); running without a memory cap. "
            "See execute_python's docstring."
        )
        stderr_text = stderr_text.replace(_MEMORY_CAP_UNAVAILABLE_MARKER + "\n", "")
        stderr_text = stderr_text.replace(_MEMORY_CAP_UNAVAILABLE_MARKER, "")
    return stderr_text


def _kill_process_group(proc: subprocess.Popen) -> None:
    """Kill *proc* and every process in its process group.

    `_run_supervised` launches every child with `start_new_session=True`, making it the
    leader of a new process group; anything it spawns (a backgrounded process a snippet
    or a shell command starts and does not wait for) inherits that same group unless it
    detaches into a session of its own. A plain `proc.kill()` reaches only the direct
    child, which is exactly how a "hard timeout" used to leave a backgrounded
    grandchild running indefinitely. SIGKILL is uncatchable, so this can't race the
    child's (or grandchild's) own exception handling.

    `os.killpg`/`os.getpgid` don't exist on Windows, so this falls back to killing just
    the direct child there: worse than a real process-group kill (a backgrounded
    grandchild can still be left running), but it's the same guarantee
    `subprocess.run(timeout=...)` gave before this moved to a hand-rolled `Popen`, and
    it keeps the timeout/cleanup path returning rather than raising `AttributeError`
    partway through.
    """
    killpg = getattr(os, "killpg", None)
    getpgid = getattr(os, "getpgid", None)
    if killpg is None or getpgid is None:
        proc.kill()
        return
    try:
        killpg(getpgid(proc.pid), signal.SIGKILL)
    except ProcessLookupError:
        pass  # already gone


def _read_capped(path: str, limit_bytes: int) -> str:
    """Read at most *limit_bytes* from the file at *path*, decoding leniently.

    Two properties this buys over the previous pipe-based ``capture_output=True`` +
    post-hoc truncation:

    - **Bounded parent memory.** Reading only a capped prefix, rather than the whole
      file, means an output bomb (`print('x' * 200_000_000)`) cannot inflate this
      process's own RSS the way buffering the full child output first did (743 MB of
      *parent* memory, observed, before the old truncation ever ran) -- the excess
      stays on disk in the temp directory, deleted with it.
    - **No `UnicodeDecodeError` escaping this tool.** `errors="replace"` means a
      snippet that writes raw/invalid bytes to stdout still returns a string, never an
      uncaught exception; the tool's contract is "a string, or an error string."

    Returns "" if *path* doesn't exist (e.g. the child never got far enough to create
    it).
    """
    try:
        total_size = os.path.getsize(path)
    except OSError:
        return ""
    with open(path, "rb") as f:
        data = f.read(limit_bytes)
    text = data.decode("utf-8", errors="replace")
    if total_size > limit_bytes:
        text = f"{text}\n[... truncated {total_size - limit_bytes} bytes]"
    return text


class _SupervisedRun(NamedTuple):
    """What `_run_supervised` learned about one child: how it ended, and what it wrote."""

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool


def _run_supervised(
    argv: list[str],
    *,
    stdin_data: Optional[bytes],
    cwd: Optional[str],
    env: dict,
    timeout_s: float,
    output_limit_bytes: int,
) -> _SupervisedRun:
    """Run *argv* as a supervised child, and return how it ended plus what it wrote.

    Shared by `execute_python` and `run_command` so the properties that were expensive
    to get right hold identically for both, rather than being reimplemented once per
    tool and drifting:

    - **No path out leaves the direct child alive.** `Popen.__exit__` reaps it on a normal
      return; timeout and any interruption (`KeyboardInterrupt`, a `CancelledError`
      surfacing through a RunHandle) additionally SIGKILL the whole process group before
      reaping, since a normal return gives the child every chance to exit on its own but a
      timeout and an interruption do not. A grandchild the child backgrounded is deliberately
      exempt on the normal-return path: see the "Output goes to files" bullet below, and
      `test_a_fast_command_that_backgrounds_something_is_not_a_false_timeout`.
    - **Output goes to files, not pipes.** `wait()` depends only on the direct child's
      exit, never on every process holding a copy of the stdout/stderr fds closing
      them, so a backgrounded grandchild inheriting those fds cannot hold a fast,
      successful run hostage.
    - **Bounded parent memory,** since only a capped prefix of each file is ever read.

    *cwd* of None means the runner's own temp directory. That is what `execute_python`
    wants (a throwaway working directory the snippet cannot pollute) and never what
    `run_command` wants, which resolves its own default to `os.getcwd()` before calling
    here. Each caller's absent value therefore means its own thing, and neither has to
    know the other's.

    *stdin_data* of None gives the child `DEVNULL` rather than an open pipe, so a
    command that reads stdin sees EOF at once instead of blocking until the timeout.
    """
    with tempfile.TemporaryDirectory(prefix="aimu-supervised-") as tmpdir:
        stdout_path = os.path.join(tmpdir, "stdout.txt")
        stderr_path = os.path.join(tmpdir, "stderr.txt")
        timed_out = False

        with (
            open(stdout_path, "wb") as stdout_f,
            open(stderr_path, "wb") as stderr_f,
            subprocess.Popen(  # noqa: S603
                argv,
                stdin=subprocess.PIPE if stdin_data is not None else subprocess.DEVNULL,
                stdout=stdout_f,
                stderr=stderr_f,
                cwd=tmpdir if cwd is None else cwd,
                env=env,
                start_new_session=True,
            ) as proc,
        ):
            # Everything from here to the end of the `with` runs under one guard: once the
            # child exists, no path out of this block -- normal, exceptional, or
            # interrupted -- may leave it alive. Feeding stdin is inside it too, because an
            # interruption during the write or the close is just as capable of orphaning a
            # child that is already running (and `Popen.__exit__` will not save us: its
            # KeyboardInterrupt branch waits only ~0.25s on the assumption the SIGINT
            # already reached the child, which is false once the child has its own group).
            try:
                if stdin_data is not None:
                    try:
                        proc.stdin.write(stdin_data)
                        # stdin is buffered: a payload smaller than the buffer (8 KiB through
                        # Python 3.13, 128 KiB from 3.14) reaches the pipe only when flushed.
                        # Flushing here keeps the EPIPE below and leaves close() nothing to
                        # flush into a child the interrupt path has since killed.
                        proc.stdin.flush()
                    except BrokenPipeError:
                        # The child exited before reading its input. Not an interruption:
                        # fall through to the normal path, where its output and exit code
                        # explain why.
                        pass
                    finally:
                        # After a failed flush, close() retries it and raises the same EPIPE.
                        with contextlib.suppress(BrokenPipeError):
                            proc.stdin.close()
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                _kill_process_group(proc)
                proc.wait()
                timed_out = True
            except BaseException:
                # Kill, then reap, then re-raise: a kill without the wait leaves a zombie.
                # Deliberately BaseException, not Exception: KeyboardInterrupt and
                # CancelledError are exactly the cases this exists for.
                _kill_process_group(proc)
                proc.wait()
                raise

        # stdout_f/stderr_f are closed by the `with` above and the child has exited, so
        # its writes are guaranteed flushed to disk. Read on the timeout path too: what a
        # command printed before it hung is usually the most useful thing about it.
        stdout_text = _read_capped(stdout_path, output_limit_bytes)
        stderr_text = _read_capped(stderr_path, output_limit_bytes)

    return _SupervisedRun(proc.returncode, stdout_text, stderr_text, timed_out)


@tool
def execute_python(code: str) -> str:
    """Execute Python code in a fresh subprocess and return its output.

    NOT A SECURITY BOUNDARY: this is isolation, not containment. Running the code in a
    subprocess buys a hard timeout (an in-process exec could hang this process forever)
    and crash isolation (an ordinary crash or early exit in the code brings down only
    the child -- though nothing stops the code from reaching back out and taking this
    process down anyway, e.g. `os.kill(os.getppid(), signal.SIGKILL)`, since process
    signalling isn't confined any more than the filesystem is; see below). It also buys
    no mutation of this process's imports or global state, a memory cap on Linux
    (best-effort on other POSIX platforms, absent on Windows -- a one-time warning is logged
    if the cap can't be applied, rather than failing silently), and no access to
    this process's environment variables: `ANTHROPIC_API_KEY` and anything else set
    there is invisible to the child.

    That last point is about *environment variables specifically*, not credentials in general.
    It does not confine filesystem or network access: the child runs as the
    same user and can read, write, and make requests exactly as this process can, which
    means a `.env` file, `~/.aws/credentials`, `~/.config/gh/hosts.yml`, or any other
    credential sitting on disk is exactly as readable to the child as to this process's
    own user account. Treat any code reaching this tool as code you have chosen to run;
    gate it with `tool_approval` for untrusted callers, and reach for a container when
    you need real containment.

    The child also runs with restricted builtins and an import allowlist, the same
    accident guard `execute_python_in_process` uses (stops accidents, not a determined
    attempt) -- kept identical between both backends so switching between them changes
    only where the code runs, not what it's allowed to do.

    Captures stdout and the value of the last expression. Pre-imports math, statistics,
    json, re, itertools, functools, datetime, zoneinfo, and numpy/pandas/scipy/matplotlib
    when installed. For trusted code where the subprocess startup cost matters, see
    `execute_python_in_process` (same disclosed limits, weaker isolation).

    Args:
        code: Python code to execute.
    """
    run = _run_supervised(
        [sys.executable, "-c", _EXECUTE_PYTHON_WORKER_SOURCE],
        stdin_data=code.encode("utf-8"),
        cwd=None,  # the runner's temp directory: a throwaway cwd for the snippet
        env=_execute_python_env(),
        timeout_s=_EXECUTE_PYTHON_TIMEOUT_S,
        output_limit_bytes=_EXECUTE_PYTHON_OUTPUT_LIMIT_BYTES,
    )
    if run.timed_out:
        return f"Error: execution timed out after {_EXECUTE_PYTHON_TIMEOUT_S}s"

    stderr_text = _strip_memory_cap_marker(run.stderr)
    if run.exit_code != 0:
        detail = stderr_text.strip() or f"exit code {run.exit_code}"
        return f"Error: subprocess exited abnormally ({detail})"

    return run.stdout


_COMMAND_TIMEOUT_DEFAULT_S = 30
# A ceiling rather than a fixed duration: a model that knows it is running a test suite can
# ask for four minutes, and no model can ask for forever. 10s (execute_python's constant)
# would make the obvious use of this tool impossible.
_COMMAND_TIMEOUT_MAX_S = 600
# Same value as execute_python's cap today, kept under its own name so the two tiers can
# diverge later without a rename: this is the combined budget across stdout and stderr
# (see _cap_combined_output), where execute_python's is a per-stream one.
_COMMAND_OUTPUT_LIMIT_BYTES = _EXECUTE_PYTHON_OUTPUT_LIMIT_BYTES


def _shell_argv(command: str) -> list[str]:
    """The argv that hands *command* to a shell.

    Spelled out rather than passing `shell=True`, which would do this platform dispatch in
    less code: which shell interpreted a command decides what `&&`, quoting, and `$VAR`
    meant, so it is worth being able to read it here rather than inferring it from
    `subprocess`'s own rules. `/bin/sh` specifically, not `$SHELL`: a tool whose behavior
    changed with the user's login shell would be reproducible nowhere.
    """
    if os.name == "nt":
        return [os.environ.get("COMSPEC", "cmd.exe"), "/c", command]
    return ["/bin/sh", "-c", command]


def _truncate_text_to_bytes(text: str, encoded: bytes, budget: int) -> str:
    """Cut *text* (already available as *encoded*) to *budget* bytes, marking it if it shrank.

    Decodes with ``errors="replace"`` because *budget* can land mid-codepoint; the marker
    matches ``_read_capped``'s wording so a reader sees one consistent shape for "there was
    more than this" regardless of which cap produced it.
    """
    if len(encoded) <= budget:
        return text
    kept = encoded[:budget].decode("utf-8", errors="replace")
    return f"{kept}\n[... truncated {len(encoded) - budget} more bytes]"


def _cap_combined_output(stdout: str, stderr: str, limit_bytes: int) -> tuple[str, str]:
    """Trim *stdout* and *stderr* together to one shared byte budget.

    `_run_supervised` caps each stream independently (a property `execute_python` depends on
    and this function does not touch), so a command that writes near the cap to both streams
    can return roughly twice the documented limit. This is the other side of that call, where
    only `run_command` is affected: `execute_python` never reaches this function, since it
    returns stdout alone on success and capped stderr alone on failure.

    The budget splits evenly, except a stream that needs less than its half hands the
    difference to the other: a one-line stderr should not cost a talkative stdout half the
    budget, and a large stdout must not be able to push stderr out of the result entirely.
    """
    stdout_bytes = stdout.encode("utf-8")
    stderr_bytes = stderr.encode("utf-8")
    if len(stdout_bytes) + len(stderr_bytes) <= limit_bytes:
        return stdout, stderr

    half = limit_bytes // 2
    if len(stdout_bytes) <= half:
        stdout_budget, stderr_budget = len(stdout_bytes), limit_bytes - len(stdout_bytes)
    elif len(stderr_bytes) <= half:
        stderr_budget, stdout_budget = len(stderr_bytes), limit_bytes - len(stderr_bytes)
    else:
        stdout_budget = stderr_budget = half

    return (
        _truncate_text_to_bytes(stdout, stdout_bytes, stdout_budget),
        _truncate_text_to_bytes(stderr, stderr_bytes, stderr_budget),
    )


def _format_command_result(run: _SupervisedRun, timeout_s: float, limit_bytes: int) -> str:
    """Render a finished command for a model: how it ended, then what it wrote.

    The first line is always present, so the shape a model parses does not change with the
    outcome. Empty streams are omitted rather than shown as empty sections, and a command
    that wrote nothing at all says so, because a bare exit line reads like truncation.

    *limit_bytes* bounds stdout and stderr combined, via `_cap_combined_output`, rather than
    each stream separately: `_run_supervised` already caps each stream at *limit_bytes* on its
    own, so without this step a command writing near that cap to both streams would return
    close to double it.
    """
    header = f"Error: command timed out after {timeout_s:g}s" if run.timed_out else f"exit {run.exit_code}"
    stdout_text, stderr_text = _cap_combined_output(run.stdout, run.stderr, limit_bytes)
    sections = [header]
    if stdout_text.strip():
        sections.append(f"--- stdout ---\n{stdout_text.rstrip()}")
    if stderr_text.strip():
        sections.append(f"--- stderr ---\n{stderr_text.rstrip()}")
    if len(sections) == 1:
        sections.append("(no output)")
    return "\n".join(sections)


def make_command_tool(*, env_passthrough: tuple[str, ...] = ()) -> Callable:
    """Build a `run_command` whose child also sees the named environment variables.

    *env_passthrough* is what keeps the capability real without the default being unsafe.
    The child's environment is an allowlist with no API keys in it, which is what stops
    `run_command("env")` lifting a credential into a model's context, and which also makes
    `gh`, `ssh`, and `git push` over ssh fail. A host that wants one of those working names
    the variable it needs, typically from its own configuration, so the allowance is the
    user's to grant rather than this library's to assume.

    `builtin.compute`'s `run_command` is this factory called with no arguments, rather than
    a separately defined twin. `@tool` freezes the docstring into `__tool_spec__` at
    decoration time, so a closure with no docstring reaches a model with an empty
    description and a `__doc__` assigned afterwards never lands; one definition is the only
    way to keep one security disclosure.
    """
    if isinstance(env_passthrough, str):
        # tuple("GH_TOKEN") is ('G', 'H', '_', 'T', 'O', 'K', 'E', 'N'), none of which is set,
        # so a caller who meant one variable and passed a bare string would get a tool that
        # silently admits nothing rather than an error at the call that misconfigured it.
        raise TypeError(f"env_passthrough must be a tuple of variable names, not a bare string: {env_passthrough!r}.")

    @tool
    def run_command(command: str, cwd: str = "", timeout: int = _COMMAND_TIMEOUT_DEFAULT_S) -> str:
        """Run a unix command through a shell and return its exit code and output.

        NOT A SECURITY BOUNDARY: this is isolation, not containment, in exactly the sense
        `execute_python`'s docstring means it, and with one fewer step in between. The command
        runs as the same user this process does, so it reads, writes, and makes network
        requests exactly as this process can. A `.env` file, `~/.aws/credentials`, or
        `~/.config/gh/hosts.yml` is as readable to it as to this user's own account. Process
        signalling is not confined either: `kill -9` against this process's own pid is one
        command away. Treat anything reaching this tool as a command you have chosen to run,
        gate it with `tool_approval` for untrusted callers, and reach for a container when you
        need real containment.

        What the subprocess does buy: a hard timeout, so a hung command cannot hang this
        process; a process-group kill, so a command that backgrounds something does not leave
        it running after that timeout; crash isolation; and no access to this process's
        environment variables, so `ANTHROPIC_API_KEY` and anything else set there is invisible
        unless a host passed the name through deliberately (see `make_command_tool`). Note what
        that last one is not: it is about environment variables specifically, not credentials
        in general, which is what the paragraph above is about.

        Unlike `execute_python`, there is no memory cap. A 512 MB address-space limit would
        break compilers and test suites, and imposing one on a shell child needs `preexec_fn`,
        which is neither portable nor safe alongside threads.

        A nonzero exit is reported, not treated as a failure to be summarized away: `pytest`
        exits 1 with the answer on stdout, and `git diff --exit-code` exits 1 to mean "yes,
        there is a diff". Output is capped, stdout and stderr are labelled separately, and a
        command killed by its timeout still returns whatever it printed first.

        A command that backgrounds something returns as soon as the shell itself exits, not
        when the backgrounded work finishes: `run_command("./build.sh > log 2>&1 &")` can
        report `exit 0` and `(no output)` within milliseconds while the build keeps running.
        Only a run still alive at the timeout gets its whole process group killed; a fast
        return neither waits for nor cleans up anything left running in the background, and if
        that background process did not redirect its own output somewhere durable, it was
        inheriting this call's capture files, in a temp directory already deleted by the time
        you read the answer.

        Args:
            command: The command line to run. Interpreted by /bin/sh, so pipes, redirects,
                globs, and && work (on Windows, by COMSPEC instead, where quoting and glob
                rules differ).
            cwd: Directory to run in; a leading ~ means the home directory. Defaults to this
                process's working directory.
            timeout: Seconds to allow, clamped to 600.
        """
        # The shell expands a ``~`` inside *command*, but *cwd* never reaches a shell, so it
        # is expanded here, the same way the filesystem tools expand theirs.
        cwd = os.path.expanduser(cwd)
        if cwd and not os.path.isdir(cwd):
            return f"Error: working directory does not exist: {cwd}"

        timeout_s = max(1, min(int(timeout), _COMMAND_TIMEOUT_MAX_S))
        result = _run_supervised(
            _shell_argv(command),
            stdin_data=None,
            cwd=cwd or os.getcwd(),
            env=_command_env(tuple(env_passthrough)),
            timeout_s=timeout_s,
            output_limit_bytes=_COMMAND_OUTPUT_LIMIT_BYTES,
        )
        return _format_command_result(result, timeout_s, _COMMAND_OUTPUT_LIMIT_BYTES)

    return run_command


#: The command tool AIMU's own groups carry: no environment passthrough, so nothing beyond the
#: allowlist reaches a command. A host wanting more calls `make_command_tool` itself.
#: No `::: aimu.tools.builtin.run_command` directive in the API reference: this is a module
#: attribute rather than a `def`, so griffe resolves it as `Kind.ATTRIBUTE` with no docstring,
#: and the directive would render an empty stub. `docs/reference/api/tools.md` documents it
#: through `make_command_tool`'s directive instead.
run_command = make_command_tool()


# Publication timestamps hide in machine-readable HTML that html_to_markdown's
# _NON_CONTENT_TAGS drops outright (<head>, and so <meta> along with it) or in attributes
# that are not text either way (<time datetime>). These patterns recover them in priority
# order: <meta> tags (either attribute ordering), JSON-LD datePublished, then <time>. The
# matched value is usually ISO 8601.
_META_DATE_KEYS = r"article:published_time|datePublished|pubdate|publishdate|date|dc\.date|sailthru\.date"
_PUBLISH_DATE_PATTERNS = [
    rf'<meta[^>]+(?:property|name)=["\'](?:{_META_DATE_KEYS})["\'][^>]*\bcontent=["\']([^"\']+)["\']',
    rf'<meta[^>]+\bcontent=["\']([^"\']+)["\'][^>]*(?:property|name)=["\'](?:{_META_DATE_KEYS})["\']',
    r'"datePublished"\s*:\s*"([^"]+)"',
    r'<time[^>]+datetime=["\']([^"\']+)["\']',
]


def _extract_publish_date(html: str) -> str:
    """Best-effort publication timestamp from raw article HTML.

    Checks <meta> tags, JSON-LD ``datePublished``, and ``<time datetime=...>`` in
    priority order. Returns the raw date string (usually ISO 8601) or "" if none found.
    """
    for pattern in _PUBLISH_DATE_PATTERNS:
        match = re.search(pattern, html, re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return ""


_DEFAULT_USER_AGENT = "Mozilla/5.0 (compatible; aimu-tools/1.0)"

# Raw markup costs several times the tokens of the text it carries, so the per-call window
# stays fixed and ``offset`` is the way to the rest, rather than a caller-raisable cap that
# invites swallowing a whole page of it.
_HTML_WINDOW_CHARS = 20000


# ---- Windowed reads ----------------------------------------------------------
#
# The window, the marker, and the argument complaints live in ``aimu._window``, shared with
# the document MCP server in ``aimu.memory``. They are aliased to private names here because
# that is what every call site below already reads as, and because they are not part of this
# module's public tool surface.

_window = window
_window_complaint = window_complaint
_past_end = past_end


def _truncate(text: str, limit: int) -> str:
    """Cap *text* at *limit* characters, appending a marker when it was cut.

    For output that cannot be paged rather than merely capped: ``submit_form``'s response
    body is the result of a request that may have written something, so continuing the read
    would mean submitting the form again. Everything a caller can safely re-read instead
    uses ``_window``.
    """
    if limit is None or len(text) <= limit:
        return text
    dropped = len(text) - limit
    return f"{text[:limit]}\n[... truncated {dropped} chars]"


def _request(
    url: str,
    *,
    session=None,
    timeout: int = 15,
    method: str = "GET",
    user_agent: Optional[str] = _DEFAULT_USER_AGENT,
    **request_kwargs,
):
    """Issue an HTTP request and return the raw ``requests.Response``, whatever its status.

    Uses *session* (preserving cookies) when given, else a module-level request.
    ``request_kwargs`` forwards ``params`` / ``data`` / ``json`` / ``stream`` to the
    underlying call. Raises ``requests.RequestException`` only on *transport* failures
    (DNS, refused, timeout); an HTTP error status comes back as a response for the caller
    to report. ``_fetch_html`` is the raising wrapper the read tools want.

    *user_agent* is sent as a per-request header, which requests gives precedence over a
    session's own headers. Pass ``None`` to send none, leaving a caller-supplied session's
    ``User-Agent`` in charge.
    """
    requester = session or requests
    headers = {"User-Agent": user_agent} if user_agent else {}
    return requester.request(method, url, headers=headers, timeout=timeout, **request_kwargs)


def _fetch_html(url: str, **kwargs):
    """``_request``, raising on an HTTP error status as well as a transport failure.

    What the read tools want: a 404 page's body is noise, so there is nothing to report
    but the status. The submit tools call ``_request`` directly instead, because a 422's
    body is the validation detail the model needs in order to fix its next attempt.
    """
    response = _request(url, **kwargs)
    response.raise_for_status()
    return response


# The statuses that carry a Location, split by what they do to the request being redirected.
# 307/308 replay the method and body; the older three downgrade a POST to a bodyless GET, which
# is what requests and every browser do.
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_BODY_DROPPING_REDIRECTS = frozenset({301, 302, 303})

# How many same-host hops a submit will follow. Far below requests' default of 30 because a
# submission that wanders is not a submission a model should keep chasing; the cap is reported.
_MAX_SUBMIT_REDIRECTS = 5


def _submit_request(url: str, **kwargs) -> tuple:
    """``_request`` for a submitting verb, following only **same-host** redirects.

    Returns ``(response, note)``, where *note* explains an unfollowed redirect and is ``""``
    when there was nothing to explain.

    Why this exists rather than letting requests follow the chain: a 307 or 308 replays the
    method *and the body*, so an allowlisted host answering with one would re-POST the whole
    payload to a host the model never named and no ``tool_approval`` policy ever saw --
    a body-exfiltration channel invisible to a gate that only sees the URL the model chose.
    (requests does strip ``Authorization`` across hosts, so the credential is not the leak; the
    payload is.) Refusing the hop and reporting it puts the new host back in front of the
    approval gate, because reaching it now takes a fresh tool call the policy sees.

    Same-host hops are followed, which is what keeps the login flow working in one call: POST
    credentials, server sets a cookie and 302s to a landing page on the same site.

    Each hop goes through ``_request``, so the session, timeout, and ``user_agent`` header are
    resolved in exactly one place rather than restated here.
    """
    body = dict(kwargs)
    connection = {key: body.pop(key) for key in ("session", "timeout", "user_agent") if key in body}
    current_url, current_method = url, body.pop("method", "POST")

    for _ in range(_MAX_SUBMIT_REDIRECTS):
        response = _request(current_url, method=current_method, allow_redirects=False, **connection, **body)
        location = response.headers.get("Location")
        if response.status_code not in _REDIRECT_STATUSES or not location:
            return response, ""

        target = urljoin(current_url, location)
        if urlparse(target).hostname != urlparse(current_url).hostname:
            return response, (
                f"Not followed: this redirects to {target} on a different host. Nothing was sent "
                "there. Submit to that URL directly if you intend to."
            )

        current_url = target
        if response.status_code in _BODY_DROPPING_REDIRECTS:
            current_method = "GET"
            body.pop("json", None)
            body.pop("data", None)

    return response, (
        f"Not followed: stopped after {_MAX_SUBMIT_REDIRECTS} redirects, all on this host. "
        "The last one is reported above; submit to a specific URL if you know which you want."
    )


def _format_response(response, limit: int, note: str = "") -> str:
    """Render a submitted request's outcome: status, final URL, body, and any *note*.

    Shared by ``submit_form`` and ``submit_json`` so the two cannot drift on what an
    exchange looks like. The body is capped with ``_truncate`` rather than ``_window``
    because continuing the read would mean submitting the request again. *note* carries an
    unfollowed redirect (see ``_submit_request``) and leads, since it explains why the status
    below it is a 3xx rather than the outcome the model was expecting.
    """
    head = f"Status: {response.status_code}\nURL: {response.url}"
    if note:
        head = f"{head}\n{note}"
    return f"{head}\n\n{_truncate(response.text, limit)}"


# What get_web_content will read off the wire before giving up. requests.get pulls an
# entire body into memory before any caller inspects it, so without this a 500 MB file
# behind a URL is a 500 MB allocation regardless of what the tool returns. Beside
# _COMMAND_OUTPUT_LIMIT_BYTES rather than exposed as a tool parameter: it protects this
# process, not the model's context, and the model has no basis on which to raise it.
_WEB_CONTENT_LIMIT_BYTES = 10 * 1024 * 1024

# Read in 64 KB chunks: small enough that the cap is enforced long before the excess is
# allocated, large enough that a normal page is one or two iterations.
_WEB_CONTENT_CHUNK_BYTES = 64 * 1024

_PDF_MAGIC = b"%PDF-"

_HTML_CONTENT_TYPES = ("text/html", "application/xhtml+xml")

# Textual formats that do not start with "text/" but are not the binary-laundered-as-text
# failure this tool exists to prevent: JSON and the XML feed formats are structured text,
# not bytes, and an agent doing research routinely meets a JSON API or an RSS feed.
# Accepted exactly for the two bare types, and by suffix for every vendor/format variant of
# either (RSS, Atom, and any future "+json" or "+xml" media type) without enumerating them
# one by one.
_TEXTUAL_NON_TEXT_CONTENT_TYPES = ("application/json", "application/xml")
_TEXTUAL_NON_TEXT_SUFFIXES = ("+json", "+xml")


class _BodyTooLarge(Exception):
    """A response body exceeded ``_WEB_CONTENT_LIMIT_BYTES``.

    Carries the numbers the tool's message needs, so the limit is stated once here and
    phrased once at the call site.
    """

    def __init__(self, limit: int, size: str):
        super().__init__(f"body exceeds {limit} bytes")
        self.limit = limit
        self.size = size


def _read_capped_body(response) -> bytes:
    """The response body, refusing rather than truncating past the cap.

    Refusing is the point: a half-read PDF does not parse, and a half-read HTML page
    silently loses content, which is the failure mode this tool exists to remove. The
    read stops at the cap instead of reading everything and checking afterwards, since
    not allocating the rest is the whole reason the cap exists.
    """
    chunks: list[bytes] = []
    total = 0
    for chunk in response.iter_content(chunk_size=_WEB_CONTENT_CHUNK_BYTES):
        if not chunk:
            continue
        chunks.append(chunk)
        total += len(chunk)
        if total > _WEB_CONTENT_LIMIT_BYTES:
            # Report what was actually read, not ``Content-Length``: that header describes
            # the encoded (e.g. gzipped) body while ``iter_content`` yields decoded bytes, so
            # for a compressed over-cap response the two numbers disagree, and a message built
            # from the header can claim a size smaller than the very limit it says was
            # exceeded. "read so far" also says plainly that this is a partial count, not a
            # total the read never reached.
            raise _BodyTooLarge(_WEB_CONTENT_LIMIT_BYTES, f"{total} bytes read so far")
    return b"".join(chunks)


def _declared_size(response, body: bytes) -> str:
    """A size phrase that never claims to be a total it cannot know.

    ``Content-Length`` when the response declares one, otherwise the length of *body*,
    said as a read count so a reader is not told a partial figure is the whole. Used for
    the unsupported-type message, where the body was read to completion (or is small
    enough that it was), so ``Content-Length`` is a trustworthy answer rather than a
    stand-in for a partial read; the cap's own refusal states its read count directly
    instead, since that path stops mid-body and never has a size to trust.
    """
    declared = response.headers.get("content-length")
    if declared:
        return f"{declared} bytes"
    return f"{len(body)} bytes read"


def _classify(response, body: bytes) -> str:
    """Which converter a fetched response wants: ``html``, ``pdf``, ``text``, or ``unsupported``.

    ``Content-Type`` first, magic bytes second, because the header is the half that
    lies: a PDF served as ``application/octet-stream`` is common enough that trusting
    the header alone is what let binary reach a model as text in the first place.
    """
    content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
    # An HTML content type does not get to override a body that is demonstrably a PDF: a
    # server stamping text/html on everything is exactly the case the magic-byte check
    # below exists for, and letting the header win here would launder that PDF as Markdown.
    if content_type in _HTML_CONTENT_TYPES and not body.startswith(_PDF_MAGIC):
        return "html"
    if body.startswith(_PDF_MAGIC) or content_type == "application/pdf":
        return "pdf"
    if content_type.startswith("text/"):
        return "text"
    if content_type in _TEXTUAL_NON_TEXT_CONTENT_TYPES or content_type.endswith(_TEXTUAL_NON_TEXT_SUFFIXES):
        return "text"
    return "unsupported"


class _FormExtractor(HTMLParser):
    """Collects ``<form>`` elements and their fields from raw HTML.

    Each form is a dict with ``action``, ``method``, and ``fields`` (a list of
    ``{"name", "type", "value"}`` dicts). ``type=hidden`` inputs are kept so CSRF
    tokens surface for re-submission. ``<select>`` and ``<textarea>`` are recorded as
    fields with types ``"select"`` / ``"textarea"``.
    """

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.forms: list[dict] = []
        self._current: Optional[dict] = None

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        if tag == "form":
            self._current = {
                "action": attr.get("action", ""),
                "method": (attr.get("method") or "GET").upper(),
                "fields": [],
            }
        elif tag in ("input", "select", "textarea") and self._current is not None:
            field_type = "input" if tag == "input" else tag
            self._current["fields"].append(
                {
                    "name": attr.get("name", ""),
                    "type": attr.get("type", field_type),
                    "value": attr.get("value", ""),
                }
            )

    def handle_endtag(self, tag):
        if tag == "form" and self._current is not None:
            self.forms.append(self._current)
            self._current = None


def _parse_forms(html: str, base_url: str) -> list[dict]:
    """Parse forms from *html*, resolving each ``action`` against *base_url*."""
    extractor = _FormExtractor()
    extractor.feed(html)
    for form in extractor.forms:
        form["action"] = urljoin(base_url, form["action"]) if form["action"] else base_url
    return extractor.forms


def _format_forms(forms: list[dict]) -> str:
    """Render parsed forms as a model-readable text listing."""
    if not forms:
        return "No forms found on the page."
    lines = []
    for i, form in enumerate(forms):
        lines.append(f"Form {i}: {form['method']} {form['action']}")
        if not form["fields"]:
            lines.append("  (no fields)")
        for field in form["fields"]:
            name = field["name"] or "(unnamed)"
            value = f" = {field['value']!r}" if field["value"] else ""
            lines.append(f"  - {name} [{field['type']}]{value}")
    return "\n".join(lines)


class _FetchRefused(Exception):
    """A fetch that produced no document; ``str()`` is the sentence a tool returns to the model.

    Raised rather than returned so ``get_web_content`` and the page tools share one fetch and
    one set of refusals, each tool then deciding only what to do with a document it did get.
    """


def _fetch_document(url: str) -> str:
    """Fetch *url* and return all of it as Markdown or text, with no window applied.

    Raises:
        _FetchRefused: for a transport error, an oversized body, an unreadable media type, a PDF
            that will not convert, or a page with no text once its markup is stripped.
    """
    try:
        response = _fetch_html(url, stream=True)
        body = _read_capped_body(response)
    except requests.RequestException as e:
        raise _FetchRefused(f"Error fetching page: {e}") from e
    except _BodyTooLarge as e:
        raise _FetchRefused(
            f"This resource is too large to fetch: {e.size}, and the limit is {e.limit} bytes. "
            "Find a smaller version, or a page that summarizes it."
        )

    kind = _classify(response, body)
    if kind == "unsupported":
        media_type = response.headers.get("content-type", "").split(";")[0].strip()
        size = _declared_size(response, body)
        if not media_type:
            raise _FetchRefused(
                f"This URL's response declared no content type ({size}), so it cannot be read as "
                "text. Only HTML pages, PDFs, and textual content (plain text, JSON, or XML) are supported."
            )
        raise _FetchRefused(
            f"This URL returned {media_type} ({size}), which is not a web page or a document this "
            "tool can read as text. Only HTML pages, PDFs, and textual content (plain text, JSON, or XML) "
            "are supported."
        )

    if kind == "pdf":
        try:
            content = pdf_to_markdown(body)
        except DocumentConversionError as e:
            raise _FetchRefused(str(e)) from e
        return content

    # Decoded here rather than read from ``response.text``, which raises once
    # ``iter_content`` has consumed a streamed response. We prefer the charset the server
    # declared, and fall back to UTF-8 both when it declared none, when it declared one
    # Python does not recognize (bogus labels like "utf8mb4" are common in the wild, which
    # raises LookupError), and when the declared value is not a usable codec name at all
    # (TypeError); either way ``errors="replace"`` means a mislabeled page degrades instead
    # of failing outright.
    try:
        text = body.decode(response.encoding or "utf-8", errors="replace")
    except LookupError, TypeError:
        text = body.decode("utf-8", errors="replace")
    if kind == "text":
        return text

    content = html_to_markdown(text)
    if not content.strip():
        raise _FetchRefused(
            "This page has no readable text once its markup is stripped, which usually means it is "
            "JavaScript-rendered rather than server-rendered. Try get_webpage_html to see the raw markup."
        )
    published = _extract_publish_date(text)
    if published:
        content = f"Published: {published}\n\n{content}"
    return content


@tool
def get_web_content(url: str, max_chars: int = 20000, offset: int = 1) -> str:
    """Fetches a URL and returns its content as Markdown, for a web page or a document.

    Handles HTML pages, PDF documents, and any textual body: plain text, JSON, and XML
    (including feed formats like RSS and Atom). A page's publication timestamp is
    prepended as a "Published:" line when the page exposes one, and a PDF's text is
    marked with a "## Page N" heading per page so it can be cited.

    A response that declares no Content-Type, or declares one that is not text (an
    image, an archive, a video), is reported rather than returned: guessing "text" for
    an undeclared body is exactly how binary reached a model as noise before this tool
    existed.

    If the result says it was truncated, call again with the offset it names before
    drawing any conclusion from it: a partial document reads exactly like a complete one.
    Paging with offset is how a document larger than one window gets read whole. Each
    call re-fetches and re-converts the URL, so prefer a window large enough to answer
    the question over a walk through a long document in small steps.

    Args:
        url: The URL to retrieve.
        max_chars: Maximum characters to return (default 20000).
        offset: 1-indexed character to start reading from (default 1, the start).
    """
    complaint = _window_complaint(offset=offset, limit=max_chars, limit_name="max_chars", unit="character")
    if complaint:
        # Checked before the fetch: a bad window is not worth a network round trip.
        return complaint

    def windowed(content: str) -> str:
        if offset > len(content) and offset > 1:
            return _past_end(offset=offset, total=len(content), unit="character", describe=url)
        return _window(content, offset=offset, limit=max_chars, unit="character", tool="get_web_content")

    try:
        content = _fetch_document(url)
    except _FetchRefused as e:
        return str(e)
    return windowed(content)


@tool
def get_webpage_html(url: str, offset: int = 1) -> str:
    """Fetches a web page and returns its raw HTML markup (tags and all).

    Use this when you need to see the page structure, e.g. to locate links, attributes,
    or form markup. For readable article text instead, use ``get_web_content``. For inspecting
    and submitting forms with cookie/session persistence, use the tools from
    ``make_web_tools()``.

    Note: this fetches server-rendered HTML only; it does not execute JavaScript, so
    pages built client-side (SPAs) will return their pre-render markup. Markup is
    token-heavy, so the window per call is fixed; if the result says it was truncated,
    call again with the offset it names to continue. The form or link you are looking
    for is often past the first window of a real page's head and navigation.

    Args:
        url: The URL of the page to retrieve.
        offset: 1-indexed character to start reading from (default 1, the start).
    """
    complaint = _window_complaint(
        offset=offset, limit=_HTML_WINDOW_CHARS, limit_name="the HTML window", unit="character"
    )
    if complaint:
        return complaint
    try:
        response = _fetch_html(url)
    except requests.RequestException as e:
        return f"Error fetching page: {e}"
    if offset > len(response.text) and offset > 1:
        return _past_end(offset=offset, total=len(response.text), unit="character", describe=url)
    return _window(
        response.text,
        offset=offset,
        limit=_HTML_WINDOW_CHARS,
        unit="character",
        tool="get_webpage_html",
    )


@tool
def web_search(query: str, num_results: int = 5, time_range: str = "", categories: str = "") -> str:
    """Search the web using a SearXNG instance and return the top results.

    Each result includes its publication date when the search engine reports one
    (shown as a "Published:" line), useful for judging how recent an article is.

    Args:
        query: The search query string.
        num_results: Number of results to return (default 5).
        time_range: Optional recency filter, one of "day", "week", "month", or "year".
            Use "day" to restrict results to roughly the last 24 hours (best for fresh news).
        categories: Optional SearXNG category filter, e.g. "news" to restrict to news
            engines (which report publication dates far more reliably than general web
            engines). Comma-separated for multiple, e.g. "news,science".

    Set SEARXNG_BASE_URL env var to point to your SearXNG instance (or a .env file)
    (default: http://localhost:8080).
    """
    params = {"q": query, "format": "json"}
    if time_range:
        params["time_range"] = time_range
    if categories:
        params["categories"] = categories
    try:
        response = requests.get(
            f"{SEARXNG_BASE_URL}/search",
            params=params,
            timeout=10,
        )
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as e:
        return f"Error contacting SearXNG: {e}"

    results = data.get("results", [])[:num_results]
    if not results:
        return "No results found."

    lines = []
    for i, r in enumerate(results, 1):
        title = r.get("title", "No title")
        url = r.get("url", "")
        snippet = r.get("content", "")
        published = r.get("publishedDate") or ""
        date_line = f"\n   Published: {published}" if published else ""
        lines.append(f"{i}. {title}\n   {url}{date_line}\n   {snippet}")
    return "\n\n".join(lines)


@tool
def wikipedia(query: str) -> str:
    """Fetches a Wikipedia article summary for the given query.

    Args:
        query: Article title or search phrase (e.g. "Albert Einstein", "general relativity").
    """
    headers = {"User-Agent": "aimu-tools/1.0"}
    try:
        title = query.strip().replace(" ", "_")
        response = requests.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote(title, safe='')}",
            headers=headers,
            timeout=10,
        )
        if response.status_code == 404:
            search = requests.get(
                "https://en.wikipedia.org/w/api.php",
                params={"action": "opensearch", "search": query, "limit": 1, "format": "json"},
                headers=headers,
                timeout=10,
            )
            search.raise_for_status()
            results = search.json()
            if not results[1]:
                return f"No Wikipedia article found for: {query}"
            best_title = results[1][0].replace(" ", "_")
            response = requests.get(
                f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote(best_title, safe='')}",
                headers=headers,
                timeout=10,
            )
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as e:
        return f"Error fetching Wikipedia: {e}"

    if data.get("type") == "disambiguation":
        return f"'{data.get('title', query)}' is a disambiguation page. Try a more specific query."

    title = data.get("title", query)
    extract = data.get("extract", "")
    url = data.get("content_urls", {}).get("desktop", {}).get("page", "")
    if not extract:
        return f"No summary available for {title}."
    return f"{title}\n\n{extract}\n\n{url}" if url else f"{title}\n\n{extract}"


def _local_path(path: str) -> Path:
    """Return *path* with a leading ``~`` expanded, as the filesystem tools read it.

    Models and users both write home-relative paths, and ``Path("~/notes")`` is a relative
    path to a directory literally named ``~``: a read reported it missing, and a write created
    ``./~/notes`` while reporting success at what looked like the home path. Only ``~`` is
    expanded, never ``$VARS``, and the path is not resolved, so a relative path stays relative.
    This reaches nothing an absolute path could not already. Each tool reports the expanded
    path, so the transcript shows where the call actually went.

    A ``tool_approval`` policy sees the model's raw argument, before this runs: a policy that
    checks paths should apply ``os.path.expanduser`` first, or ``~/.ssh`` slips past a
    denylist written in absolute paths.
    """
    return Path(path).expanduser()


@tool
def list_directory(path: str) -> str:
    """Lists files and subdirectories at the given path.

    Args:
        path: Directory path to list; a leading ~ means the home directory.
    """
    p = _local_path(path)
    if not p.exists():
        return f"Path does not exist: {p}"
    if not p.is_dir():
        return f"Not a directory: {p}"
    entries = sorted(p.iterdir(), key=lambda e: (e.is_file(), e.name.lower()))
    lines = [f"{e.name}/" if e.is_dir() else e.name for e in entries]
    return "\n".join(lines) if lines else "(empty)"


@tool
def read_file(path: str, max_lines: int = 2000, offset: int = 1) -> str:
    """Reads a local file and returns up to max_lines lines starting at line offset.

    If the result says it was truncated, call again with the offset it names before drawing any
    conclusion from it: a partial document reads exactly like a complete one. Paging with offset
    is how a file larger than one window gets read whole; raising max_lines to swallow a large
    file in one call spends the context window the rest of the task needs.

    Args:
        path: Path to the file to read; a leading ~ means the home directory.
        max_lines: Maximum number of lines to return (default 2000).
        offset: 1-indexed line to start reading from (default 1, the start of the file).
    """
    p = _local_path(path)
    if not p.exists():
        return f"File does not exist: {p}"
    if not p.is_file():
        return f"Not a file: {p}"
    complaint = _window_complaint(offset=offset, limit=max_lines, limit_name="max_lines", unit="line")
    if complaint:
        return complaint
    try:
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as e:
        return f"Error reading file: {e}"
    # An empty file read from the top is a legitimate whole-file read, not a bad offset.
    if offset > len(lines) and offset > 1:
        return _past_end(offset=offset, total=len(lines), unit="line", describe=str(p))
    return _window(lines, offset=offset, limit=max_lines, unit="line", tool="read_file", join="\n")


# ``write_file`` and ``edit_file`` put writes in the same ``fs`` group as the reads, so a host
# granting ``tools=builtin.fs`` grants both. That is deliberate, and it is the point at which
# scoping stops being optional: use :func:`select` to hand over a narrower list, and
# ``tool_approval`` to confirm the calls you do allow (docs/how-to/gate-tool-calls.md).
#
# Like ``execute_python`` and ``run_command``, these are isolation-free: the child of this
# process is this user, so any path this user can write, the model can write, including a
# dotfile, a shell profile, or this repository's own source. There is no project-root
# confinement, deliberately -- a root check that a symlink or a relative path can walk out of
# reads as containment while providing none, and the honest statement is the one above.


@tool
def write_file(path: str, content: str) -> str:
    """Writes content to a file, creating it or replacing what is already there.

    This replaces the whole file. To change part of one, use edit_file, which leaves the rest
    untouched and fails loudly if what you meant to change is not where you thought.

    Args:
        path: Path to the file to write; a leading ~ means the home directory. Parent
            directories are created as needed.
        content: The full text to write.
    """
    p = _local_path(path)
    if p.exists() and not p.is_file():
        return f"Not a file: {p}"
    try:
        existed = p.exists()
        # Reported below, so an overwrite is legible in the transcript as an overwrite. Read
        # before the write, and tolerantly: the size of what was replaced is worth reporting
        # even for a file this tool could not have produced.
        previous_lines = len(p.read_text(encoding="utf-8", errors="replace").splitlines()) if existed else 0
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    except OSError as e:
        return f"Error writing file: {e}"
    written = len(content.splitlines())
    if existed:
        # Name what was destroyed. A bare "wrote N lines" reads the same whether the file was
        # new or held a thousand lines of someone else's work a moment ago.
        return f"Overwrote {p}: {written} lines written, {previous_lines} lines replaced."
    return f"Created {p}: {written} lines written."


@tool
def edit_file(path: str, old_str: str, new_str: str) -> str:
    """Replaces one exact occurrence of old_str with new_str in a file.

    old_str must appear exactly once. If it appears zero times, or more than once, nothing is
    written and the count is returned: include enough surrounding context to make it unique
    rather than retrying with the same ambiguous string.

    Args:
        path: Path to the file to edit; a leading ~ means the home directory.
        old_str: Exact text to find, unique within the file.
        new_str: Text to replace it with. Pass an empty string to delete it.
    """
    p = _local_path(path)
    if not p.exists():
        return f"File does not exist: {p}"
    if not p.is_file():
        return f"Not a file: {p}"
    try:
        # Strict, unlike read_file: that one substitutes U+FFFD for undecodable bytes so a model
        # can still read a mostly-text file, which is harmless when the result is only displayed.
        # Here the decoded text is written back, so the same tolerance would silently replace
        # every such byte in the user's file.
        content = p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return f"Cannot edit {p}: it is not valid UTF-8 text, and editing it would corrupt it."
    except OSError as e:
        return f"Error reading file: {e}"

    occurrences = content.count(old_str)
    if occurrences == 0:
        return f"No match in {p}: that exact text does not appear. Check whitespace and indentation."
    if occurrences > 1:
        return (
            f"Ambiguous edit in {p}: that text appears {occurrences} times, so it is unclear "
            "which to change. Nothing was written. Include surrounding lines to make it unique."
        )

    try:
        p.write_text(content.replace(old_str, new_str), encoding="utf-8")
    except OSError as e:
        return f"Error writing file: {e}"
    return f"Edited {p}: replaced 1 occurrence."


# ---- Image generation (diffusion) --------------------------------------------
#
# Diffusion deps (``diffusers``, ``torch``, ``Pillow``) are heavy. The client is
# constructed lazily on first ``generate_image()`` call so that importing
# ``aimu.tools.builtin`` does not pull torch into ``sys.modules``.


def _lazy_client_getter(global_name: str, factory_name: str):
    """Build a getter that lazily constructs and caches a modality client in a module global.

    On first call the client is built from its ``AIMU_*_MODEL`` env var via
    ``aimu.<factory_name>()`` (deferring the heavy provider import so importing this
    module stays cheap), cached in ``globals()[global_name]``, and reused after. If the
    factory raises (e.g. the env var is unset), the global is left ``None`` so a later
    call retries. The cached global stays a plain module attribute, so tests and
    callers can monkeypatch / replace it directly.
    """

    def _get():
        if globals()[global_name] is None:
            import aimu

            globals()[global_name] = getattr(aimu, factory_name)()  # resolves AIMU_*_MODEL or raises
        return globals()[global_name]

    _get.__name__ = f"_get{global_name}"
    return _get


_image_client = None
# Reads AIMU_IMAGE_MODEL (or "hf:..."/"gemini:..."); raises if unset, nothing downloaded implicitly.
_get_image_client = _lazy_client_getter("_image_client", "image_client")


def _reference_image_path(reference_image: str) -> Path:
    """Resolve a model-supplied reference image to a file under ``aimu.paths.output``.

    The path is the model's choice, and on a cloud provider the file is uploaded with the
    request, so the tool accepts only files AIMU itself writes output to: the images
    ``generate_image`` saved, which covers refining one's own output. A relative path is
    taken relative to ``paths.output``. URLs and paths elsewhere are refused, as a
    ``ToolArgumentError`` the model can correct from. Lifting this is tracked in
    https://github.com/saxman/aimu/issues/3; ``client.generate(reference_image=...)``
    itself has no such restriction.
    """
    from aimu import paths

    from .decorator import ToolArgumentError

    root = Path(paths.output).resolve()
    if "://" in reference_image or reference_image.startswith("data:"):
        raise ToolArgumentError(
            f"reference_image must be a file path under {root}, not a URL. "
            "Pass the path an earlier generate_image call returned."
        )
    candidate = Path(reference_image).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    # resolve() follows symlinks, so a link under the output directory cannot point out of it.
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root):
        raise ToolArgumentError(
            f"reference_image must be under {root}; {reference_image!r} is not. Only images this "
            "process generated can be used as references."
        )
    if not resolved.is_file():
        raise ToolArgumentError(f"reference_image {reference_image!r} does not exist (looked for {resolved}).")
    return resolved


def _require_reference_support(client) -> None:
    from .decorator import ToolArgumentError

    if not client.spec.supports_reference_image:
        raise ToolArgumentError(
            f"The image model {client.spec.id!r} does not accept a reference image. "
            "Call generate_image again with the prompt alone, describing the reference in words."
        )


def _stream_image(client, prompt: str, reference_image: Optional[str], **generate_kwargs):
    """Drive one streamed generation, yielding its chunks and returning the saved path."""
    if reference_image:
        _require_reference_support(client)
        generate_kwargs["reference_image"] = _reference_image_path(reference_image)
    final_result = None
    for chunk in client.generate(prompt, format="path", stream=True, **generate_kwargs):
        yield chunk
        content = chunk.content
        if isinstance(content, dict) and content.get("final"):
            final_result = content.get("result")
    return final_result


@tool
def generate_image(prompt: str, reference_image: Optional[str] = None):
    """Generate an image from a text prompt and return the saved file path.

    Pass reference_image to guide the new image by an existing one, for example to refine
    an image an earlier call generated. Not every image model accepts one.

    This is a **streaming tool**: a generator that yields
    :attr:`~aimu.models.StreamingContentType.IMAGE_GENERATING` chunks during
    denoising, then returns the saved file path. When called via the agent's
    streaming path (``agent.run(stream=True)``), each step chunk flows through
    the agent's own stream and into the chat UI live.

    Uses an :class:`aimu.ImageClient`. The model is controlled by the
    ``AIMU_IMAGE_MODEL`` env var (required; pass any HF diffusers repo via
    ``"hf:..."`` or ``"gemini:nano-banana"`` for Google Nano Banana); the tool raises
    if it is unset. Override per-agent by constructing your own tool with
    :func:`make_image_tool`; it supports a ``preview_every=N`` kwarg for intermediate
    denoised-image previews, and advertises ``reference_image`` only when its model
    can use one. This tool's model is not known until its first call, so it always
    advertises the parameter and refuses it on a model without reference support.

    A reference image must be a single file under the output directory this tool saves to.

    Args:
        prompt: A description of the desired image.
        reference_image: Optional path to one image this tool generated earlier (the path it returned), used as a starting point. Only images under the output directory are accepted.
    """
    return (yield from _stream_image(_get_image_client(), prompt, reference_image))


def make_image_tool(client, *, preview_every: Optional[int] = None, num_inference_steps: Optional[int] = None):
    """Build a ``generate_image`` tool bound to a specific image client.

    ``client`` may be an :class:`aimu.ImageClient` or any concrete
    :class:`aimu.BaseImageClient` (e.g. :class:`HuggingFaceImageClient`,
    :class:`GeminiImageClient`). Use this when an agent needs a different model
    from the default singleton, when several agents in one process shouldn't
    share a pipeline, or to opt into intermediate-image previews via
    ``preview_every=N`` (decode latents every N denoising steps).

    The tool advertises a ``reference_image`` parameter only when
    ``client.spec.supports_reference_image`` is true, so the model is never offered an
    argument its image model would reject. A reference must be one file under
    ``aimu.paths.output`` (single image: https://github.com/saxman/aimu/issues/4;
    directory: https://github.com/saxman/aimu/issues/3).

    The returned tool is a **streaming tool** (generator); its progress chunks
    flow through ``agent.run(stream=True)`` for live UI updates.

    Example::

        client = aimu.image_client(aimu.HuggingFaceImageModel.SDXL_BASE)
        my_tool = make_image_tool(client, preview_every=5, num_inference_steps=20)
        agent = Agent(text_client, tools=[my_tool])
    """
    generate_kwargs: dict = {"preview_every": preview_every}
    if num_inference_steps is not None:
        generate_kwargs["num_inference_steps"] = num_inference_steps

    if client.spec.supports_reference_image:

        @tool
        def generate_image(prompt: str, reference_image: Optional[str] = None):
            """Generate an image from a text prompt and return the saved file path.

            Pass reference_image to guide the new image by an existing one, for example to
            refine an image an earlier call generated. Streams per-step progress chunks.

            Args:
                prompt: A description of the desired image.
                reference_image: Optional path to one image this tool generated earlier (the path it returned), used as a starting point. Only images under the output directory are accepted.
            """
            return (yield from _stream_image(client, prompt, reference_image, **generate_kwargs))

    else:

        @tool
        def generate_image(prompt: str):
            """Generate an image from a text prompt and return the saved file path.

            Streams per-step progress chunks during generation.

            Args:
                prompt: A description of the desired image.
            """
            return (yield from _stream_image(client, prompt, None, **generate_kwargs))

    return generate_image


def make_describe_image_tool(
    client,
    *,
    default_instruction: str = "Describe this image in detail.",
):
    """Build a ``describe_image`` tool bound to a vision-capable chat client.

    The bound tool sends an image (file path / bytes / URL) plus an instruction to
    ``client.chat(..., images=[...])`` and returns the text response. Useful right
    after :func:`generate_image`; the agent can look at what it generated and
    tell the user what's in it.

    **Why a factory, not a singleton.** Unlike ``generate_image`` (which is a
    fixed-purpose tool with an env-var default model), ``describe_image`` is most
    useful when bound to the *same* model the agent is already using: same
    knowledge, same provider, no extra API key or model load. The agent's host
    code (e.g. the Streamlit chatbot, or your own ``Agent`` setup) creates this
    tool at agent-construction time, after picking a vision-capable chat client.

    **History isolation.** The tool snapshots ``client.messages`` before the
    vision call and restores it afterwards, so the agent's conversation log
    isn't polluted with one-off image bytes or vision-Q&A turns. ``use_tools=False``
    is passed to the inner ``chat()`` call to prevent the LLM from re-calling
    tools mid-vision.

    Args:
        client: A vision-capable :class:`aimu.BaseModelClient`. ``ValueError`` if
            ``client.model.supports_vision`` is False.
        default_instruction: Instruction passed to the vision model when the
            caller doesn't supply one. The agent can override per-call.

    Example::

        from aimu.tools.builtin import make_describe_image_tool

        text_client = aimu.client("anthropic:claude-sonnet-4-6")  # vision-capable
        describe_image = make_describe_image_tool(text_client)
        agent = Agent(text_client, tools=[builtin.generate_image, describe_image])
    """
    if not getattr(client.model, "supports_vision", False):
        raise ValueError(
            f"Client's model {client.model.value!r} does not support vision input. "
            "Pass a vision-capable client (e.g. anthropic:claude-sonnet-4-6, "
            "openai:gpt-4o-mini, gemini:gemini-2.5-flash, ollama:gemma4:e4b)."
        )

    @tool
    def describe_image(image_path: str, instruction: str = default_instruction) -> str:
        """Look at an image and return a text description.

        Use this when you (or the user) need to know what's in an image,
        right after ``generate_image``, or when the user references one by path.

        Args:
            image_path: Path to the image file (e.g. the return value of
                ``generate_image``), an http(s) URL, or a data URL.
            instruction: What to ask the vision model. Defaults to a generic
                "describe this image" request; pass a more specific question
                (e.g. ``"What text appears in this image?"``) for targeted reads.
        """
        # Snapshot the conversation state so the vision call doesn't pollute history.
        saved_messages = list(client.messages)
        try:
            client.messages = []
            return client.chat(instruction, images=[image_path], use_tools=False)
        finally:
            client.messages = saved_messages

    return describe_image


def make_tools(
    base_client,
    image_client=None,
    preview_every=None,
    audio_client=None,
    *,
    image_steps: Optional[int] = None,
    audio_steps: Optional[int] = None,
    speech_client=None,
    memory_store=None,
    allow_memory_changes: bool = False,
    allow_code_execution: bool = False,
    allow_file_writes: bool = False,
):
    """Assemble the standard tool list for a chat client.

    Starts from ALL_TOOLS, then applies optional enhancements:
    - If *image_client* is provided, replaces the default ``generate_image``
      singleton with one bound to that client (honoring *preview_every* and
      *image_steps*).
    - If *base_client* supports vision, appends a ``describe_image`` tool
      bound to the same client so the model can inspect generated images.
    - If *audio_client* is provided, replaces the default ``generate_audio``
      singleton with one bound to that client (honoring *audio_steps*).
    - If *speech_client* is provided, replaces the default ``generate_speech``
      singleton with one bound to that client.
    - If *memory_store* is provided, appends ``store_memory``, ``search_memories``,
      and ``list_memories`` tools bound to that store. *allow_memory_changes* also
      appends ``update_memory`` and ``delete_memory``; see :func:`make_memory_tools`.
    - If *allow_code_execution* is ``True``, appends :func:`execute_python` (the
      subprocess-backed tool). Read its docstring first: it is isolation, not
      containment.
    - If *allow_file_writes* is ``True``, appends :func:`write_file` and
      :func:`edit_file`. Off by default for the same reason code execution is: the
      returned list is handed to an agent wholesale, and a caller asking for "the
      standard tools" is not thereby asking to have their files rewritten.
    """
    tools = list(ALL_TOOLS)
    if image_client is not None:
        bound = make_image_tool(image_client, preview_every=preview_every, num_inference_steps=image_steps)
        tools = [t for t in tools if t is not generate_image] + [bound]
    if getattr(base_client.model, "supports_vision", False):
        tools.append(make_describe_image_tool(base_client))
    if audio_client is not None:
        bound_audio = make_audio_tool(audio_client, num_inference_steps=audio_steps)
        tools = [t for t in tools if t is not generate_audio] + [bound_audio]
    if speech_client is not None:
        bound_speech = make_speech_tool(speech_client)
        tools = [t for t in tools if t is not generate_speech] + [bound_speech]
    if memory_store is not None:
        tools.extend(make_memory_tools(memory_store, allow_changes=allow_memory_changes))
    if allow_code_execution:
        tools.append(execute_python)
    if allow_file_writes:
        tools.extend([write_file, edit_file])
    return tools


# ---- Audio generation --------------------------------------------------------
#
# Audio deps (``soundfile``, ``torch``, ``transformers``, ``diffusers``) are heavy.
# The client is constructed lazily on first ``generate_audio()`` call so that
# importing ``aimu.tools.builtin`` does not pull torch into ``sys.modules``.

_audio_client = None
# Reads AIMU_AUDIO_MODEL (any "hf:<repo_id>"); raises if unset, nothing downloaded implicitly.
_get_audio_client = _lazy_client_getter("_audio_client", "audio_client")


@tool
def generate_audio(prompt: str):
    """Generate an audio clip from a text prompt and return the saved file path.

    This is a **streaming tool**: a generator that yields
    :attr:`~aimu.models.StreamingContentType.AUDIO_GENERATING` chunks during
    generation, then returns the saved WAV file path. When called via the agent's
    streaming path (``agent.run(stream=True)``), each step chunk flows through
    the agent's own stream and into the chat UI live.

    Uses an :class:`aimu.AudioClient`. The model is controlled by the
    ``AIMU_AUDIO_MODEL`` env var (required; the tool raises if it is unset).
    Override per-agent by constructing your own tool with :func:`make_audio_tool`.

    Args:
        prompt: A description of the desired audio (e.g. "upbeat lo-fi jazz loop").
    """
    final_result = None
    for chunk in _get_audio_client().generate(prompt, format="path", stream=True):
        yield chunk
        content = chunk.content
        if isinstance(content, dict) and content.get("final"):
            final_result = content.get("result")
    return final_result


def make_audio_tool(client, *, duration_s: Optional[float] = None, num_inference_steps: Optional[int] = None):
    """Build a ``generate_audio`` tool bound to a specific audio client.

    ``client`` may be an :class:`aimu.AudioClient` or any concrete
    :class:`aimu.BaseAudioClient` (e.g. :class:`HuggingFaceAudioClient`). Use this
    when an agent needs a different model from the default singleton, or to fix the
    generation duration via ``duration_s`` or the denoising step count via
    ``num_inference_steps`` (diffusers models only).

    The returned tool is a **streaming tool** (generator); its progress chunks
    flow through ``agent.run(stream=True)`` for live UI updates.

    Example::

        client = aimu.audio_client(aimu.HuggingFaceAudioModel.MUSICGEN_MEDIUM)
        my_tool = make_audio_tool(client, duration_s=15, num_inference_steps=100)
        agent = Agent(text_client, tools=[my_tool])
    """

    @tool
    def generate_audio(prompt: str):
        """Generate an audio clip from a text prompt and return the saved file path.

        Streams per-step progress chunks during generation (diffusers models only).

        Args:
            prompt: A description of the desired audio.
        """
        final_result = None
        kw = {"format": "path", "stream": True}
        if duration_s is not None:
            kw["duration_s"] = duration_s
        if num_inference_steps is not None:
            kw["num_inference_steps"] = num_inference_steps
        for chunk in client.generate(prompt, **kw):
            yield chunk
            content = chunk.content
            if isinstance(content, dict) and content.get("final"):
                final_result = content.get("result")
        return final_result

    return generate_audio


# ---- Speech generation (TTS) ------------------------------------------------
#
# Speech deps (``soundfile``, ``torch``, ``transformers``) and the ``openai``
# SDK are heavy. The client is constructed lazily on first ``generate_speech()``
# call so that importing ``aimu.tools.builtin`` does not pull them into
# ``sys.modules``.

_speech_client = None
# Reads AIMU_SPEECH_MODEL (any "provider:model_id"); raises if unset, nothing downloaded implicitly.
_get_speech_client = _lazy_client_getter("_speech_client", "speech_client")


@tool
def generate_speech(text: str):
    """Synthesise speech from text and return the saved WAV file path.

    This is a **streaming tool**: a generator that yields
    :attr:`~aimu.models.StreamingContentType.SPEECH_GENERATING` chunks during
    generation, then returns the saved WAV file path.

    Uses a :class:`aimu.SpeechClient`. The model is controlled by the
    ``AIMU_SPEECH_MODEL`` env var (required; the tool raises if it is unset).
    Override per-agent by constructing your own tool with :func:`make_speech_tool`.

    Args:
        text: The text to speak (e.g. "Hello, world!").
    """
    final_result = None
    for chunk in _get_speech_client().generate(text, format="path", stream=True):
        yield chunk
        content = chunk.content
        if isinstance(content, dict) and content.get("final"):
            final_result = content.get("result")
    return final_result


def make_speech_tool(client, *, voice: Optional[str] = None, speed: Optional[float] = None):
    """Build a ``generate_speech`` tool bound to a specific speech client.

    ``client`` may be a :class:`aimu.SpeechClient` or any concrete
    :class:`aimu.BaseSpeechClient`. Use this when an agent needs a different
    model or voice from the default singleton.

    The returned tool is a **streaming tool**; its progress chunks flow through
    ``agent.run(stream=True)`` for live UI updates.

    Example::

        client = aimu.speech_client("openai:tts-1-hd")
        my_tool = make_speech_tool(client, voice="nova")
        agent = Agent(text_client, tools=[my_tool])
    """

    @tool
    def generate_speech(text: str):
        """Synthesise speech from text and return the saved WAV file path.

        Streams progress chunks during generation.

        Args:
            text: The text to speak.
        """
        final_result = None
        kw = {"format": "path", "stream": True}
        if voice is not None:
            kw["voice"] = voice
        if speed is not None:
            kw["speed"] = speed
        for chunk in client.generate(text, **kw):
            yield chunk
            content = chunk.content
            if isinstance(content, dict) and content.get("final"):
                final_result = content.get("result")
        return final_result

    return generate_speech


# ---- Memory (semantic or document store) ------------------------------------
#
# Memory tools require an explicit store instance; there is no lazy singleton
# because persistence semantics (ephemeral vs. on-disk, semantic vs. document,
# persist_path, collection name) are caller-controlled. Use make_memory_tools()
# to get @tool-decorated functions that close over your store instance.


_SIMILAR_MEMORIES = 3


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items)


def make_memory_tools(store, *, allow_changes: bool = False):
    """Build ``store_memory``, ``search_memories``, and ``list_memories`` tools bound to *store*.

    *store* may be any :class:`aimu.memory.MemoryStore` implementation:
    :class:`~aimu.memory.SemanticMemoryStore` (ChromaDB vector search),
    :class:`~aimu.memory.DocumentStore` (path-keyed), or a custom subclass.

    Unlike the image/audio/speech tools, there is no env-var singleton for memory
    because the choice of store (ephemeral vs. persistent, which persist_path) is
    meaningful and should be explicit. Construct the store, pass it here, and add
    the returned list to the agent::

        store = SemanticMemoryStore(persist_path="./.memory")
        agent = Agent(client, tools=make_memory_tools(store) + builtin.web)

    For cross-process or multi-agent memory, use the FastMCP servers in
    ``aimu.memory.mcp`` / ``aimu.memory.document_mcp`` instead.

    ``allow_changes=True`` lets the agent keep its memory current: it adds ``update_memory`` and
    ``delete_memory``, and ``store_memory`` answers with the closest memories already stored, so
    the model sees what a new one may replace. Off by default because the model can then erase
    memories permanently; gate the two tools with ``tool_approval`` to confirm each change.

    It needs a store with ``update(identifier, content) -> bool`` whose ``delete`` also returns
    whether anything matched, and whose identifiers are the memories' own text. That is
    :class:`~aimu.memory.SemanticMemoryStore`; a :class:`~aimu.memory.DocumentStore`
    identifies documents by path, so it raises ``ValueError``.
    """
    if allow_changes and not callable(getattr(store, "update", None)):
        raise ValueError(
            f"allow_changes=True needs a store with an update() method, which {type(store).__name__} does not "
            "have. Use a SemanticMemoryStore, or make_document_tools(store) to let an agent edit a DocumentStore."
        )

    @tool
    def store_memory(content: str) -> str:
        """Store a piece of information in memory for later retrieval.

        Args:
            content: The information to remember (a fact, note, or observation).
        """
        if not allow_changes:
            store.store(content)
            return "Stored."
        similar = store.search(content, n_results=_SIMILAR_MEMORIES)
        if content in similar:
            return "Already stored; no copy was added."
        store.store(content)
        if not similar:
            return "Stored."
        # Listed without a distance cutoff: scales differ between embedding models, so a fixed one could hide
        # the outdated memory this list exists to show.
        return (
            "Stored. The closest memories already stored are below; they may be unrelated. If the new memory "
            f"makes one of them outdated or redundant, remove that one with delete_memory.\n{_bullets(similar)}"
        )

    @tool
    def search_memories(query: str, n_results: int = 5) -> str:
        """Search memory for information relevant to a query.

        Args:
            query: The topic or question to search for.
            n_results: Maximum number of results to return (default 5).
        """
        results = store.search(query, n_results=n_results)
        if not results:
            return "No relevant memories found."
        return _bullets(results)

    @tool
    def list_memories() -> str:
        """Return all stored memories."""
        items = store.list_all()
        if not items:
            return "Memory is empty."
        return _bullets(items)

    tools = [store_memory, search_memories, list_memories]
    if not allow_changes:
        return tools

    def no_match(memory: str) -> str:
        message = "No memory has exactly that text. Nothing was changed."
        similar = store.search(memory, n_results=_SIMILAR_MEMORIES)
        if not similar:
            return message
        return f"{message} The closest memories, to copy without the leading dash:\n{_bullets(similar)}"

    @tool
    def update_memory(memory: str, new_content: str) -> str:
        """Replace a stored memory that is outdated or wrong with new text.

        Args:
            memory: The exact text of the memory to replace, as search_memories returned it.
            new_content: The full text to store in its place.
        """
        return "Updated." if store.update(memory, new_content) else no_match(memory)

    @tool
    def delete_memory(memory: str) -> str:
        """Permanently delete a stored memory that is outdated, wrong, or a duplicate.

        Args:
            memory: The exact text of the memory to delete, as search_memories returned it.
        """
        return "Deleted." if store.delete(memory) else no_match(memory)

    return [*tools, update_memory, delete_memory]


def make_topic_memory_tools(store: DocumentStore) -> list:
    """Build ``remember``, ``search_topics``, ``read_topic``, and ``edit_topic``: memory in files a person can edit.

    Where :func:`make_memory_tools` keeps each fact in a vector store, these keep facts in Markdown files, one
    per topic, in *store*'s folder. A fact is corrected in place, a whole topic is one read, and anyone can open,
    edit, or delete the files. An embedding client on the store lets a search match meaning as well as words::

        store = DocumentStore(persist_path="./memory", index_path="./memory-index", extensions=[".md"])
        agent = Agent(client, tools=make_topic_memory_tools(store))

    Give memory a store of its own. Beside a folder of documents, a few short facts are easily outranked.

    ``remember`` only adds. ``edit_topic`` can erase, with no undo, so gate it with ``tool_approval`` to confirm
    each change. The names are distinct from every other memory and document tool's, so an agent can hold both.
    """
    # Imported here because aimu.memory reaches back into aimu.tools while this module is loading.
    from aimu.memory._topics import add_entry, edit_entry, normalize_topic

    def files() -> dict[str, str]:
        """Every topic file's path by the name it is addressed by, including files a person named.

        Unreadable ones too, so asking for one says why it cannot be read, not that there is no such topic.
        """
        listing = store.listing()
        return {path[1:-3]: path for path in (*listing.paths, *listing.unreadable) if path.endswith(".md")}

    def find(topic: str) -> tuple[str, str | None]:
        """*topic*'s name and its path, or None if there is no such file yet.

        A file a person named "Travel Plans.md" answers to "travel-plans" too, so the topic is not started again
        beside it. Raises ValueError for a bad name, and LookupError for one that several such files answer to.

        Matched against the listing, never by asking the disk: a disk that ignores case would answer to
        "Travel" with travel.md, and the index would then hold one file under two paths.
        """
        held = files()
        name = topic.strip().removeprefix("/").removesuffix(".md")
        if name in held:
            return name, held[name]
        name = normalize_topic(name)
        if name in held:
            return name, held[name]
        alike = sorted(other for other in held if normalized(other) == name)
        if len(alike) > 1:
            raise LookupError(f"Several files could be {name!r}: {', '.join(alike)}. Use one of those names as it is.")
        return (alike[0], held[alike[0]]) if alike else (name, None)

    def normalized(name: str) -> str | None:
        try:
            return normalize_topic(name)
        except ValueError:
            return None

    def missing(topic: str) -> str:
        names = ", ".join(sorted(files()))
        return f"There is no topic named {topic!r}. " + (f"Topics: {names}." if names else "Nothing is stored yet.")

    def show(passage) -> str:
        name = passage.path[1:].removesuffix(".md")
        heading = passage.location.rsplit(" > ", 1)[-1]
        label = f"{name}, {heading}" if heading and heading != name else name
        return f"[{label}] {passage.text}"

    def today() -> str:
        return datetime.date.today().isoformat()

    @tool
    def remember(topic: str, fact: str) -> str:
        """Store a lasting fact under a topic, dated today. Creates the topic if it is new.

        Name the subject in the fact itself ("The user prefers trains", not "Prefers them"), because a search
        returns the fact without the ones around it. Reuse an existing topic where one fits, and put closely
        related facts together. If the reply shows an entry this fact makes outdated, correct that entry with
        edit_topic so the two do not disagree.

        Args:
            topic: A short topic name, such as "travel" or "home-network".
            fact: The fact, in a sentence or a few.
        """
        try:
            name, path = find(topic)
        except (ValueError, LookupError) as exc:
            return str(exc)
        others = sorted(files())
        close = []
        if others:
            # Before the write: writing drops the file's vectors until the index has embedded it again.
            try:
                close = store.search_passages(fact, _SIMILAR_MEMORIES)
            except Exception:
                _logger.warning("Could not look for entries close to a new one.", exc_info=True)
        added = True

        def change(text: str | None) -> str | None:
            nonlocal added
            changed = add_entry(text, name, fact, today())
            added = changed is not None
            return changed if added else text

        try:
            store.rewrite(path or f"/{name}.md", change)
        except (ValueError, OSError) as exc:
            return str(exc)
        if not added:
            return f"Already stored in {name}; nothing was added."
        reply = f"Remembered in {name}."
        if path is None and others:
            reply += f" That is a new topic. The others are: {', '.join(others)}."
        if close:
            reply += (
                " The closest entries already stored are below; they may be unrelated. If the new fact makes one "
                "outdated, correct or remove that one with edit_topic.\n" + _bullets([show(p) for p in close])
            )
        return reply

    @tool
    def search_topics(query: str, n_results: int = 5) -> str:
        """Search everything remembered. Each result names its topic and the day it was last written.

        Args:
            query: What to look for, in a few words or a question.
            n_results: Maximum number of entries to return (default 5).
        """
        if n_results < 1:
            return f"n_results must be 1 or greater, got {n_results}"
        try:
            found = store.search_passages(query, n_results)
        except Exception as exc:
            _logger.warning("Topic search failed.", exc_info=True)
            return f"The search failed: {type(exc).__name__}: {exc}"
        if not found:
            return "No remembered entry matches. Try other words, or read_topic to read a whole topic."
        return "\n\n".join(show(passage) for passage in found)

    @tool
    def read_topic(topic: str, max_lines: int = 2000, offset: int = 1) -> str:
        """Read a whole topic, up to max_lines lines starting at line offset. An unknown name lists the topics.

        Args:
            topic: The topic's name.
            max_lines: Maximum number of lines to return (default 2000).
            offset: 1-indexed line to start reading from (default 1, the start).
        """
        complaint = _window_complaint(offset=offset, limit=max_lines, limit_name="max_lines", unit="line")
        if complaint:
            return complaint
        try:
            name, path = find(topic)
        except ValueError:
            return missing(topic)
        except LookupError as exc:
            return str(exc)
        if path is None:
            return missing(topic)
        try:
            lines = store.read(path).splitlines()
        except KeyError:
            reason = _unreadable_reason(store, path)
            return f"{name} cannot be read: {reason}." if reason else missing(topic)
        if offset > len(lines) and offset > 1:
            return past_end(offset=offset, total=len(lines), unit="line", describe=name)
        return _window(lines, offset=offset, limit=max_lines, unit="line", tool="read_topic", join="\n")

    @tool
    def edit_topic(topic: str, old_text: str, new_text: str) -> str:
        """Correct a remembered entry in place, or remove it. The entry is dated today.

        old_text must appear exactly once in the topic and lie inside one entry's text.

        Args:
            topic: The topic's name.
            old_text: The exact text to replace, as search_topics or read_topic returned it.
            new_text: The text to put there. Pass an empty string to delete it; an entry left empty is removed.
        """
        try:
            name, path = find(topic)
        except ValueError:
            return missing(topic)
        except LookupError as exc:
            return str(exc)
        if path is None:
            return missing(topic)
        left = True

        def change(text: str | None) -> str | None:
            nonlocal left
            if text is None:
                raise ValueError(f"{name} was removed while it was being edited, so nothing was changed.")
            changed = edit_entry(text, old_text, new_text, today())
            left = changed is not None
            return changed

        try:
            store.rewrite(path, change)
        except (ValueError, OSError) as exc:
            return str(exc)
        return f"Edited {name}." if left else f"Edited {name}. Nothing was left in it, so the topic was removed."

    return [remember, search_topics, read_topic, edit_topic]


def make_retrieval_tool(store, *, n_results: int = 5):
    """Build a ``retrieve_context`` tool bound to *store* for retrieval-augmented agents.

    *store* may be any :class:`aimu.memory.MemoryStore` (typically a
    :class:`~aimu.memory.SemanticMemoryStore` populated via :func:`aimu.rag.ingest`).
    The tool runs :func:`aimu.rag.retrieve` and returns the joined context, letting an
    agent fetch relevant background on demand::

        from aimu.rag import ingest
        store = SemanticMemoryStore()
        ingest(store, my_documents)
        agent = Agent(client, tools=[make_retrieval_tool(store)])

    Like :func:`make_memory_tools`, there is no env-var singleton; the store (and what was
    ingested into it) is a meaningful, explicit choice.
    """

    @tool
    def retrieve_context(query: str) -> str:
        """Retrieve background context relevant to a query from the knowledge base.

        Args:
            query: The topic or question to look up.
        """
        from aimu.rag import format_context, retrieve

        chunks = retrieve(store, query, n_results=n_results)
        if not chunks:
            return "No relevant context found."
        return format_context(chunks, numbered=True)

    return retrieve_context


# A whole document per match turns one search over a corpus of papers into a context-window
# flood. Excerpt instead, and name the tool that returns the rest.
SEARCH_EXCERPT_CHARS = 1500
# Paths make_collection_tools' list_documents shows per collection. A vault of a few thousand notes
# listed whole is tens of thousands of tokens, most of a small model's context, for a list the model
# then has to narrow anyway; past this, it says how many it left out and which folders to narrow to.
LIST_DOCUMENTS_LIMIT = 200


def _excerpt(content: str, path: str, *, call: str = "") -> str:
    """Return *content*, or its head plus a pointer to the tool call that returns the whole thing.

    *call* replaces ``read_document({path!r})`` for a tool that needs more than a path to find it again.
    """
    if len(content) <= SEARCH_EXCERPT_CHARS:
        return content
    return (
        content[:SEARCH_EXCERPT_CHARS]
        + f"\n... (excerpt of {len(content)} characters; "
        + f"call {call or f'read_document({path!r})'} to read it, paging with offset if it is long)"
    )


def _unreadable_reason(store, path: str) -> str | None:
    """Why a file at *path* exists but cannot be read, for a store that can say (a DocumentStore can)."""
    reason = getattr(store, "unreadable_reason", None)
    return reason(path) if reason is not None else None


def _refuse_unreadable(path: str, reason: str, where: str = "") -> str:
    return (
        f"Refusing to replace {path}{where}: a file is already there that cannot be read ({reason}), so "
        "replacing it would destroy content you have never seen. Nothing was written."
    )


# How far a file's change time may run past its modification time and still be one event. A local save moves
# both within milliseconds (DocumentStore.write sets the mode just after writing the content), so the label
# shows one date; a copy or sync that kept an old modification date leaves them hours or years apart, and then
# both are shown, since "when did this arrive" and "when was this written" have different answers.
_SAME_CHANGE_SECONDS = 60


def _to_the_second(moment: datetime.datetime) -> datetime.datetime:
    """*moment* in the local timezone, to the second: the resolution change times are shown and compared at."""
    return moment.astimezone().replace(microsecond=0)


def _change_label(info) -> str:
    changed = _to_the_second(info.changed).isoformat()
    if info.changed - info.modified > datetime.timedelta(seconds=_SAME_CHANGE_SECONDS):
        return f"changed in folder {changed}; last edited {_to_the_second(info.modified).isoformat()}"
    return f"changed {changed}"


def _change_bound(name: str, value: str) -> datetime.datetime | str:
    """*value* as an aware moment to the second, or the sentence that says why it is not one."""
    try:
        moment = datetime.datetime.fromisoformat(value)
    except ValueError:
        return f"{name}={value!r} is not an ISO-8601 timestamp; pass one like '2026-12-15T09:00:00-08:00'."
    if moment.tzinfo is None:
        return (
            f"{name}={value!r} has no UTC offset, so the moment it names is ambiguous; "
            f"add one, e.g. {moment.astimezone().isoformat()!r} in this machine's timezone."
        )
    return _to_the_second(moment)


def _folders_under(paths: list[str], prefix: str) -> dict[str, int]:
    """How many of *paths* lie in each folder one level below *prefix*'s folder, for a narrowing hint."""
    segments = [segment for segment in prefix.split("/") if segment]
    # "/Papers/" names a folder whole; the last segment of "/Papers/attn" is part of a name, not a folder.
    depth = len(segments) if prefix.endswith("/") else max(len(segments) - 1, 0)
    counts: dict[str, int] = {}
    for path in paths:
        folders = [segment for segment in path.split("/") if segment][:-1]
        if len(folders) > depth:
            folder = "/" + "/".join(folders[: depth + 1]) + "/"
            counts[folder] = counts.get(folder, 0) + 1
    return dict(sorted(counts.items()))


def make_document_tools(store):
    """Build ``save_document``, ``read_document``, ``edit_document``, ``list_documents``, and
    ``search_documents`` tools.

    Bound to a :class:`~aimu.memory.DocumentStore` (the path-keyed store), these expose its
    richer write/read/edit/list/full-text-search API as agent tools. Their names are deliberately
    distinct from :func:`make_memory_tools` (``store_memory`` / ``search_memories`` / ``list_memories``)
    so an agent can carry **both** at once: a `SemanticMemoryStore` for short facts and a
    `DocumentStore` for longer documents the user provides as reference::

        facts = SemanticMemoryStore(persist_path="./.memory")
        docs = DocumentStore(persist_path="./.documents")
        agent = Agent(client, tools=make_memory_tools(facts) + make_document_tools(docs))

    For cross-process or multi-agent document memory, use the FastMCP server in
    ``aimu.memory.document_mcp`` instead.
    """

    # Digests of document texts this tool set has shown the model *in full*. save_document
    # will not replace a document whose current text is not in here: a whole-document write
    # destroys everything it does not repeat, and a model that has only seen one window of a
    # document cannot know what it is discarding. Read-before-replace, the rule Claude Code's
    # own Write tool enforces, for the same reason.
    #
    # Keyed by digest rather than by path deliberately. It needs no path canonicalization (so
    # it cannot drift from the store's own `..`-collapsing normalization), and it expires on
    # its own: if the document changed out-of-band after the read -- a user editing the
    # directory, another agent, a prior edit_document -- its text no longer matches and the
    # permission lapses, which is exactly when it should.
    shown_whole: set[str] = set()

    def digest(content: str) -> str:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    @tool
    def save_document(path: str, content: str) -> str:
        """Save a document at a path, creating it or replacing the whole thing.

        content becomes the entire document, so everything not repeated in it is deleted.
        Replacing a document you have not read in full is refused: to change part of one,
        use edit_document, which leaves the rest untouched and needs no re-reading.

        Args:
            path: A document path, e.g. "/notes/standup.md".
            content: The full text of the document.
        """
        try:
            existing = store.read(path)
        except KeyError:
            existing = None
            # read() also raises for a file that is there but unreadable, which a write would destroy unseen.
            reason = _unreadable_reason(store, path)
            if reason:
                return _refuse_unreadable(path, reason)

        if existing is not None and digest(existing) not in shown_whole:
            total = len(existing.splitlines())
            return (
                f"Refusing to replace {path}: you have not been shown its current text in full "
                f"({total} {'line' if total == 1 else 'lines'}), so a replacement would delete "
                "content you have never seen. Read it in full first (read_document with max_lines "
                f"at least {total}), or use edit_document to change part of it without replacing "
                "the rest."
            )

        store.write(path, content)
        # The model authored this text, so it has seen this document whole by definition.
        shown_whole.add(digest(content))
        return f"Saved {path}."

    @tool
    def edit_document(path: str, old_str: str, new_str: str) -> str:
        """Replace one exact occurrence of old_str with new_str in a stored document.

        Use this rather than save_document to change part of a document: it leaves the rest
        untouched, and it does not require reading or re-emitting the whole thing.

        old_str must appear exactly once. If it appears zero times, or more than once,
        nothing is written and the count is returned: include enough surrounding text to
        make it unique rather than retrying with the same ambiguous string.

        Args:
            path: The document path to edit, e.g. "/notes/standup.md".
            old_str: Exact text to find, unique within the document.
            new_str: Text to replace it with. Pass an empty string to delete it.
        """
        # Returned, not raised: this group reports a miss to the model as a message (see
        # read_document) so it can correct its own next call. The document_mcp server makes
        # the opposite choice for memory_edit, which raises; that divergence between the
        # in-process and cross-process surfaces is deliberate and documented.
        try:
            before = store.read(path)
            store.edit(path, old_str, new_str)
        except KeyError:
            return f"No document found at {path}."
        except ValueError as exc:
            # Surfaced bare, the way the tool loop surfaces a ToolArgumentError: the store's
            # message already names the count and says nothing was written, and a prefix here
            # only said it a second time.
            return str(exc)
        # Carry a whole-document read across the edit. A model that had seen the document
        # entire made a change it chose, so it still knows the result; without this, its own
        # edit would revoke the permission to replace it later.
        if digest(before) in shown_whole:
            shown_whole.add(digest(store.read(path)))
        return f"Edited {path}: replaced 1 occurrence."

    @tool
    def read_document(path: str, max_lines: int = 2000, offset: int = 1) -> str:
        """Read a stored document by path, up to max_lines lines starting at line offset.

        If the result says it was truncated, call again with the offset it names before
        drawing any conclusion from it: a partial document reads exactly like a complete
        one. The store holds documents the user provides, which can be paper-sized, so
        paging is how one gets read whole without spending the context window the rest of
        the task needs.

        Args:
            path: The document path to read, e.g. "/notes/standup.md".
            max_lines: Maximum number of lines to return (default 2000).
            offset: 1-indexed line to start reading from (default 1, the start).
        """
        complaint = _window_complaint(offset=offset, limit=max_lines, limit_name="max_lines", unit="line")
        if complaint:
            return complaint
        try:
            content = store.read(path)
        except KeyError:
            reason = _unreadable_reason(store, path)
            return f"{path} cannot be read: {reason}." if reason else f"No document found at {path}."
        lines = content.splitlines()
        # An empty document read from the top is a legitimate whole-document read.
        if offset > len(lines) and offset > 1:
            return _past_end(offset=offset, total=len(lines), unit="line", describe=path)
        if offset == 1 and len(lines) <= max_lines:
            # The whole document reached the model, so save_document may now replace it.
            shown_whole.add(digest(content))
        else:
            # A windowed read is positive evidence that the model is working from a partial
            # view of this document, whatever it knew earlier in the run -- including having
            # authored it, since it would not be reading a window if it still had the text.
            # So the read revokes the permission rather than merely failing to grant it.
            shown_whole.discard(digest(content))
        return _window(lines, offset=offset, limit=max_lines, unit="line", tool="read_document", join="\n")

    @tool
    def list_documents() -> str:
        """List the paths of all stored documents.

        Call this before concluding that a document does not exist: the store is a directory the
        user can add files to directly, so it may hold documents you did not save yourself.
        """
        paths = store.list_paths()
        # Files the user placed in the directory that are not text can never become documents.
        # Reporting them here is the only way the model can tell the user why one is missing.
        if hasattr(store, "unreadable"):
            unreadable = store.unreadable()
        else:
            unreadable = (
                {p: "not UTF-8 text" for p in store.unreadable_paths()} if hasattr(store, "unreadable_paths") else {}
            )
        listing = "\n".join(f"- {p}" for p in paths) if paths else "No documents stored."
        if unreadable:
            listing += f"\n\nNote: {len(unreadable)} file(s) in the document directory could not be read:\n"
            listing += "\n".join(f"- {p}: {reason}" for p, reason in unreadable.items())
            if any(reason == "not UTF-8 text" for reason in unreadable.values()):
                listing += (
                    "\nFor files that are not UTF-8 text, tell the user to export them to Markdown or plain text."
                )
        return listing

    @tool
    def search_documents(query: str, n_results: int = 5) -> str:
        """Search stored documents for a query, returning an excerpt of each match.

        Use this to locate which document discusses something. Long matches are truncated, so
        call `read_document` on a path when you need to analyze or summarize its full text.

        Args:
            query: The text to search for.
            n_results: Maximum number of matching documents to return (default 5).
        """
        matches = store.search_full_text(query, n_results=n_results)
        if not matches:
            return "No matching documents found."
        return "\n\n".join(f"{m['path']}:\n{_excerpt(m['content'], m['path'])}" for m in matches)

    return [save_document, read_document, edit_document, list_documents, search_documents]


def make_collection_tools(
    stores: Mapping[str, DocumentStore] | Callable[[], Mapping[str, DocumentStore]],
    *,
    writable: Collection[str] = (),
    rerank: bool = False,
    descriptions: Mapping[str, str] | Callable[[], Mapping[str, str]] | None = None,
) -> list:
    """Build ``list_documents``, ``read_document``, and ``search_documents`` over several named document
    stores, plus ``save_document``, ``edit_document``, and ``delete_document`` when any of them is *writable*.

    Where :func:`make_document_tools` binds one :class:`~aimu.memory.DocumentStore`, this binds a mapping of
    them, each a *collection* (a personal notes vault, a work vault, an assistant's own folder). Every tool
    but search takes a ``collection`` argument, which may be omitted only when one collection is held, and
    ``search_documents`` ranks passages across all of them at once through
    :func:`aimu.memory.search_collections`, citing each by collection, path, and heading or PDF page::

        stores = {"personal": DocumentStore("~/Vault"), "kokua": DocumentStore("~/.kokua/documents")}
        agent = Agent(client, tools=make_collection_tools(stores, writable=["kokua"]))

    The tool names include all of :func:`make_document_tools`' names, so an agent carries one set or the
    other, not both. ``delete_document`` is only here: it moves the file to the collection's ``.trash``
    (:meth:`~aimu.memory.DocumentStore.trash`), so a wrong delete can be undone. The write tools exist only when *writable* names a collection, so an agent given read-only
    collections holds no tool that writes; a write naming a read-only collection is refused by name. The
    read-before-replace guard on ``save_document`` is :func:`make_document_tools`' own, keyed by
    ``(collection, content digest)`` so a full read in one collection never permits replacing a copy of
    the same text in another. Every miss, including a failing search, is a returned message, not a raise.

    A host whose collections change while its agents run (a user adding a folder mid-session) passes
    *stores*, and *descriptions* with it, as a zero-argument callable instead of a mapping. Each tool call
    reads it once, on entry, and uses that one answer for the whole call, so tools built before a collection
    existed see it on their next call and no call sees the set change under it. A live source changes which
    collections are *read*, never which are *written*: the write tools exist or not by *writable* at build,
    and a collection that arrives later is read-only unless *writable* already named it. A mapping is copied
    once, at build, so changing it afterwards changes nothing.

    Args:
        stores: Collection name to store, or a callable returning that mapping. Its order is the order
            collections are listed in, and breaks ranking ties in search.
        writable: Names of the collections the write tools may change. Must be keys of *stores*.
        rerank: Rerank each search's fused results with a cross-encoder (needs the ``[hf]`` extra).
        descriptions: Collection name to what it holds, or a callable returning that mapping, shown beside
            that collection in ``list_documents``' overview (``- work (read-only): Quarterly plans.``), which
            is where the model decides which collection a question belongs to. Must be keys of *stores* at
            build; later, a description for a collection not held is ignored, and one left out has none.

    Returns:
        ``[list_documents, read_document, search_documents]``, then ``[save_document, edit_document,
        delete_document]`` when *writable* is non-empty.

    Raises:
        ValueError: If *stores* is empty, or *writable* or *descriptions* names a collection *stores* does
            not hold, all as they stand at build.
    """
    # Late: aimu.memory imports aimu.tools, which is mid-import while this module loads.
    from aimu.memory import search_collections

    def fixed(mapping: Mapping) -> Callable[[], Mapping]:
        copied = dict(mapping)
        return lambda: copied

    current_stores = stores if callable(stores) else fixed(stores)
    current_descriptions = descriptions if callable(descriptions) else fixed(descriptions or {})
    writable = frozenset(writable)
    initial = dict(current_stores())
    if not initial:
        raise ValueError("make_collection_tools needs at least one collection")
    for argument, names in (("writable", writable), ("descriptions", dict(current_descriptions()).keys())):
        unheld = sorted(set(names) - initial.keys())
        if unheld:
            raise ValueError(f"{argument} names collections that are not in stores: {', '.join(unheld)}")

    # Every helper below takes `held`, the one snapshot of the collections its tool call read on entry, rather
    # than reading the source again: a call must not list one set of collections and resolve against another.
    def snapshot() -> dict[str, DocumentStore]:
        return dict(current_stores())

    def names(held: Mapping[str, DocumentStore]) -> str:
        return ", ".join(held)

    def reread(path: str, collection: str, held: Mapping[str, DocumentStore]) -> str:
        """The read_document call a pointer names; collection may be left out only when it is the only one."""
        return f"read_document({path!r}, collection={collection!r})" if len(held) > 1 else "read_document"

    # (collection, digest) of every document text shown to the model in full: make_document_tools'
    # read-before-replace guard, with the collection in the key because two collections can hold one text.
    shown_whole: set[tuple[str, str]] = set()

    def digest(content: str) -> str:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def access(name: str) -> str:
        return "writable" if name in writable else "read-only"

    def overview_line(name: str, described: Mapping[str, str]) -> str:
        line = f"- {name} ({access(name)})"
        return f"{line}: {described[name]}" if described.get(name) else line

    def resolve(collection: str, held: Mapping[str, DocumentStore]) -> tuple[str, DocumentStore] | str:
        """The named collection and its store, or the message that says why there is none."""
        if not collection:
            if len(held) == 1:
                return next(iter(held.items()))
            return f"Name a collection: several are held ({names(held)}), so pass collection as one of them."
        if collection not in held:
            return f"No collection named '{collection}'. The collections held are: {names(held)}."
        return collection, held[collection]

    def resolve_writable(collection: str, held: Mapping[str, DocumentStore]) -> tuple[str, DocumentStore] | str:
        resolved = resolve(collection, held)
        if isinstance(resolved, str):
            return resolved
        if resolved[0] not in writable:
            return (
                f"Refusing: the '{resolved[0]}' collection is read-only, so nothing was written. "
                f"Writable collections: {', '.join(name for name in held if name in writable)}."
            )
        return resolved

    def paths_section(name: str, store: DocumentStore, prefix: str) -> tuple[str, dict[str, str]]:
        """A collection's paths in path order, from the folder's metadata, and its unreadable files."""
        # Reading a vault's every file to list it would extract every PDF.
        paths, unreadable = store.listing(prefix or None)
        empty = f"No documents under {prefix}." if prefix else "No documents."
        shown = paths[:LIST_DOCUMENTS_LIMIT]
        section = f"{name}:\n" + ("\n".join(f"- {path}" for path in shown) if paths else empty)
        if len(paths) > len(shown):
            folders = ", ".join(f"{folder} ({count})" for folder, count in _folders_under(paths, prefix).items())
            section += (
                f"\nNote: {len(paths) - len(shown)} more documents not listed. Call list_documents again "
                f"with collection='{name}' and a prefix to see them"
                + (f"; the folders are: {folders}." if folders else ".")
            )
        return section, unreadable

    def changes_section(
        name: str,
        store: DocumentStore,
        prefix: str,
        bounds: tuple[datetime.datetime | None, datetime.datetime | None],
        changed_since: str,
        changed_before: str,
    ) -> tuple[str, dict[str, str]]:
        """A collection's documents that changed within *bounds*, newest first, and its unreadable files there."""
        since, before = bounds

        def in_window(info) -> bool:
            if info.changed is None:  # Could not be stat'ed, so it may have changed: reported, never dropped.
                return True
            changed = _to_the_second(info.changed)
            return (since is None or changed >= since) and (before is None or changed <= before)

        window = [info for info in store.inventory(prefix or None) if in_window(info)]
        documents = sorted((i for i in window if i.unreadable is None), key=lambda i: i.changed, reverse=True)
        unreadable = {info.path: info.unreadable for info in window if info.unreadable is not None}
        shown = documents[:LIST_DOCUMENTS_LIMIT]
        if documents:
            section = f"{name}:\n" + "\n".join(f"- {info.path} ({_change_label(info)})" for info in shown)
        else:
            if changed_since and changed_before:
                described = f"between {changed_since} and {changed_before}"
            else:
                described = f"since {changed_since}" if changed_since else f"at or before {changed_before}"
            section = f"{name}:\nNo documents changed {described}" + (f" under {prefix}." if prefix else ".")
        if len(documents) > len(shown):
            # Inclusive, and to the second: the boundary shown is floored, so an exclusive or finer one would
            # skip the unseen documents changed in the same second as the oldest shown.
            oldest = _to_the_second(shown[-1].changed).isoformat()
            arguments = [f"collection={name!r}"]
            arguments += [f"prefix={prefix!r}"] if prefix else []
            arguments += [f"changed_since={changed_since!r}"] if changed_since else []
            arguments += [f"changed_before={oldest!r}"]
            section += (
                f"\nNote: {len(documents) - len(shown)} older changes not listed. Call "
                f"list_documents({', '.join(arguments)}) to see them; it repeats any changed in the same "
                "second as the oldest shown."
            )
        return section, unreadable

    @tool
    def list_documents(
        collection: str = "", prefix: str = "", changed_since: str = "", changed_before: str = ""
    ) -> str:
        """List document paths by collection, or only those that changed in a time window.

        Opens by naming each listed collection, whether it is writable or read-only, and what it holds where
        that is described, then lists its paths. Collections are folders the user adds files to directly, so
        call this before concluding a document does not exist. Files found unreadable are listed with why. A
        large collection is listed in part, with its folders and their sizes: narrow to one with prefix.

        With changed_since or changed_before, lists only the documents that changed in that window, newest
        first, each with when it changed in the folder. A copied or synced file keeps its original's edit
        date, so when that is older it is shown as well ("last edited"): the content may be older than its
        arrival.

        Args:
            collection: List only this collection. Omit to list them all.
            prefix: Only list paths starting with this, e.g. "/Papers/".
            changed_since: Only documents that changed at or after this ISO-8601 time with a UTC offset, e.g.
                "2026-12-15T09:00:00-08:00".
            changed_before: Only documents that changed at or before this time, in the same form.
        """
        bounds = None
        if changed_since or changed_before:
            since = _change_bound("changed_since", changed_since) if changed_since else None
            before = _change_bound("changed_before", changed_before) if changed_before else None
            for bound in (since, before):
                if isinstance(bound, str):
                    return bound
            if since is not None and before is not None and since > before:
                return (
                    f"changed_since={changed_since!r} is after changed_before={changed_before!r}, so no change "
                    "can fall between them."
                )
            bounds = (since, before)
        held = snapshot()
        described = dict(current_descriptions())
        if collection:
            resolved = resolve(collection, held)
            if isinstance(resolved, str):
                return resolved
            listed = [resolved]
            # Narrowed listings carry the access label too: the truncation note below sends a model here, and
            # one that never sees the overview otherwise guesses a collection's access from its name.
            sections = ["Collection:\n" + overview_line(resolved[0], described)]
        else:
            listed = list(held.items())
            sections = ["Collections:\n" + "\n".join(overview_line(name, described) for name in held)]
        advise_export = False
        for name, store in listed:
            if bounds is None:
                section, unreadable = paths_section(name, store, prefix)
            else:
                section, unreadable = changes_section(name, store, prefix, bounds, changed_since, changed_before)
            # Reported because a file the user placed in the folder that never becomes a document is otherwise
            # indistinguishable, to the model, from one that was never placed there.
            if unreadable:
                reasons = list(unreadable.items())
                section += f"\nNote: {len(unreadable)} file(s) in {name} could not be read:\n"
                section += "\n".join(f"- {path}: {reason}" for path, reason in reasons[:LIST_DOCUMENTS_LIMIT])
                if len(reasons) > LIST_DOCUMENTS_LIMIT:
                    section += f"\n... and {len(reasons) - LIST_DOCUMENTS_LIMIT} more"
                advise_export = advise_export or "not UTF-8 text" in unreadable.values()
            sections.append(section)
        listing = "\n\n".join(sections)
        if advise_export:
            listing += "\n\nFor files that are not UTF-8 text, tell the user to export them to Markdown or plain text."
        return listing

    @tool
    def read_document(path: str, collection: str = "", max_lines: int = 2000, offset: int = 1) -> str:
        """Read a document by path, up to max_lines lines starting at line offset.

        If the result says it was truncated, call again with the offset it names before drawing any
        conclusion from it: a partial document reads exactly like a complete one. A PDF reads as its
        extracted text.

        Args:
            path: The document's path in its collection, e.g. "/Papers/attention.pdf".
            collection: The collection holding it. May be omitted only when one collection is held.
            max_lines: Maximum number of lines to return (default 2000).
            offset: 1-indexed line to start reading from (default 1, the start).
        """
        complaint = _window_complaint(offset=offset, limit=max_lines, limit_name="max_lines", unit="line")
        if complaint:
            return complaint
        held = snapshot()
        resolved = resolve(collection, held)
        if isinstance(resolved, str):
            return resolved
        name, store = resolved
        try:
            content = store.read(path)
        except KeyError:
            reason = store.unreadable_reason(path)
            if reason:
                return f"{path} in the '{name}' collection cannot be read: {reason}."
            return f"No document found at {path} in the '{name}' collection."
        lines = content.splitlines()
        if offset > len(lines) and offset > 1:
            return _past_end(offset=offset, total=len(lines), unit="line", describe=path)
        # As in make_document_tools: a whole read permits a later replacement, and a windowed one revokes it.
        if offset == 1 and len(lines) <= max_lines:
            shown_whole.add((name, digest(content)))
        else:
            shown_whole.discard((name, digest(content)))
        return _window(lines, offset=offset, limit=max_lines, unit="line", tool=reread(path, name, held), join="\n")

    @tool
    def search_documents(query: str, collections: list[str] | None = None, n_results: int = 8) -> str:
        """Search documents for the passages most relevant to a query, best first.

        Searches every held collection unless collections narrows it. Each result cites its collection,
        path, and heading or PDF page, then the passage; read_document returns the whole document. Pass
        the result's [collection] to read_document as its collection. A note at the end says when results
        may be incomplete.

        Args:
            query: A question or keywords.
            collections: Names of the collections to search. Omit to search them all.
            n_results: Maximum number of passages to return (default 8).
        """
        held = snapshot()
        if collections:
            unknown = [name for name in collections if name not in held]
            if unknown:
                named = ", ".join(f"'{name}'" for name in unknown)
                return f"No collection named {named}. The collections held are: {names(held)}."
            selected = {name: store for name, store in held.items() if name in collections}
        else:
            selected = held
        if n_results < 1:
            return f"n_results must be 1 or greater, got {n_results}"
        failures: dict[str, Exception] = {}
        try:
            found = search_collections(selected, query, n_results, rerank=rerank, on_error=failures.__setitem__)
        except Exception as exc:
            return f"Search failed, so there are no results: {type(exc).__name__}: {exc}"
        notes = [
            f"Note: could not search '{name}' ({type(exc).__name__}: {exc}); these results are from the "
            "other collections only."
            for name, exc in failures.items()
        ]
        statuses = {}
        for name, store in selected.items():
            if name in failures:
                continue
            try:
                # The search just refreshed this index; refreshing again would walk the folder a second time.
                statuses[name] = store.index_status(refresh=False)
            except Exception as exc:
                notes.append(
                    f"Note: could not tell whether '{name}' is fully indexed ({type(exc).__name__}: {exc}); "
                    "its results may be incomplete."
                )

        blocks = []
        for result in found:
            passage = result.passage
            header = f"[{result.collection}] {passage.path}"
            if passage.location:
                header += f" ({passage.location})"
            call = reread(passage.path, result.collection, held) if len(held) > 1 else ""
            block = f"{header}\n{_excerpt(passage.text.strip(), passage.path, call=call)}"
            if result.also_in:
                block += "\nalso in: " + ", ".join(f"{name}:{path}" for name, path in result.also_in)
            blocks.append(block)
        if not blocks:
            blocks.append("No matching passages found.")

        # Without these, a search over an index still being built reads as a search that found nothing. A
        # store whose embedding is failing is embedding nothing, so its progress is keyword indexing alone,
        # and once that is done there is nothing to wait for: the semantic-search note below says why. Files
        # that failed to index are left out of both numbers for the same reason; the problem note names them.
        embedding, keyword = [], []
        for status in statuses.values():
            if status.complete:
                continue
            if status.vectors and not status.has_problem("embedding"):
                embedding.append(status)
            elif status.indexed < status.files - status.failed:
                keyword.append(status)
        counts = []
        if embedding:
            done, total = sum(s.embedded for s in embedding), sum(s.files - s.failed for s in embedding)
            counts.append(f"{done} of {total} files embedded")
        if keyword:
            done, total = sum(s.indexed for s in keyword), sum(s.files - s.failed for s in keyword)
            counts.append(f"{done} of {total} files indexed")
        if counts:
            blocks.append(f"Note: indexing in progress ({', '.join(counts)}); results may be incomplete.")
        problems = []
        for name, status in statuses.items():
            for problem in status.problems:
                if problem.kind == "embedding" and status.vectors:
                    problems.append(
                        f"Note: semantic search is unavailable ({problem.message}); these are keyword matches only."
                    )
                else:
                    problems.append(f"Note: indexing problem in '{name}': {problem.message}")
        # A shared embedding model failing in several collections is one note, not one per collection.
        blocks.extend(dict.fromkeys(problems))
        blocks.extend(notes)
        return "\n\n".join(blocks)

    @tool
    def save_document(path: str, content: str, collection: str = "") -> str:
        """Save a document in a writable collection, creating it or replacing the whole thing.

        content becomes the entire document, so everything not repeated in it is deleted. Replacing a
        document you have not read in full is refused: to change part of one, use edit_document. PDFs are
        read-only.

        Args:
            path: The document's path in its collection, e.g. "/notes/standup.md".
            content: The full text of the document.
            collection: The collection to save in. May be omitted only when one collection is held.
        """
        resolved = resolve_writable(collection, snapshot())
        if isinstance(resolved, str):
            return resolved
        name, store = resolved
        # A PDF is left to the store's own refusal: these would send the model to read it, which cannot help.
        is_pdf = path.strip().lower().endswith(".pdf")
        try:
            existing = store.read(path)
        except KeyError:
            existing = None
            # read() also raises for a file that is there but unreadable, which a write would destroy unseen.
            reason = None if is_pdf else store.unreadable_reason(path)
            if reason:
                return _refuse_unreadable(path, reason, f" in the '{name}' collection")
        if existing is not None and not is_pdf and (name, digest(existing)) not in shown_whole:
            total = len(existing.splitlines())
            return (
                f"Refusing to replace {path} in the '{name}' collection: you have not been shown its current "
                f"text in full ({total} {'line' if total == 1 else 'lines'}), so a replacement would delete "
                "content you have never seen. Read it in full first (read_document with max_lines at least "
                f"{total}), or use edit_document to change part of it without replacing the rest."
            )
        try:
            store.write(path, content)
        except ValueError as exc:
            return str(exc)
        shown_whole.add((name, digest(content)))
        return f"Saved {path} in the '{name}' collection."

    @tool
    def edit_document(path: str, old_str: str, new_str: str, collection: str = "") -> str:
        """Replace one exact occurrence of old_str with new_str in a document in a writable collection.

        Use this rather than save_document to change part of a document: it leaves the rest untouched and
        needs no re-reading. old_str must appear exactly once; if it appears zero times or several, nothing
        is written. PDFs are read-only.

        Args:
            path: The document's path in its collection, e.g. "/notes/standup.md".
            old_str: Exact text to find, unique within the document.
            new_str: Text to replace it with. Pass an empty string to delete it.
            collection: The collection holding it. May be omitted only when one collection is held.
        """
        resolved = resolve_writable(collection, snapshot())
        if isinstance(resolved, str):
            return resolved
        name, store = resolved
        try:
            before = store.read(path)
            store.edit(path, old_str, new_str)
        except KeyError:
            return f"No document found at {path} in the '{name}' collection."
        except ValueError as exc:
            return str(exc)
        if (name, digest(before)) in shown_whole:
            shown_whole.add((name, digest(store.read(path))))
        return f"Edited {path} in the '{name}' collection: replaced 1 occurrence."

    @tool
    def delete_document(path: str, collection: str = "") -> str:
        """Delete one document from a writable collection by moving it to that collection's .trash folder.

        Use this to remove a document, never a shell command or code. The document leaves listings and
        search at once. The file stays in .trash, so the user can move it back. Works on PDFs too.

        Args:
            path: The document's path in its collection, e.g. "/notes/standup.md".
            collection: The collection holding it. May be omitted only when one collection is held.
        """
        resolved = resolve_writable(collection, snapshot())
        if isinstance(resolved, str):
            return resolved
        name, store = resolved
        try:
            trashed = store.trash(path)
        except KeyError:
            return f"No document found at {path} in the '{name}' collection."
        except ValueError as exc:
            return str(exc)
        except OSError as exc:
            return f"Could not delete {path} from the '{name}' collection: {exc}"
        return f"Deleted {path} from the '{name}' collection. The file is now at {trashed} in its folder."

    tools = [list_documents, read_document, search_documents]
    if writable:
        tools += [save_document, edit_document, delete_document]
    return tools


DEFAULT_SUBAGENT_SYSTEM_MESSAGE = (
    "You are a focused sub-agent handling one delegated subtask in isolation. You do not share "
    "memory or conversation history with other agents. Use the tools available to you to complete "
    "the task, and return a single complete, self-contained answer as plain text."
)


def _subagent_first_line(spec: dict) -> str:
    lines = spec["system_message"].strip().splitlines()
    return lines[0] if lines else "(no description)"


def _subagent_docstring(agent_types: Optional[dict[str, dict]]) -> str:
    """Build the ``spawn_subagent`` docstring; its first paragraph becomes the model-facing description.

    In typed mode the menu of ``agent_type`` names is folded into that first paragraph (the ``@tool``
    decorator keeps only the first paragraph), so the model sees the available specialists.
    """
    if agent_types is None:
        return (
            "Delegate an independent subtask to a fresh general-purpose sub-agent with its own "
            "isolated context, and return its final answer. The sub-agent shares no conversation "
            "history with you or with other sub-agents, so give it a complete, self-contained task. "
            "Emit multiple calls to this tool in a single turn to run subtasks in parallel.\n\n"
            "Args:\n"
            "    task: A complete, self-contained description of the subtask to delegate."
        )
    menu = "; ".join(f"{name} — {_subagent_first_line(spec)}" for name, spec in sorted(agent_types.items()))
    return (
        "Delegate an independent subtask to a fresh specialized sub-agent (chosen by agent_type) and "
        "return its final answer; each runs in isolation with its own context and tools. Emit multiple "
        "calls to this tool in a single turn to run subtasks in parallel. "
        f"Available agent_type values: {menu}.\n\n"
        "Args:\n"
        "    agent_type: Which specialist to delegate to (one of the names listed above).\n"
        "    task: A complete, self-contained description of the subtask to delegate."
    )


# Every key a typed ``agent_types`` spec may carry. Closed rather than open because an ignored key reads
# exactly like an applied one: a misspelled ``"thinkng"`` or a hopeful ``"temperature"`` would leave the
# spawned agent at its default with nothing raised anywhere, and the caller believing otherwise.
SUBAGENT_SPEC_KEYS = frozenset(
    {
        "system_message",
        "tools",
        "model",
        "thinking",
        "generate_kwargs",
        "max_iterations",
    }
)

# The keys a spec once carried that now go through ``build_agent``: each is a live object hooking into the
# worker's loop, so a spec that names one is told where it went rather than just that it is unknown.
_REMOVED_SPEC_KEYS = frozenset({"compaction", "inbox", "tool_approval", "tool_groups"})


def _check_compaction(compaction, where: str) -> None:
    """Reject a non-callable compaction at factory-call time, naming where it came from.

    Deferring this to the first spawn would surface it as a ``TypeError`` from inside the child's tool
    loop, i.e. as a *tool* failure the parent model would try to recover from, which is the wrong reader
    for a programmer error.
    """
    if compaction is not None and not callable(compaction):
        raise ValueError(f"{where} must be a callable taking and returning list[dict], got {compaction!r}.")


def _check_inbox(inbox, where: str) -> None:
    """Reject a value that is not an ``Inbox`` at factory-call time, naming where it came from.

    ``_check_compaction``'s argument exactly: deferred, this surfaces from inside the child's tool
    loop as ``AttributeError: 'str' object has no attribute 'reader'``, which the parent loop turns
    into a *tool* failure the parent model is asked to recover from. A programmer error reported to
    a model is the wrong reader. ``Inbox`` is ``runtime_checkable``, so the check costs one line.
    """
    if inbox is not None and not isinstance(inbox, Inbox):
        raise ValueError(f"{where} must implement Inbox (a reader() method), got {inbox!r}.")


def _validate_subagent_config(
    max_depth: int, agent_types: Optional[dict[str, dict]], compaction=None, inbox=None, timeout=None
) -> None:
    """Raise ``ValueError`` for programmer errors at factory-call time (failures apparent)."""
    if max_depth < 1:
        raise ValueError(f"max_depth must be >= 1 (got {max_depth}).")
    # `bool` first, because it is an int subclass: `timeout=True` would otherwise be a one-second timeout.
    if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0):
        raise ValueError(f"timeout must be a positive number of seconds, or None (got {timeout!r}).")
    _check_compaction(compaction, "compaction")
    _check_inbox(inbox, "inbox")
    if agent_types is not None:
        if not agent_types:
            raise ValueError("agent_types must be a non-empty dict, or None for a generic sub-agent.")
        for type_name, spec in agent_types.items():
            if "system_message" not in spec:
                raise ValueError(f"agent_types[{type_name!r}] is missing the required 'system_message' key.")
            unknown = set(spec) - SUBAGENT_SPEC_KEYS
            if unknown:
                hint = (
                    " Build that agent yourself with build_agent= to set it per type."
                    if unknown & _REMOVED_SPEC_KEYS
                    else ""
                )
                raise ValueError(
                    f"agent_types[{type_name!r}] has unknown key(s): {', '.join(sorted(unknown))}. "
                    f"A spec may carry: {', '.join(sorted(SUBAGENT_SPEC_KEYS))}.{hint}"
                )
            if "max_iterations" in spec:
                cap = spec["max_iterations"]
                # `bool` before `int`, because bool is an int subclass: `True` would otherwise be
                # accepted as a cap of 1. A cap below 1 is a loop that makes no model call at all.
                if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
                    raise ValueError(f"agent_types[{type_name!r}]['max_iterations'] must be an int >= 1, got {cap!r}.")


def _is_in_process_model(model) -> bool:
    """True for HuggingFace / LlamaCpp enum members, which load weights in-process rather than make requests."""
    try:
        from aimu.models.providers.hf.text import HuggingFaceModel

        if isinstance(model, HuggingFaceModel):
            return True
    except ImportError:
        pass
    try:
        from aimu.models.providers.llamacpp import LlamaCppModel

        if isinstance(model, LlamaCppModel):
            return True
    except ImportError:
        pass
    return False


def _spawn_timeout_kwargs(model, timeout: Optional[float]) -> dict:
    """The ``timeout`` constructor kwarg for one spawned client, or nothing.

    Nothing when unset, so the provider's own default stands, and nothing for an in-process provider, which
    makes no request to time out and whose constructor takes no ``timeout``. A string is resolved only to
    answer that question; the client is still built from the string, for the endpoint reason
    ``aimu.aio.tools.builtin._fresh_async_subagent_client`` gives.
    """
    if timeout is None:
        return {}
    from aimu.models.model_client import resolve_model

    resolved = resolve_model(model).model if isinstance(model, str) else model
    return {} if _is_in_process_model(resolved) else {"timeout": timeout}


# The spec keys that still mean something with a builder: "model" and "generate_kwargs" shape the client AIMU
# hands over, and "system_message" feeds only the tool's menu (it is also required). The builder never sees the
# spec, so it must apply the persona itself. Every other key configures an agent AIMU no longer constructs, so
# accepting one would read as applied while doing nothing.
_BUILDER_SPEC_KEYS = frozenset({"system_message", "model", "generate_kwargs"})


def _check_builder_config(build_agent, agent_types: Optional[dict[str, dict]], **construction) -> None:
    """Reject a ``build_agent`` that would leave other configuration silently unapplied, at factory-call time.

    With a builder the host constructs each worker, so every argument that only shapes AIMU's own
    construction (persona, tools, caps, gates) would be ignored, and an ignored argument reads exactly like an
    applied one. ``construction`` maps each such argument's name to whether it was set to a non-default value.
    """
    if build_agent is None:
        return
    if not callable(build_agent):
        raise ValueError(f"build_agent must be a callable (agent_type, client) -> Agent, got {build_agent!r}.")
    conflicts = sorted(name for name, is_set in construction.items() if is_set)
    if conflicts:
        hint = "Apply them inside build_agent instead."
        if "max_depth" in conflicts:
            hint += (
                " For max_depth, nest by giving the built agent its own spawn tool, passing events="
                " (and observer=, on the async surface) explicitly, since it inherits neither."
            )
        raise ValueError(
            f"build_agent constructs each sub-agent itself, so these arguments would be ignored: "
            f"{', '.join(conflicts)}. {hint}"
        )
    for type_name, spec in (agent_types or {}).items():
        unsupported = sorted(set(spec) - _BUILDER_SPEC_KEYS)
        if unsupported:
            raise ValueError(
                f"agent_types[{type_name!r}] has key(s) {', '.join(unsupported)} that build_agent would ignore: "
                f"with build_agent a spec may carry only {', '.join(sorted(_BUILDER_SPEC_KEYS))}, "
                "and the builder applies everything else itself."
            )


def _check_built_agent(agent, expected: type, public_name: str) -> None:
    """Raise ``TypeError`` for a ``build_agent`` that returned something other than the surface's ``Agent``.

    Both surfaces share this check and both have a class called ``Agent``, so the message qualifies the
    returned type's module and names the public path expected (``public_name``), not the defining module.
    """
    if not isinstance(agent, expected):
        returned = type(agent)
        qualified = returned.__qualname__
        if returned.__module__ != "builtins":
            qualified = f"{returned.__module__}.{qualified}"
        raise TypeError(f"build_agent returned {qualified}, expected {public_name} (or a subclass).")


def _subagent_overflow_result(agent_type: Optional[str], exc: BaseException) -> str:
    """The tool result for a spawn whose child ran out of context, written for the *parent model*.

    A ``ContextOverflowError`` message is composed for whoever built the client ("shorten the
    conversation, advertise fewer tools, compact history first"), and an uncaught exception reaches the
    model verbatim as ``Tool 'spawn_subagent' raised an error: <message>``. At this one seam the reader
    is a *different agent* than the one whose window filled, so that advice resolves against the
    parent's conversation instead of the child's. Observed: a delegating assistant read it that way,
    told its user the conversation had grown too long to spawn another worker, and stopped delegating,
    while the actual cause was a single oversized tool result inside one child.

    Returned rather than raised, because a full child is the model's to recover from (delegate again,
    narrower), like an unknown ``agent_type`` and unlike a bad spec key. The provider's own sentence is
    kept as evidence and disclaimed rather than dropped, since dropping it would hide which backend
    refused and why. A WARNING is logged either way, so the operator's copy of this does not depend on
    the model choosing to mention it.
    """
    who = f" {agent_type!r}" if agent_type else ""
    _logger.warning("A spawned sub-agent%s ran out of context: %s", who, exc)
    return (
        f"The sub-agent{who} started this task and filled its own context window before it could "
        "answer, so there is no result. Your conversation is not the cause, and none of it was sent: a "
        "sub-agent is built fresh for each call and starts from the task string alone, so what filled "
        f'its window is the tool output this task fetched. The provider reported: "{exc}" That quoted '
        "remediation is addressed to the program that built the sub-agent, not to you. Delegate again "
        "with a narrower task, split the work across several sub-agents, or tell the sub-agent to read "
        "long documents in windows rather than whole."
    )


def _subagent_missing_model_result(agent_type: Optional[str], exc: ModelNotInstalledError) -> str:
    """The tool result for a spawn whose model is not installed, written for the *parent model*.

    ``ModelNotInstalledError``'s message tells whoever built the client to pull the model. Read by the
    parent model, that is advice it cannot act on, and an uncaught error reads as a transient tool
    failure, so it would re-spawn the same specialist until its iterations ran out. Returned rather
    than raised for the reason ``_subagent_overflow_result`` is: the parent can still recover (do the
    work another way), while the fix itself belongs to the operator, who gets it in a WARNING.
    """
    who = f" {agent_type!r}" if agent_type else ""
    _logger.warning(
        "A spawned sub-agent%s could not start: model %r is not installed on %s. Install it with "
        'aimu.pull("ollama:%s") or construct its client with pull=True.',
        who,
        exc.model,
        exc.endpoint or "the default Ollama host",
        exc.model,
    )
    return (
        f"The sub-agent{who} could not start: its model {exc.model!r} is not installed on the model "
        "server. This is a setup problem that only whoever runs this program can fix: retrying will not "
        "help, and neither will rephrasing the task. Do the work another way: yourself, or with a "
        "different agent type."
    )


class _RunEndingWatch:
    """An event sink that forwards every event to ``sink`` and keeps how one run ended: its ``RunFinished``,
    and whether its last reply was cut off at the output limit.

    How a spawned run ended is recorded on its ``RunFinished`` and nowhere else the spawn tool can
    read, since ``run`` returns only the answer text. Watching the run's own events reads that
    published record rather than adding a second one to ``Agent``.
    """

    def __init__(self, sink: Optional[EventSink], run_id: str):
        self._sink = sink
        self._run_id = run_id
        self.finished: Optional[RunFinished] = None
        self.cut_off = False

    def __call__(self, event) -> None:
        if isinstance(event, RunFinished) and event.run_id == self._run_id:
            self.finished = event
        elif isinstance(event, ModelTurnFinished) and event.run_id == self._run_id:
            self.cut_off = event.stop_reason in TRUNCATED_STOP_REASONS
        if self._sink is not None:
            self._sink(event)


def _subagent_result(agent_type: Optional[str], answer: str, watch: _RunEndingWatch) -> str:
    """The tool result for a finished spawn: its answer, with a note when a limit cut it short.

    A worker cut off at its cap is unfinished by definition, but the answer its forced wrap-up wrote
    reads like any other, and the delegating model sees only that text. The wrap-up prompt asks the
    worker to say what it did not reach, and this note is the half that does not depend on the worker
    doing so. It leads rather than trails so a long answer cannot bury it, and it goes to the model
    only: an observer is still handed the worker's own text, the same split the overflow result makes.

    An answer cut off at the output limit gets a note for the same reason, and that worker had no chance
    to say anything about it.
    """
    who = f" {agent_type!r}" if agent_type else ""
    notes = []
    finished = watch.finished
    if finished is not None and finished.ended_by == "wrap_up":
        budget = f" of {finished.max_iterations} rounds" if finished.max_iterations else ""
        notes.append(
            f"[The sub-agent{who} reached its tool-use limit{budget} before it finished, and wrote the answer "
            "below without further tool calls. Treat it as possibly incomplete, and check it for parts of the "
            "task it says it did not reach.]"
        )
    if watch.cut_off:
        notes.append(
            f"[The sub-agent{who} ran out of output tokens while writing the answer below, so its end is missing. "
            "Do not present it as complete.]"
        )
    return "\n\n".join([*notes, answer])


def make_subagent_tool(
    model: Union[str, Model, BaseModelClient],
    *,
    system_message: str = DEFAULT_SUBAGENT_SYSTEM_MESSAGE,
    tools: Optional[list[Callable]] = None,
    agent_types: Optional[dict[str, dict]] = None,
    max_depth: int = 1,
    max_iterations: int = 10,
    concurrent_tool_calls: bool = True,
    deps: Any = None,
    tool_approval: Optional[Callable] = None,
    tool_name: str = "spawn_subagent",
    events: Optional[EventSink] = None,
    compaction: Optional[Callable[[list[dict]], list[dict]]] = None,
    inbox: Optional[Inbox] = None,
    build_agent: Optional[Callable[[Optional[str], BaseModelClient], Agent]] = None,
    timeout: Optional[float] = None,
) -> Callable:
    """Build a ``spawn_subagent`` tool that delegates subtasks to fresh, isolated sub-agents.

    This is AIMU's answer to dynamic sub-agent spawning (as in Claude Code's ``Task`` tool): the
    LLM decides at runtime to hand an independent subtask to a brand-new :class:`~aimu.agents.Agent`
    with its own context, rather than choosing among a fixed roster. It is the *dynamic complement*
    to :class:`~aimu.agents.OrchestratorAgent` (which wires a known set of workers up front); both
    reduce to ``subagent.run(task)`` — the difference is who decides the roster.

    Each invocation builds a fresh ``ModelClient(model)`` (its own message history — the
    :func:`aimu.agents.prebuilt._base.make_workers` isolation idiom), so concurrent spawns share no
    state. **Parallelism is free**: give the *parent* ``Agent`` ``concurrent_tool_calls=True`` and,
    when the model emits several ``spawn_subagent`` calls in one turn, they run concurrently
    (``ThreadPoolExecutor``). Genuine overlap is for cloud models — a single local model serializes on
    the GIL/CUDA, and a shared ``deps`` object handed to concurrent spawns must be thread-safe.

    Two shapes, chosen by ``agent_types``:

    * Generic (``agent_types=None``): the tool is ``spawn_subagent(task)`` — a fresh general-purpose
      sub-agent using ``system_message`` + ``tools``.
    * Typed (``agent_types`` given): the tool is ``spawn_subagent(agent_type, task)`` over a registry
      of named specialists (each value a dict with ``"system_message"`` and optional ``"tools"`` /
      ``"model"`` / ``"thinking"`` / ``"generate_kwargs"`` / ``"max_iterations"``, and nothing else -- an
      unrecognized spec key raises at factory-call time rather than being ignored, since an ignored key
      reads exactly like an applied one); the available names are listed in the tool description. An
      unknown ``agent_type``, by contrast, is returned to the model as a tool result (self-correction),
      not raised: that one is the model's mistake to recover from, where a bad spec key is the
      programmer's.
      ``"thinking"`` takes the same values as :class:`~aimu.agents.Agent`'s field and is read with
      ``.get()``, so a spec omitting it leaves the spawned agent at ``None`` rather than inheriting
      anything from the caller: unlike ``"model"``, which falls back to the model this factory was
      built with, there is no factory-level thinking tier to fall back to.
      ``"generate_kwargs"`` is a dict assigned to the spawned client's ``default_generate_kwargs``, so it
      applies to every request that sub-agent makes. Like ``"thinking"`` and unlike ``"model"``, an
      omitted key inherits nothing: there is no factory-level generation tier, so a caller with one
      default across a roster writes it into each spec. Only the keys a spec names are set, which matters
      because this tier sits *above* the model card in the precedence chain -- a filled-in default would
      shadow a card's own tuned profile.
      ``"max_iterations"`` is the spawned agent's tool-loop cap, and it is the one key besides ``"model"``
      with a factory-level tier beneath it: an omitted key falls back to this factory's own
      ``max_iterations`` rather than inheriting nothing, which is what lets one default cover a roster
      without being written into each spec. It must be an int >= 1, checked at factory-call time, because
      ``bool`` is an ``int`` subclass (so ``True`` would read as a cap of 1) and a cap below 1 is a loop
      that makes no model call at all.
      A spec describes the worker; a hook into the worker's loop goes through ``build_agent``. Of the
      six keys ``"system_message"`` is required and the rest are read with ``.get()`` (``"tools"`` holds
      callables, which is the reason a spec exists). Compaction, an inbox, an approval gate, and tool groups are live
      objects that hook into the loop, so they are not spec keys: a roster-wide one stays on this factory
      (``compaction=``, ``inbox=``, ``tool_approval=``), and a per-type one is set by constructing the
      agent in ``build_agent``. A spec naming one of those four raises as an unknown key, with a pointer
      here. Without a builder a spawned worker gets no tool groups, since there is no factory-level
      ``tool_groups``. Compaction itself is unchanged: :class:`~aimu.agents.Agent` still takes it.

    A spawned sub-agent that runs out of context does not raise: the ``ContextOverflowError`` becomes a
    tool result naming the *sub-agent's* window as the one that filled. Uncaught, it would reach the
    parent model as ``Tool 'spawn_subagent' raised an error: <message>``, and every provider's message
    tells its reader to shorten *the conversation*, which at this seam is the wrong conversation. See
    :func:`_subagent_overflow_result`. ``compaction`` is the other half of that story and the half that
    prevents the failure rather than explaining it, though only for growth spread over many rounds: a
    single tool result too large for the window is the *tool's* to cap, since compaction cannot drop the
    most recent group without orphaning the call it answers.

    ``max_depth`` (default 1) is the recursion guard: it counts the caller's agent as level 1, so the
    default gives spawned sub-agents *no* spawn tool of their own. ``max_depth=2`` lets one more level
    spawn, and so on; the nested tool is rebuilt with a decremented depth, so recursion is finite. With
    ``build_agent``, ``max_depth`` must stay at 1 (AIMU does not construct the agent that would carry the
    nested tool): to nest, give the built agent its own spawn tool, and pass it ``events=`` (and, on the
    async surface, ``observer=``) explicitly, since a host-built nested tool inherits neither.

    Args:
        model: A ``Model`` enum member, a ``"provider:model_id"`` string, or a ``BaseModelClient``
            to clone the model from (a fresh client is built per spawn regardless — the live client
            is never shared).
        system_message: Persona for generic sub-agents.
        tools: Tools each generic sub-agent receives (``None`` = text-only).
        agent_types: Optional registry that switches the tool to typed mode.
        max_depth: Spawn levels permitted, counting the caller's agent as 1 (must be >= 1).
        max_iterations: Tool-loop cap forwarded to each spawned agent.
        concurrent_tool_calls: Applied to *spawned* agents (so nested spawns overlap). The parent's
            own concurrency is set by its author.
        deps: ``ToolContext.deps`` passed to each spawned agent.
        tool_approval: Callback ``(name, arguments) -> bool`` (may be a coroutine) run before each of
            the sub-agent's tool calls; returning False appends a refusal instead of executing the tool.
            Matches :class:`~aimu.agents.Agent`/:meth:`~aimu.agents.Agent.run`'s ``tool_approval`` semantics.
        tool_name: Name of the produced tool (mint several differently-named spawn tools on one agent).
        events: The sink each spawned child reports to. It has to be passed explicitly: a spawn
            builds a fresh client per call, which is outside the client family a caller's scoped
            per-run override reaches, so a delegated run is otherwise invisible to a caller
            measuring the whole turn. Each spawn passes it to the child's ``run`` wrapped in a
            ``_RunEndingWatch``, which forwards every event and keeps the child's ``RunFinished``
            so the tool can say when the round cap ended the child.
        compaction: A ``list[dict] -> list[dict]`` callable applied to every request of every spawned
            agent, so a long-running worker sends a trimmed context rather than dying in it; its own
            history stays whole. The parent's requests are untouched: this reaches the child's only. A
            per-type policy is built into the agent in ``build_agent``.
        inbox: An :class:`~aimu.agents.inbox.Inbox` source of mid-run messages for every
            spawned agent. Each spawn opens its own reader from it, so several spawns (or nested
            ones) sharing one source never share a cursor. A per-type inbox is built into the agent in
            ``build_agent``. A nested spawn tool (``max_depth > 1``) carries **this** factory-level source
            to the grandchildren it builds, by the same argument as ``max_iterations``: a nested tool
            serves the whole roster again, so it is built from the factory's tier.
        timeout: The request timeout, in seconds, of every client a spawn builds, passed to the provider's
            constructor as ``timeout``. ``None`` (default) leaves each provider's own default, which for Ollama
            is no timeout, so a stalled server holds the spawn, and with it the parent's turn, indefinitely.
            Withheld from in-process providers (HuggingFace, LlamaCpp), which make no request to time out.
            A client shape rather than an agent setting, so it applies with ``build_agent`` too (the client
            the builder receives carries it), and a nested spawn tool carries it like ``max_iterations``.
        build_agent: A host-supplied ``(agent_type, client) -> Agent`` that constructs each worker, so a
            host needing a setting AIMU's spec has no key for (a subclass, a different gate per worker)
            does not wait on a new key. Called synchronously once per spawn; ``agent_type`` is ``None`` in
            generic mode, and ``client`` is the fresh one AIMU builds per spawn from the spec's
            ``"model"`` (or this factory's ``model``) with the spec's ``"generate_kwargs"`` applied. Any
            :class:`~aimu.agents.Agent` subclass is accepted; anything else raises ``TypeError``. The
            returned agent is then run exactly as AIMU's own worker is (run id, ``parent_run_id``, round-cap
            note, overflow and missing-model results).

            The builder must return a **new** agent on every call: one cached per type would share a client
            and its history between concurrent spawns, which is the isolation this tool exists to give. The
            agent's ``name`` is the run's identity (``new_run_id(agent.name)``, the observer's ``spawn_id``,
            the inbox reader's label), so name it ``subagent-<agent_type>`` for the ids AIMU's own workers
            carry. The run reports to this factory's ``events`` when it is set; otherwise to a sink the
            builder set on the agent itself (``Agent(events=...)``).

            The builder owns construction, so the other construction arguments (``system_message``,
            ``tools``, ``max_iterations``, ``concurrent_tool_calls``, ``deps``, ``tool_approval``,
            ``compaction``, ``inbox``, ``max_depth``) must stay at their defaults and a spec may carry only
            ``"system_message"``, ``"model"`` and ``"generate_kwargs"``; both raise at factory-call time
            rather than being ignored. Of those three, ``"model"`` and ``"generate_kwargs"`` shape the
            client the builder receives, but ``"system_message"`` feeds only the tool's menu: the builder
            is not handed the spec, so it must apply the persona itself (e.g. by closing over
            ``agent_types[agent_type]``). A builder builds every type, so a roster cannot mix built and
            plain types: build the plain ones from their own spec data in the builder, or mint two spawn
            tools with different ``tool_name`` values. An exception the builder raises propagates, as a
            construction error does without one.

    Example::

        from aimu.tools.builtin import make_subagent_tool, web

        spawn = make_subagent_tool("anthropic:claude-sonnet-4-6", tools=web)
        agent = Agent(client, "Break the request into subtasks and spawn a sub-agent for each.",
                      tools=[spawn], concurrent_tool_calls=True)
        print(agent.run("Compare the GDP growth of France, Japan, and Brazil since 2019."))
    """
    from aimu.models.base import BaseModelClient

    _validate_subagent_config(max_depth, agent_types, compaction, inbox, timeout)
    _check_builder_config(
        build_agent,
        agent_types,
        system_message=system_message != DEFAULT_SUBAGENT_SYSTEM_MESSAGE,
        tools=tools is not None,
        max_iterations=max_iterations != 10,
        concurrent_tool_calls=concurrent_tool_calls is not True,
        deps=deps is not None,
        tool_approval=tool_approval is not None,
        compaction=compaction is not None,
        inbox=inbox is not None,
        max_depth=max_depth != 1,
    )

    # Normalize to an enum/string the sub-agent client is rebuilt from each call (never share a live client).
    default_model = model.model if isinstance(model, BaseModelClient) else model

    def _build_client(model_override=None, generate_kwargs=None):
        from aimu.models.model_client import ModelClient

        chosen = model_override if model_override is not None else default_model
        client = ModelClient(chosen, **_spawn_timeout_kwargs(chosen, timeout))
        if generate_kwargs:
            # Copied, not aliased: the spec's dict is reused by every spawn of this agent_type, and a
            # client that later mutates its own defaults would otherwise edit the roster.
            client.default_generate_kwargs = dict(generate_kwargs)
        return client

    def _host_built_agent(agent_type: Optional[str], spec: dict):
        from aimu.agents.agent import Agent

        agent = build_agent(agent_type, _build_client(spec.get("model"), spec.get("generate_kwargs")))
        _check_built_agent(agent, Agent, "aimu.agents.Agent")
        return agent

    def _dispatch(agent, agent_type: Optional[str], task: str, ctx: Optional[ToolContext]) -> str:
        run_id = new_run_id(agent.name)
        # The factory sink wins; a sink the builder set on its own agent is the fallback, so it is not replaced.
        watch = _RunEndingWatch(events if events is not None else agent.events, run_id)
        try:
            parent_run_id = ctx.run_id if ctx is not None else None
            answer = agent.run(task, run_id=run_id, parent_run_id=parent_run_id, events=watch)
        except ContextOverflowError as exc:
            return _subagent_overflow_result(agent_type, exc)
        except ModelNotInstalledError as exc:
            return _subagent_missing_model_result(agent_type, exc)
        return _subagent_result(agent_type, answer, watch)

    def _build_agent(
        sys_msg: str,
        agent_tools: Optional[list[Callable]],
        name: str,
        model_override=None,
        thinking=None,
        generate_kwargs=None,
        max_iter=None,
    ):
        from aimu.agents.agent import Agent

        m = model_override if model_override is not None else default_model
        # Like the model above and unlike thinking or generate_kwargs, this key has a factory-level tier
        # to fall back to, so a spec omitting it inherits rather than getting nothing.
        cap = max_iterations if max_iter is None else max_iter
        child_tools = list(agent_tools or [])
        if max_depth > 1:
            # The factory-level cap, deliberately not `cap`: a nested spawn tool serves the whole roster
            # again, so it carries the factory's tier rather than the spec that happened to build it.
            child_tools.append(
                make_subagent_tool(
                    m,
                    system_message=system_message,
                    tools=tools,
                    agent_types=agent_types,
                    max_depth=max_depth - 1,
                    max_iterations=max_iterations,
                    concurrent_tool_calls=concurrent_tool_calls,
                    deps=deps,
                    tool_approval=tool_approval,
                    tool_name=tool_name,
                    events=events,
                    compaction=compaction,
                    inbox=inbox,
                    timeout=timeout,
                )
            )
        return Agent(
            _build_client(m, generate_kwargs),
            system_message=sys_msg,
            name=name,
            tools=child_tools,
            max_iterations=cap,
            concurrent_tool_calls=concurrent_tool_calls,
            deps=deps,
            tool_approval=tool_approval,
            thinking=thinking,
            events=events,
            compaction=compaction,
            inbox=inbox,
        )

    if agent_types is None:

        def spawn_subagent(task: str, ctx: Optional[ToolContext] = None) -> str:
            if build_agent is not None:
                agent = _host_built_agent(None, {})
            else:
                agent = _build_agent(
                    system_message,
                    tools,
                    name="subagent",
                )
            return _dispatch(agent, None, task, ctx)

    else:

        def spawn_subagent(agent_type: str, task: str, ctx: Optional[ToolContext] = None) -> str:
            spec = agent_types.get(agent_type)
            if spec is None:
                return (
                    f"Unknown agent_type {agent_type!r}. Available agent_type values: {', '.join(sorted(agent_types))}."
                )
            if build_agent is not None:
                return _dispatch(_host_built_agent(agent_type, spec), agent_type, task, ctx)
            agent = _build_agent(
                spec["system_message"],
                spec.get("tools", tools),
                name=f"subagent-{agent_type}",
                model_override=spec.get("model"),
                thinking=spec.get("thinking"),
                generate_kwargs=spec.get("generate_kwargs"),
                max_iter=spec.get("max_iterations"),
            )
            return _dispatch(agent, agent_type, task, ctx)

    spawn_subagent.__name__ = tool_name
    spawn_subagent.__qualname__ = tool_name
    spawn_subagent.__doc__ = _subagent_docstring(agent_types)
    return tool(spawn_subagent)


def make_web_tools(
    *,
    session=None,
    timeout: int = 15,
    max_content_chars: int = 20000,
    user_agent: Optional[str] = _DEFAULT_USER_AGENT,
):
    """Build ``find_forms``, ``submit_form``, and ``submit_json`` over one ``requests.Session``.

    The shared session preserves cookies across calls, so a GET-then-POST form flow
    works: ``find_forms`` scrapes hidden fields (including CSRF tokens) from the page,
    then ``submit_form`` echoes them back with the session's cookies intact.
    ``submit_json`` is the same thing for a JSON API, sending a typed object as the
    request body. Pass them to an agent alongside the stateless ``get_webpage_html``::

        agent = Agent(client, tools=[get_webpage_html, *make_web_tools()])

    Pass your own *session* to control its lifecycle or to share one across several tool
    sets; otherwise a fresh ``requests.Session`` is created. The session is also where
    **authentication belongs** (a bearer token in ``session.headers``, a cookie from a
    prior login): neither submit tool lets the model name a request header, so a
    credential the host configures here cannot be aimed at a host the model chooses.
    Pass ``user_agent=None`` to leave the session's own ``User-Agent`` in charge.

    Note: these fetch server-rendered HTML only and do not execute JavaScript, so
    JS-rendered (SPA) forms and anti-bot-protected pages are out of scope; a headless
    browser backend is a possible future addition.

    ``submit_form`` and ``submit_json`` perform writes, to **any URL the model names**,
    carrying whatever credentials the session holds. To require confirmation before one
    runs, gate it via the ``tool_approval`` hook, e.g. ``Agent(..., tool_approval=policy)``
    where the policy inspects the tool name (see docs/how-to/gate-tool-calls.md).
    """
    session = session or requests.Session()
    # Threaded into each request rather than set on the session: requests gives a
    # per-request header precedence over a session's, so setting it here would be
    # overridden by the one _request sends. (Before v0.33 this was a session-level
    # ``setdefault``, which never fired either -- requests.Session() already carries a
    # User-Agent -- so the parameter was silently ignored on every call.)
    requester = {"session": session, "timeout": timeout, "user_agent": user_agent}

    @tool
    def find_forms(url: str) -> str:
        """Fetch a web page and list its HTML forms and fields.

        Returns each form's index, submission URL, HTTP method, and fields (name, type,
        and current value), including hidden fields such as CSRF tokens. Use the reported
        method and URL with ``submit_form``, echoing back any hidden field values.

        Args:
            url: The URL of the page containing the form(s).
        """
        try:
            response = _fetch_html(url, **requester)
        except requests.RequestException as e:
            return f"Error fetching page: {e}"
        return _format_forms(_parse_forms(response.text, response.url))

    @tool
    def submit_form(url: str, method: str = "POST", data: Optional[dict] = None) -> str:
        """Submit data to a URL via GET or POST, reusing the shared session's cookies.

        ``method="POST"`` sends *data* as a form-encoded body; ``method="GET"`` sends it
        as query parameters (and, with no data, simply fetches the page using the session's
        cookies, e.g. to read a page behind a login). Returns the response status, final URL
        after redirects, and the response body (raw HTML, truncated) -- including when the
        status is an error, since the page a server returns with a 401 or a 422 usually says
        what was wrong with the submission.

        For a JSON API rather than an HTML form, use ``submit_json``.

        Args:
            url: The URL to submit to (the form's action URL from ``find_forms``).
            method: "POST" (default) or "GET".
            data: Mapping of field names to values to submit.
        """
        method = method.upper()
        if method not in ("GET", "POST"):
            return f"Unsupported method {method!r}; use 'GET' or 'POST'."
        field = "params" if method == "GET" else "data"
        try:
            response, note = _submit_request(url, method=method, **{field: data or {}}, **requester)
        except requests.RequestException as e:
            return f"Error submitting form: {e}"
        return _format_response(response, max_content_chars, note)

    @tool
    def submit_json(url: str, payload: dict, method: str = "POST") -> str:
        """Send a JSON request body to an API endpoint, reusing the shared session's cookies.

        For JSON APIs, as ``submit_form`` is for HTML forms. *payload* is sent as the
        JSON-encoded request body with the matching ``Content-Type``; pass it as a real
        object, not as a string containing JSON. Returns the response status, final URL
        after redirects, and the response body (truncated), including when the status is an
        error -- a 400 or 422 body normally names the field that was rejected, which is what
        a corrected retry needs.

        Authentication is the host's to configure on the session this tool was built with,
        so there is no way to set request headers from here.

        Args:
            url: The API endpoint to send the body to.
            payload: The JSON object to send as the request body.
            method: "POST" (default), "PUT", or "PATCH".
        """
        method = method.upper()
        if method not in ("POST", "PUT", "PATCH"):
            return f"Unsupported method {method!r}; use 'POST', 'PUT', or 'PATCH'."
        try:
            response, note = _submit_request(url, method=method, json=payload, **requester)
        except requests.RequestException as e:
            return f"Error submitting JSON: {e}"
        return _format_response(response, max_content_chars, note)

    return [find_forms, submit_form, submit_json]


#: The name of the tool :func:`make_history_tools` returns, which every agent with a compaction is given
#: and which :mod:`aimu.context.compaction`'s notes name.
HISTORY_TOOL_NAME = "get_message"


def make_history_tools(client: Any) -> list:
    """Build ``[get_message]``, which reads one message of *client*'s own history in full.

    The way back from a masked request. A compaction (see :mod:`aimu.context.compaction`) decides
    what each request sends and leaves the history whole, and a mask puts a note in place of the
    content it leaves out, naming the message by its position: "[Message 12, the result of search,
    is not shown here, to save context. get_message(12) returns it in full.]". This tool returns
    what the note replaced, read from ``client.messages``, which the compaction never touched.

    **Every agent with a compaction is given it**, without being listed in its ``tools``: a note that
    names a tool the model cannot call sends it into a refusal, and the only messages this reads are
    ones the agent was already shown. An agent whose own tools include one named ``get_message`` is
    refused at run time while it has a compaction, since that would be two tools with one name.

    It reads the live list, so it reaches a message added this turn as well as an old one, and works
    the same for a spawned worker, whose history is never stored anywhere else. A long message is
    returned in windows like ``read_file`` (``offset`` continues where a read stopped), because the
    message most worth getting back is often the oversized tool result that was masked for its size.
    A message's images come back as images (a :class:`~aimu.tools.ToolResult`) on the first window.
    """

    @tool
    def get_message(index: int, offset: int = 1, max_chars: int = 8000) -> str | ToolResult:
        """Read one earlier message of this conversation in full.

        To save context, a request can show an earlier message as a note such as "[Message 12, the
        result of search, is not shown here, to save context. get_message(12) returns it in full.]".
        This returns what that note replaced. Call it only when you need what was there; it is not
        needed for messages you can already read.

        Args:
            index: The message's number, as the note gives it.
            offset: The character to start from, 1 for the beginning. A read that stops early names
                the offset that continues it.
            max_chars: The most characters to return in one read.
        """
        complaint = window_complaint(offset=offset, limit=max_chars, limit_name="max_chars", unit="character")
        if complaint:
            return complaint
        messages = client.messages
        if not 0 <= index < len(messages):
            return f"There is no message {index}: this conversation has messages 0 to {len(messages) - 1}."
        message = messages[index]
        text = _render_history_message(index, message)
        if offset > len(text):
            return past_end(offset=offset, total=len(text), unit="character", describe=f"message {index}")
        shown = window(text, offset=offset, limit=max_chars, unit="character", tool=f"get_message({index})")
        images = _image_urls(message.get("content")) if offset == 1 else []
        return ToolResult(shown, images=images) if images else shown

    return [get_message]


def _render_history_message(index: int, message: dict) -> str:
    """One stored message as text: who it is from, its content, and any tool calls it made."""
    role = message.get("role", "?")
    header = (
        f"Message {index} ({role}" + (f", {message['name']}" if role == "tool" and message.get("name") else "") + ")"
    )
    parts = [header]
    content = message.get("content")
    if isinstance(content, str) and content:
        parts.append(content)
    elif isinstance(content, list):
        for block in content:
            if block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif block.get("type") == "image_url":
                parts.append("[image, shown below]")
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        arguments = function.get("arguments", {})
        rendered = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
        parts.append(f"Called {function.get('name', '?')} with {rendered}")
    return "\n".join(parts)


def _image_urls(content: Any) -> list[str]:
    if not isinstance(content, list):
        return []
    return [block["image_url"]["url"] for block in content if block.get("type") == "image_url"]


# Lines longer than this are clipped around the match in find_in_page, so one minified line
# cannot flood the result.
_FIND_LINE_CHARS = 300


def make_page_tools(
    *,
    directory: Optional[Path | str] = None,
    ranker: Optional[Callable[[str, list[str]], list[float]]] = None,
    top_k: int = 5,
    chunk_chars: int = 1200,
    opening_chars: int = 6000,
) -> list[Callable]:
    """Build ``fetch_page``, ``read_page``, and ``find_in_page`` over one page store.

    An agent reading several pages one after another fills its context with whole pages when
    each fetch returns the page. ``fetch_page`` stores the page instead and returns an outline
    plus the passages that best match the agent's question, verbatim, with their character
    offsets. ``read_page`` and ``find_in_page`` reach the rest of a stored page by its handle,
    without fetching it again::

        agent = Agent(client, tools=[builtin.web_search, *make_page_tools()])

    Args:
        directory: Keep pages as plain files here (``<handle>.md`` plus ``<handle>.json``),
            surviving the process. ``None`` keeps them in memory for the life of these tools.
            Nothing is evicted; a directory is the caller's to prune.
        ranker: Scores passages against a question: ``(question, passages) -> scores``, one
            score per passage, higher is more relevant, 0 for no match. Defaults to
            :func:`aimu.rag.bm25_scores`. An embedding model ranks paraphrases that share no
            words with the question, which BM25 cannot.
        top_k: The most passages ``fetch_page`` returns.
        chunk_chars: The longest passage, in characters.
        opening_chars: How much of the page ``fetch_page`` returns when there is no question,
            or when no passage matches it.

    Raises:
        ValueError: if ``top_k``, ``chunk_chars``, or ``opening_chars`` is less than 1.
    """
    for name, value in (("top_k", top_k), ("chunk_chars", chunk_chars), ("opening_chars", opening_chars)):
        if value < 1:
            raise ValueError(f"{name} must be 1 or greater, got {value}")
    store = PageStore(Path(directory) if directory is not None else None)
    score = ranker or bm25_scores

    def unknown(handle: str) -> str:
        return f"No page with handle {handle!r}. Handles look like page-0123456789ab and come from fetch_page."

    def render_outline(text: str) -> str:
        headings = outline(text)
        if not headings:
            return "Outline: none (the page has no headings)."
        lines = ["Outline:"]
        lines += [
            f"- {'#' * heading.level} {heading.title} (offset {heading.offset}, {heading.size} chars)"
            for heading in headings[:OUTLINE_LIMIT]
        ]
        if len(headings) > OUTLINE_LIMIT:
            lines.append(f"- ... and {len(headings) - OUTLINE_LIMIT} more headings")
        return "\n".join(lines)

    def render_passages(text: str, question: str) -> Optional[str]:
        passages = chunks(text, size=chunk_chars)
        scores = score(question, [passage.text for passage in passages])
        if len(scores) != len(passages):
            raise ValueError(f"ranker returned {len(scores)} scores for {len(passages)} passages")
        best = sorted(range(len(passages)), key=lambda index: scores[index], reverse=True)[:top_k]
        chosen = sorted(index for index in best if scores[index] > 0)
        if not chosen:
            return None
        lines = [f"Passages most relevant to the question ({len(chosen)} of {len(passages)}, in page order):"]
        for index in chosen:
            passage = passages[index]
            where = (
                f'[offset {passage.offset}, under "{passage.heading}"]'
                if passage.heading
                else f"[offset {passage.offset}]"
            )
            lines.append(f"{where}\n{passage.text.rstrip()}")
        return "\n\n".join(lines)

    @tool
    def fetch_page(url: str, question: str = "") -> str:
        """Fetch a web page or document and return the passages relevant to your question.

        Pass the question you are trying to answer, so that only the passages that match it come
        back rather than the whole page. Passages are verbatim, each with the character offset
        it starts at, and come with an outline of the page's headings. If they do not answer the
        question, read more with read_page at an offset from the outline, or search with
        find_in_page, before concluding the page does not say something: ranking matches words,
        so a passage that answers the question in other words can be missed.

        Args:
            url: The URL to fetch.
            question: What you want to find out from this page. Leave empty to get the opening
                of the page instead.
        """
        try:
            text = _fetch_document(url)
        except _FetchRefused as e:
            return str(e)
        page = store.put(url, text)
        header = f"Page {page.handle} ({url}): {len(text)} characters."
        first_line = text.split("\n", 1)[0]
        if first_line.startswith("Published:"):
            header += f"\n{first_line}"
        opening = _window(text, offset=1, limit=opening_chars, unit="character", tool="read_page")
        if question.strip():
            body = render_passages(text, question)
            if body is None:
                body = f"No passage matched the question's terms; showing the opening instead.\n\n{opening}"
        else:
            body = opening
        footer = (
            f'Read more with read_page("{page.handle}", offset=N); search with find_in_page("{page.handle}", "text").'
        )
        return "\n\n".join([header, render_outline(text), body, footer])

    @tool
    def read_page(handle: str, offset: int = 1, max_chars: int = 8000) -> str:
        """Read part of a page fetch_page already fetched, starting at a character offset.

        Args:
            handle: The page's handle from fetch_page, e.g. page-0123456789ab.
            offset: 1-indexed character to start reading from, e.g. a passage or outline offset.
            max_chars: Maximum characters to return (default 8000).
        """
        complaint = _window_complaint(offset=offset, limit=max_chars, limit_name="max_chars", unit="character")
        if complaint:
            return complaint
        page = store.get(handle)
        if page is None:
            return unknown(handle)
        if offset > len(page.text) and offset > 1:
            return _past_end(offset=offset, total=len(page.text), unit="character", describe=f"page {handle}")
        return _window(page.text, offset=offset, limit=max_chars, unit="character", tool="read_page")

    @tool
    def find_in_page(handle: str, text: str, max_matches: int = 20) -> str:
        """List the lines of a fetched page that contain some text, with the offset of each match.

        Matching is literal and case-insensitive, not a regular expression. Read from a match with
        read_page at its offset.

        Args:
            handle: The page's handle from fetch_page, e.g. page-0123456789ab.
            text: The text to look for.
            max_matches: Maximum matching lines to list (default 20).
        """
        if not text.strip():
            return "text must not be empty: pass the words to look for."
        if max_matches < 1:
            return f"max_matches must be 1 or greater, got {max_matches}"
        page = store.get(handle)
        if page is None:
            return unknown(handle)
        needle = text.lower()
        matches = []
        position = 0
        for line in page.text.splitlines(keepends=True):
            content = line.rstrip("\r\n")
            column = content.lower().find(needle)
            if column >= 0:
                # The match's own offset rather than its line's: on a long line (minified JSON, a PDF
                # paragraph extracted as one line) read_page at the line's start cannot reach it.
                matches.append((position + column + 1, column, content))
            position += len(line)
        if not matches:
            return f'No line in {handle} contains "{text}".'
        heading = f'{len(matches)} lines match "{text}"'
        if len(matches) > max_matches:
            heading += f"; showing the first {max_matches}"
        lines = [heading]
        for match_offset, column, content in matches[:max_matches]:
            if len(content) > _FIND_LINE_CHARS:
                center = column + len(needle) // 2
                start = max(0, min(center - _FIND_LINE_CHARS // 2, len(content) - _FIND_LINE_CHARS))
                end = start + _FIND_LINE_CHARS
                content = ("..." if start else "") + content[start:end] + ("..." if end < len(content) else "")
            lines.append(f"- offset {match_offset}: {content}")
        return "\n".join(lines)

    return [fetch_page, read_page, find_in_page]


# Curated subsets: pass one of these to ``tools=`` instead of importing every function.
web = [get_weather, get_web_content, get_webpage_html, web_search, wikipedia]


def select(tools, *, include=None, exclude=None) -> list[Callable]:
    """Narrow a tool list, by name or by tool, refusing a selector that matches nothing.

    *include* keeps only the named tools; *exclude* drops them; passing both applies
    *include* first. Each may hold tool names (``"read_file"``), the tool objects
    themselves, or a group to pass whole (``exclude=builtin.fs``), so blocking a group and
    re-allowing one member reads as what it is::

        # everything except the filesystem, plus reading
        tools = builtin.select(builtin.ALL_TOOLS, exclude=builtin.fs) + [builtin.read_file]

        # the filesystem, minus the parts that write
        tools = builtin.select(builtin.fs, exclude=["write_file", "edit_file"])

        # let it write files, but never run a command
        tools = builtin.select(builtin.ALL_TOOLS + builtin.fs, exclude=builtin.compute)

    The result is deduplicated by name, so concatenating overlapping groups (as the third
    example does) is safe.

    The reason this exists rather than a list comprehension is the ``ValueError``: a
    comprehension filtering on a misspelled name silently keeps the tool you meant to
    remove, and that failure is invisible at the call site -- it surfaces only as an agent
    doing something you thought you had forbidden. Only **string** selectors are checked,
    because only they can be misspelled: a tool passed by reference already failed at the
    call site if its attribute name was wrong, and a group legitimately names tools the list
    may not hold (``exclude=builtin.fs`` against ``ALL_TOOLS``, which carries only that
    group's read members). Deliberately not a pattern language -- no globs, no precedence
    rules to learn, and ``exclude=builtin.fs`` already says what ``fs.*`` would.
    """

    def parse(selector) -> tuple[set[str], set[str]]:
        """Return (every name in *selector*, just the ones given as strings)."""
        if selector is None:
            return set(), set()
        if isinstance(selector, str) or callable(selector):
            selector = [selector]
        spelled = {s for s in selector if isinstance(s, str)}
        return {s if isinstance(s, str) else s.__name__ for s in selector}, spelled

    available = {fn.__name__ for fn in tools}
    wanted, wanted_spelled = parse(include)
    unwanted, unwanted_spelled = parse(exclude)
    unknown = (wanted_spelled | unwanted_spelled) - available
    if unknown:
        raise ValueError(
            f"select() got {sorted(unknown)}, which name no tool in the given list. Available: {sorted(available)}"
        )

    chosen = tools if include is None else [fn for fn in tools if fn.__name__ in wanted]
    kept = [fn for fn in chosen if fn.__name__ not in unwanted]

    # Deduplicate by name, keeping the last of each -- which is the entry dispatch would have
    # resolved to anyway, so an intentional override still wins. Groups overlap now that
    # ``unscoped`` cuts across ``fs`` and ``compute``, so concatenating two of them is normal
    # and would otherwise advertise the same tool twice: wasted tokens on every request, and a
    # duplicate name some providers reject outright.
    by_name = {fn.__name__: fn for fn in kept}
    return list(by_name.values())


# Reads and writes together: a host handing over ``fs`` is handing over the filesystem, and
# :func:`select` is how it hands over less. ``ALL_TOOLS`` below lists the read members
# individually rather than splatting this group, on the ``compute`` precedent -- see the note
# there for why "everything" stops short of the destructive members.
fs = [list_directory, read_file, write_file, edit_file]
compute = [calculate, execute_python, run_command]
# Grouped apart from ``misc`` because an agent almost always wants a clock regardless of its role: an
# assistant scoped to filesystem work still has to resolve "by tomorrow morning". Bundled with ``echo``
# it could only be granted alongside it.
# Note: this name shadows the stdlib ``time`` module. Nothing here imports it (date work uses
# ``datetime``), and adding such an import would be silently rebound by this assignment.
time = [get_current_date_and_time, convert_time]
misc = [echo]

# The one group organized by reach rather than by subject, and the only one ``ALL_TOOLS``
# leaves out. These four let the model name a target anywhere this user can reach -- arbitrary
# code, an arbitrary command, an arbitrary path -- so what they touch is bounded by the account
# running the process and nothing else. Every other built-in either reads, computes, or writes
# somewhere AIMU chose (``generate_image`` saves under ``paths.output``), which is why the split
# is drawn here and not at "has a side effect".
#
# Named for what it is rather than ``ALL_SAFE_TOOLS``' complement, because safety is a property
# of a deployment and not of a tool: ``get_web_content`` will fetch an internal endpoint if the
# model names one, ``web_search`` hands the query to whatever SearXNG instance is configured, and
# ``generate_image`` spends real money on a cloud provider. Calling the remainder "safe" would
# promise something no list can deliver -- so this group is the named one, and the absence of a
# ``SAFE_TOOLS`` alias is deliberate.
#
# Use it to grant (``tools=builtin.web + builtin.unscoped``) or, more often, to deny:
#
#     builtin.select(builtin.ALL_TOOLS + builtin.fs, exclude=builtin.unscoped)
unscoped = [execute_python, run_command, write_file, edit_file]
image = [generate_image]
audio = [generate_audio]
speech = [generate_speech]

# ---------------------------------------------------------------------------
# Transcription (speech-to-text)
# ---------------------------------------------------------------------------

# Lazy singleton for the built-in transcription tool. Populated on first call
# via AIMU_TRANSCRIPTION_MODEL; raises if unset, nothing downloaded implicitly.
_transcription_client = None
_get_transcription_client = _lazy_client_getter("_transcription_client", "transcription_client")


@tool
def transcribe_audio(audio_path: str) -> str:
    """Transcribe speech from an audio file to text.

    audio_path is a local file path (wav, mp3, ogg, flac, m4a, webm).
    Returns the transcribed text as a plain string.

    Args:
        audio_path: Path to the audio file to transcribe.
    """
    return _get_transcription_client().transcribe(audio_path)


def make_transcription_tool(client):
    """Return a ``transcribe_audio`` tool bound to *client*.

    Use this when you want to control which transcription model the agent uses
    rather than relying on the ``AIMU_TRANSCRIPTION_MODEL`` singleton.

    Example::

        from aimu.models import TranscriptionClient, OpenAITranscriptionModel
        tc = TranscriptionClient(OpenAITranscriptionModel.WHISPER_1)
        agent = Agent(text_client, tools=[make_transcription_tool(tc)])
    """

    @tool
    def transcribe_audio(audio_path: str) -> str:
        """Transcribe speech from an audio file to text.

        Args:
            audio_path: Path to the audio file to transcribe.
        """
        return client.transcribe(audio_path)

    return transcribe_audio


transcription = [transcribe_audio]

# execute_python (and its explicit in-process opt-in, execute_python_in_process) and
# run_command are excluded from ALL_TOOLS: isolation, not containment, so they're opt-in.
# execute_python via builtin.compute or make_tools(allow_code_execution=True); run_command
# via builtin.compute only, since that flag says *code* execution and widening it would
# hand a shell to every caller already passing it.
ALL_TOOLS = [
    *misc,
    *time,
    get_weather,
    calculate,
    get_web_content,
    get_webpage_html,
    web_search,
    wikipedia,
    # The read members of ``fs``, not ``*fs``: this list is what ``make_tools()`` starts from and
    # what ``python -m aimu.tools.mcp`` serves cross-process, so "every built-in" has always meant
    # every *non-destructive* built-in -- the same reason ``calculate`` appears here and the rest
    # of ``compute`` does not. Opt in with ``make_tools(allow_file_writes=True)``, or by passing
    # ``builtin.fs`` directly.
    list_directory,
    read_file,
    *image,
    *audio,
    *speech,
    *transcription,
]
