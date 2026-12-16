import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import requests

from aimu.tools import builtin
from aimu.tools.client import MCPClient, MCPConnectionError
from aimu.tools.mcp import mcp

from fastmcp import FastMCP

# Use -m to avoid naming conflict: files named mcp.py shadow the `mcp` package
# when Python adds the script's directory to sys.path on direct execution.
ECHO_SERVER_FILE = str(Path(__file__).parent / "echo_server.py")

# A config's `command` is resolved against the subprocess PATH, which need not contain the
# interpreter running the tests (no bare `python` exists on a stock macOS PATH). `sys.executable`
# is the same interpreter, so the spawned server can import aimu. FastMCP's file= transport
# already defaults its interpreter this way.
SERVER_COMMAND = sys.executable


def _response_text(response) -> str:
    return response.content[0].text  # type: ignore[union-attr]


def test_mcp_client_with_config():
    config = {
        "mcpServers": {"aimu": {"command": SERVER_COMMAND, "args": ["-m", "aimu.tools.mcp"]}},
    }

    client = MCPClient(config=config)
    tools = client.list_tools()

    assert isinstance(tools, list)
    assert len(tools) > 0


def test_mcp_client_with_config_module():
    config = {
        "mcpServers": {
            "aimu": {"command": SERVER_COMMAND, "args": ["-m", "aimu.tools.mcp"]},
        }
    }

    client = MCPClient(config=config)
    tools = client.list_tools()

    assert isinstance(tools, list)
    assert len(tools) > 0


def test_mcp_client_with_file():
    # Uses a helper script not named mcp.py to avoid shadowing the `mcp` package.
    client = MCPClient(file=ECHO_SERVER_FILE)
    tools = client.list_tools()

    assert isinstance(tools, list)
    assert len(tools) > 0


def test_mcp_client_with_server():
    mcp = FastMCP("TestTools")

    @mcp.tool()
    def echo(echo_string: str) -> str:
        return echo_string

    client = MCPClient(server=mcp)
    tools = client.list_tools()

    assert isinstance(tools, list)
    assert len(tools) > 0

    response = client.call_tool("echo", {"echo_string": "test"})

    assert _response_text(response) == "test"

    # call the tools a second time to ensure the server is running
    response = client.call_tool("echo", {"echo_string": "test again"})

    assert _response_text(response) == "test again"


def test_mcp_client_as_tools():
    """as_tools() returns @tool-style callables that dispatch cross-process and carry specs."""
    mcp = FastMCP("TestTools")

    @mcp.tool()
    def shout(text: str) -> str:
        """Uppercase the text."""
        return text.upper()

    client = MCPClient(server=mcp)
    tools = client.as_tools()

    assert len(tools) == 1
    fn = tools[0]
    assert fn.__name__ == "shout"
    assert fn.__tool_is_async__ is False
    assert fn.__tool_is_streaming__ is False
    assert fn.__tool_spec__["function"]["name"] == "shout"
    # Calling the wrapper invokes the tool cross-process and returns plain text.
    assert fn(text="hi") == "HI"


def test_build_transport_url_builds_single_server_config():
    """url= expands to a one-server mcpServers config, folding in headers and auth."""
    from aimu.tools.client import _build_transport

    transport, client_auth = _build_transport(
        None, None, None, "https://mcp.example.com/sse", "tok", {"X-Api-Key": "k"}
    )
    assert transport == {
        "mcpServers": {"server": {"url": "https://mcp.example.com/sse", "headers": {"X-Api-Key": "k"}, "auth": "tok"}}
    }
    assert client_auth is None

    # url alone (no auth/headers) -> bare url entry.
    transport, client_auth = _build_transport(None, None, None, "https://mcp.example.com/mcp", None, None)
    assert transport == {"mcpServers": {"server": {"url": "https://mcp.example.com/mcp"}}}
    assert client_auth is None


def test_build_transport_forwards_non_string_auth_object():
    """A non-string auth provider (e.g. a configured OAuth) is returned as client_auth, with the bare url."""
    from aimu.tools.client import _build_transport

    class FakeOAuth:
        pass

    provider = FakeOAuth()
    transport, client_auth = _build_transport(None, None, None, "https://mcp.example.com/mcp", provider, None)
    assert transport == "https://mcp.example.com/mcp"
    assert client_auth is provider

    # A provider object cannot be combined with headers (OAuth doesn't fold custom headers here).
    with pytest.raises(MCPConnectionError, match="cannot be combined"):
        _build_transport(None, None, None, "https://mcp.example.com/mcp", provider, {"X-Api-Key": "k"})


def test_mcp_client_url_guards_raise_before_connecting():
    """The source/auth guards raise at construction, before any network connection."""
    # Two sources (config + url) violates exactly-one-of.
    with pytest.raises(MCPConnectionError, match="exactly one of"):
        MCPClient(config={"mcpServers": {}}, url="https://mcp.example.com/mcp")

    # auth/headers without url is meaningless.
    with pytest.raises(MCPConnectionError, match="apply only to a remote url"):
        MCPClient(file=ECHO_SERVER_FILE, auth="tok")
    with pytest.raises(MCPConnectionError, match="apply only to a remote url"):
        MCPClient(file=ECHO_SERVER_FILE, headers={"X-Api-Key": "k"})


def test_none_type_tool_response():
    mcp = FastMCP("TestTools")

    @mcp.tool()
    def none_response() -> None:
        return None

    client = MCPClient(server=mcp)
    tools = client.list_tools()

    assert isinstance(tools, list)
    assert len(tools) > 0

    response = client.call_tool("none_response", {})

    assert len(response.content) == 0


_UNSET = object()


def _mock_response(json_data=_UNSET, text=None, status_code=200):
    mock = MagicMock()
    mock.status_code = status_code
    mock.raise_for_status = MagicMock()
    if json_data is not _UNSET:
        mock.json.return_value = json_data
    if text is not None:
        mock.text = text
    return mock


FAKE_GEO_RESPONSE = {
    "results": [{"name": "London", "country": "United Kingdom", "latitude": 51.50853, "longitude": -0.12574}]
}

FAKE_WEATHER_RESPONSE = {
    "current": {
        "weather_code": 1,
        "temperature_2m": 20.0,
        "apparent_temperature": 18.0,
        "relative_humidity_2m": 60,
        "wind_speed_10m": 15.0,
    }
}


def test_get_weather_returns_data():
    client = MCPClient(server=mcp)
    with patch(
        "aimu.tools.builtin.requests.get",
        side_effect=[
            _mock_response(json_data=FAKE_GEO_RESPONSE),
            _mock_response(json_data=FAKE_WEATHER_RESPONSE),
        ],
    ):
        response = client.call_tool("get_weather", {"location": "London"})

    text = _response_text(response)
    assert "Mainly clear" in text
    assert "20.0" in text
    assert "London" in text
    assert "United Kingdom" in text


def test_get_weather_location_not_found():
    client = MCPClient(server=mcp)
    with patch("aimu.tools.builtin.requests.get", return_value=_mock_response(json_data={"results": None})):
        response = client.call_tool("get_weather", {"location": "unknownxyz"})

    assert "Location not found" in _response_text(response)


def test_get_weather_request_error():
    client = MCPClient(server=mcp)
    with patch("aimu.tools.builtin.requests.get", side_effect=requests.RequestException("timeout")):
        response = client.call_tool("get_weather", {"location": "London"})

    assert "Error fetching weather" in _response_text(response)


def test_get_weather_coordinates():
    client = MCPClient(server=mcp)
    with patch("aimu.tools.builtin.requests.get", return_value=_mock_response(json_data=FAKE_WEATHER_RESPONSE)):
        response = client.call_tool("get_weather", {"location": "51.5,-0.12"})

    text = _response_text(response)
    assert "20.0" in text
    assert "°C" in text


def test_get_weather_real_call():
    client = MCPClient(server=mcp)
    response = client.call_tool("get_weather", {"location": "London"})

    text = _response_text(response)
    if text.startswith("Error"):
        pytest.skip(f"Open-Meteo unavailable: {text}")
    assert "London" in text
    assert "°C" in text


def test_search_returns_results():
    fake_results = {
        "results": [
            {"title": "Python Docs", "url": "https://docs.python.org", "content": "Official Python docs."},
            {"title": "PyPI", "url": "https://pypi.org", "content": "Python package index."},
        ]
    }
    client = MCPClient(server=mcp)
    with patch("aimu.tools.builtin.requests.get", return_value=_mock_response(json_data=fake_results)):
        response = client.call_tool("web_search", {"query": "python", "num_results": 2})

    text = _response_text(response)
    assert "Python Docs" in text
    assert "https://docs.python.org" in text
    assert "1." in text and "2." in text


def test_search_no_results():
    client = MCPClient(server=mcp)
    with patch("aimu.tools.builtin.requests.get", return_value=_mock_response(json_data={"results": []})):
        response = client.call_tool("web_search", {"query": "xyzzy"})

    assert _response_text(response) == "No results found."


def test_search_request_error():
    client = MCPClient(server=mcp)
    with patch("aimu.tools.builtin.requests.get", side_effect=requests.RequestException("timeout")):
        response = client.call_tool("web_search", {"query": "python"})

    assert "Error contacting SearXNG" in _response_text(response)


def _mock_web_response(body: bytes, content_type: str):
    """A response the streamed fetch can actually read.

    _mock_response returns a MagicMock, whose iter_content yields a MagicMock rather
    than bytes, so the capped read cannot consume it.
    """
    mock = MagicMock()
    mock.status_code = 200
    mock.raise_for_status = MagicMock()
    mock.headers = {"content-type": content_type}
    mock.encoding = "utf-8"
    mock.iter_content = lambda chunk_size=1: iter([body])
    return mock


def test_get_web_content_returns_markdown():
    html = b"<html><head><title>Test</title></head><body><h1>Hello</h1><p>World</p></body></html>"
    client = MCPClient(server=mcp)
    with patch("aimu.tools.builtin.requests.request", return_value=_mock_web_response(html, "text/html")):
        response = client.call_tool("get_web_content", {"url": "https://example.com"})

    text = _response_text(response)
    assert "# Hello" in text
    assert "World" in text
    assert "<h1>" not in text  # tags converted, not passed through


def test_get_web_content_strips_script_and_style():
    html = b"<html><body><script>alert('x')</script><style>.a{}</style><p>Visible</p></body></html>"
    client = MCPClient(server=mcp)
    with patch("aimu.tools.builtin.requests.request", return_value=_mock_web_response(html, "text/html")):
        response = client.call_tool("get_web_content", {"url": "https://example.com"})

    text = _response_text(response)
    assert "Visible" in text
    assert "alert" not in text
    assert ".a{}" not in text


def test_get_web_content_request_error():
    client = MCPClient(server=mcp)
    with patch("aimu.tools.builtin.requests.request", side_effect=requests.RequestException("connection refused")):
        response = client.call_tool("get_web_content", {"url": "https://example.com"})

    assert "Error fetching page" in _response_text(response)


def test_list_directory_returns_entries():
    client = MCPClient(server=mcp)
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "file.txt").write_text("hello")
        Path(tmp, "subdir").mkdir()
        response = client.call_tool("list_directory", {"path": tmp})

    text = _response_text(response)
    assert "subdir/" in text
    assert "file.txt" in text


def test_list_directory_dirs_before_files():
    client = MCPClient(server=mcp)
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "aaa.txt").write_text("x")
        Path(tmp, "zzz").mkdir()
        response = client.call_tool("list_directory", {"path": tmp})

    lines = _response_text(response).splitlines()
    assert lines[0] == "zzz/"
    assert lines[1] == "aaa.txt"


def test_list_directory_missing_path():
    client = MCPClient(server=mcp)
    response = client.call_tool("list_directory", {"path": "/nonexistent/path/xyz"})
    assert "does not exist" in _response_text(response)


def test_list_directory_on_file():
    client = MCPClient(server=mcp)
    with tempfile.NamedTemporaryFile() as f:
        response = client.call_tool("list_directory", {"path": f.name})
    assert "Not a directory" in _response_text(response)


def test_read_file_returns_content():
    client = MCPClient(server=mcp)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("line one\nline two\nline three")
        name = f.name
    response = client.call_tool("read_file", {"path": name})
    text = _response_text(response)
    assert "line one" in text
    assert "line three" in text


def test_read_file_truncates_at_max_lines():
    client = MCPClient(server=mcp)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("\n".join(str(i) for i in range(10)))
        name = f.name
    response = client.call_tool("read_file", {"path": name, "max_lines": 3})
    text = _response_text(response)
    assert "truncated" in text
    assert "0" in text and "2" in text
    assert "9" not in text


def test_read_file_missing_path():
    client = MCPClient(server=mcp)
    response = client.call_tool("read_file", {"path": "/nonexistent/file.txt"})
    assert "does not exist" in _response_text(response)


def test_read_file_on_directory():
    client = MCPClient(server=mcp)
    with tempfile.TemporaryDirectory() as tmp:
        response = client.call_tool("read_file", {"path": tmp})
    assert "Not a file" in _response_text(response)


# ---------------------------------------------------------------------------
# builtin subgroups
# ---------------------------------------------------------------------------


def test_builtin_web_group_contains_expected_tools():
    names = {t.__name__ for t in builtin.web}
    assert names == {"get_weather", "get_web_content", "get_webpage_html", "web_search", "wikipedia"}


def test_builtin_fs_group_contains_expected_tools():
    names = {t.__name__ for t in builtin.fs}
    assert names == {"list_directory", "read_file", "write_file", "edit_file"}


def test_builtin_all_tools_still_exposed():
    assert builtin.calculate in builtin.ALL_TOOLS


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("2 + 2", "4"),
        ("(1250 * 1.08) / 12", "112.5"),
        ("2**10", "1024"),
        ("7 // 2 + 7 % 2", "4"),
        ("-3 + +1", "-2"),
        ("round(2**0.5, 4)", "1.4142"),
        ("max(1, sqrt(16), abs(-3))", "4.0"),
        ("floor(pi * 100) / 100", "3.14"),
    ],
)
def test_calculate_evaluates_arithmetic(expression, expected):
    assert builtin.calculate(expression) == expected


def test_calculate_refuses_xor_rather_than_answering_it():
    """`2^10` evaluates to 8 in Python, a wrong number that reads like a right one."""
    result = builtin.calculate("2^10")
    assert result.startswith("Error:")
    assert "**" in result


@pytest.mark.parametrize(
    "expression",
    [
        "().__class__.__base__.__subclasses__()",
        "[c for c in ().__class__.__mro__]",
        "__import__('os').getcwd()",
        "abs.__self__",
        "lambda: 1",
        "x + 1",
        "True + 1",
        "'a' * 3",
        "min(*[1, 2])",
        "round(number=1.5)",
    ],
)
def test_calculate_runs_nothing_outside_its_allowlist(expression):
    """The old `eval(expression, {"__builtins__": {}})` reached `os` through the first of these."""
    assert builtin.calculate(expression).startswith("Error:")


@pytest.mark.parametrize(
    "expression",
    [
        "9**9**9",  # stopped before the power is computed
        "2**5000 * 2**5000",  # each operand passes; only the bound after the multiplication catches it
        "max(2**9000, 1) * 2**9000",  # the bound after a call, then after the multiplication
        "2.0**100000",  # a float overflow rather than an int one
    ],
)
def test_calculate_refuses_a_result_too_large_rather_than_hanging(expression):
    assert "too large" in builtin.calculate(expression)


def test_calculate_refuses_a_round_whose_cost_hides_inside_the_call():
    """Rounding an int to ndigits computes 10**-ndigits first: `round(1, -10**8)` ran for minutes on
    two tiny arguments, which no result check sees."""
    assert builtin.calculate("round(1, -10**8)").startswith("Error:")
    assert builtin.calculate("round(1234, -2)") == "1200"


@pytest.mark.parametrize("expression", ["(-1)**0.5", "(-8)**(1/3)"])
def test_calculate_refuses_a_complex_result(expression):
    assert "not a real number" in builtin.calculate(expression)


@pytest.mark.parametrize("expression", ["1/0", "sqrt(-1)", "15%", "(" * 5000 + "1" + ")" * 5000])
def test_calculate_reports_a_bad_expression_as_an_error(expression):
    assert builtin.calculate(expression).startswith("Error:")


def test_calculate_description_names_every_function_it_accepts():
    """The model learns what it may write from the description alone, so the two must not drift."""
    from aimu.tools.builtin import _CALCULATE_NAMES

    for name in _CALCULATE_NAMES:
        assert name in builtin.calculate.__doc__


def test_multiple_tool_calls_client_reused():
    mcp = FastMCP("TestTools")

    @mcp.tool()
    def none_response() -> None:
        return None

    client = MCPClient(server=mcp)
    tools = client.list_tools()

    assert isinstance(tools, list)
    assert len(tools) > 0

    client.call_tool("none_response", {})
    mcp_client = client.client

    client.call_tool("none_response", {})

    assert mcp_client == client.client


# ---------------------------------------------------------------------------
# execute_python
# ---------------------------------------------------------------------------


def test_execute_python_stdout():
    result = builtin.execute_python('print("hello world")')
    assert "hello world" in result


def test_execute_python_last_expression():
    result = builtin.execute_python("2 + 2")
    assert "4" in result


def test_execute_python_stdout_and_expression():
    result = builtin.execute_python('print("x =", 5)\n5 * 5')
    assert "x = 5" in result
    assert "25" in result


def test_execute_python_uses_math_module():
    result = builtin.execute_python("import math\nmath.sqrt(16)")
    assert "4.0" in result


def test_execute_python_blocks_os_import():
    result = builtin.execute_python("import os")
    assert "Error" in result or "not available" in result or "ImportError" in result


def test_execute_python_blocks_open():
    result = builtin.execute_python("open('/etc/passwd')")
    assert "Error" in result or "NameError" in result


def test_execute_python_syntax_error():
    result = builtin.execute_python("def bad syntax")
    assert "SyntaxError" in result


def test_execute_python_runtime_error():
    result = builtin.execute_python("1 / 0")
    assert "Error" in result


def test_execute_python_no_output_returns_sentinel():
    result = builtin.execute_python("x = 5")
    assert result == "(no output)"


def test_execute_python_is_in_compute_subgroup():
    assert builtin.execute_python in builtin.compute


def test_execute_python_not_in_all_tools():
    assert builtin.execute_python not in builtin.ALL_TOOLS


def test_make_tools_allow_code_execution_kwarg():
    from unittest.mock import MagicMock

    client = MagicMock()
    client.model.supports_vision = False
    tools = builtin.make_tools(client, allow_code_execution=True)
    assert builtin.execute_python in tools


def test_make_tools_allow_code_execution_false_by_default():
    from unittest.mock import MagicMock

    client = MagicMock()
    client.model.supports_vision = False
    tools = builtin.make_tools(client)
    assert builtin.execute_python not in tools


def test_execute_python_does_not_claim_to_be_a_sandbox():
    """The docstring is what the model reads; it must not promise containment.

    Both claims it used to make are one-liners to defeat:
      ().__class__.__mro__[-1].__subclasses__()  ->  subprocess.Popen
      json.codecs.sys.modules["os"].getcwd()     ->  the filesystem
    """
    from aimu.tools.builtin import execute_python

    doc = execute_python.__doc__.lower()
    assert "sandbox" not in doc
    assert "not available" not in doc
    assert "not a security boundary" in doc


def test_make_tools_uses_the_honest_kwarg():
    import inspect

    from aimu.tools.builtin import make_tools

    params = inspect.signature(make_tools).parameters
    assert "allow_code_execution" in params
    assert "python_sandbox" not in params


# ---------------------------------------------------------------------------
# MCPClient teardown
#
# The sync client runs its FastMCP client in an anyio blocking portal on a background thread.
# Tearing that down is a cross-thread call, which must never happen from __del__ during
# interpreter finalization: the portal's loop is already gone by then and the call blocks forever,
# hanging the process on exit.
# ---------------------------------------------------------------------------


def _echo_server():
    mcp = FastMCP("TeardownTools")

    @mcp.tool()
    def echo(text: str) -> str:
        """Echo the text."""
        return text

    return mcp


def test_close_is_idempotent():
    client = MCPClient(server=_echo_server())
    client.close()
    client.close()  # a second close must not raise, so a caller need not track whether it closed


def test_del_does_not_call_into_the_portal_while_the_interpreter_is_finalizing(monkeypatch):
    """A cross-thread portal call during finalization never returns, so __del__ must skip it."""
    import sys

    client = MCPClient(server=_echo_server())
    calls = []
    monkeypatch.setattr(client, "_portal", SimpleNamespace(call=lambda *a, **k: calls.append(a)))
    monkeypatch.setattr(sys, "is_finalizing", lambda: True)

    client.__del__()

    assert calls == []


def test_close_lets_a_long_lived_client_be_torn_down_deterministically():
    """A caller holding a client for the process lifetime closes it rather than leaving it to __del__,
    which cannot do a cross-thread teardown once the interpreter is finalizing."""
    client = MCPClient(server=_echo_server())
    tools = client.as_tools()
    assert len(tools) == 1

    client.close()

    # The portal is released, and a second teardown attempt (including the one __del__ will make) is
    # a no-op rather than a call into a portal that is gone.
    assert client._portal is None


def test_an_unclosed_client_freed_by_the_shutdown_gc_does_not_hang_the_process():
    """The portal generator's own finalizer stops the portal, which __del__'s guard cannot reach.

    Freed by the final GC pass, as pytest's stored failure report frees a failed test's client, that
    finalizer waited forever on a portal thread that can no longer run.
    """
    script = textwrap.dedent(
        """
        import gc
        from fastmcp import FastMCP
        from aimu.tools import MCPClient

        mcp = FastMCP("Shutdown")

        @mcp.tool()
        def ping() -> str:
            \"\"\"Return pong.\"\"\"
            return "pong"

        gc.disable()
        cycle = [MCPClient(server=mcp)]
        cycle.append(cycle)
        del cycle
        """
    )

    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=30)

    assert result.returncode == 0, result.stderr


def test_clients_still_open_are_closed_before_the_interpreter_exits():
    from aimu._portal import close_open_portals

    client = MCPClient(server=_echo_server())

    close_open_portals()

    assert client._portal is None


def test_read_file_reports_how_much_it_truncated(tmp_path):
    # A default that silently returns the first pages of a long document is how a model ends up
    # synthesizing from an introduction; the notice has to say what was left behind, and the
    # remedy it names has to be the one that does not re-read what was already returned.
    from aimu.tools import builtin

    doc = tmp_path / "paper.md"
    doc.write_text("\n".join(str(i) for i in range(500)))

    text = builtin.read_file(str(doc), max_lines=10)

    assert "500" in text  # the total line count, so the model knows the size of the gap
    assert "lines 1-10" in text  # which window it actually got
    assert "offset=11" in text  # and the exact call that continues from where this one stopped


def test_read_file_offset_reads_a_later_window(tmp_path):
    from aimu.tools import builtin

    doc = tmp_path / "paper.md"
    doc.write_text("\n".join(f"line {i}" for i in range(1000)))

    text = builtin.read_file(str(doc), max_lines=3, offset=101)

    # offset is 1-indexed, so line 101 of the file is "line 100".
    assert text.splitlines()[:3] == ["line 100", "line 101", "line 102"]
    assert "offset=104" in text


def test_read_file_paginates_a_file_larger_than_any_one_window(tmp_path):
    # The reason offset exists: a file too large to return at once is still readable whole,
    # without a single call that floods the context window.
    from aimu.tools import builtin

    doc = tmp_path / "huge.py"
    doc.write_text("\n".join(f"line {i}" for i in range(2500)))

    seen = []
    offset = 1
    while True:
        lines = builtin.read_file(str(doc), max_lines=1000, offset=offset).splitlines()
        # The marker is its own trailing line, so a caller pages on the last line rather than
        # searching the whole window for the word (which a file discussing truncation would hit).
        truncated = lines and lines[-1].startswith("... (truncated")
        seen.extend(lines[:-1] if truncated else lines)
        if not truncated:
            break
        offset += 1000

    assert seen == [f"line {i}" for i in range(2500)]


def test_read_file_last_window_is_not_marked_truncated(tmp_path):
    from aimu.tools import builtin

    doc = tmp_path / "paper.md"
    doc.write_text("\n".join(f"line {i}" for i in range(100)))

    text = builtin.read_file(str(doc), max_lines=10, offset=91)

    assert "line 99" in text
    assert "truncated" not in text


def test_read_file_offset_past_the_end_says_how_long_the_file_is(tmp_path):
    # Returned rather than raised, so the model can correct its own next call.
    from aimu.tools import builtin

    doc = tmp_path / "paper.md"
    doc.write_text("\n".join(f"line {i}" for i in range(50)))

    text = builtin.read_file(str(doc), offset=500)

    assert "50 lines" in text
    assert "line 0" not in text


def test_read_file_rejects_a_non_positive_offset(tmp_path):
    from aimu.tools import builtin

    doc = tmp_path / "paper.md"
    doc.write_text("line 0\nline 1\n")

    text = builtin.read_file(str(doc), offset=0)

    assert "1-indexed" in text
    assert "line 0" not in text


def test_read_file_reads_an_empty_file_without_complaining_about_offset(tmp_path):
    from aimu.tools import builtin

    doc = tmp_path / "empty.md"
    doc.write_text("")

    assert builtin.read_file(str(doc)) == ""


def test_read_file_advertises_offset_to_the_model(tmp_path):
    # A window parameter the tool spec does not describe is a parameter the model never uses.
    from aimu.tools import builtin

    params = builtin.read_file.__tool_spec__["function"]["parameters"]["properties"]

    assert "offset" in params
    assert "offset" not in builtin.read_file.__tool_spec__["function"]["parameters"]["required"]
    assert params["offset"]["description"]


# ---------------------------------------------------------------------------
# write_file / edit_file
# ---------------------------------------------------------------------------


def test_write_file_creates_a_file_and_says_so(tmp_path):
    target = tmp_path / "notes" / "new.md"

    result = builtin.write_file(str(target), "one\ntwo")

    assert target.read_text() == "one\ntwo"
    assert "Created" in result and "2 lines" in result
    assert "Overwrote" not in result


def test_write_file_reports_an_overwrite_as_an_overwrite(tmp_path):
    # A bare "wrote N lines" reads identically whether the file was new or held someone
    # else's work a moment ago. The transcript is the only record that it was destroyed.
    target = tmp_path / "existing.md"
    target.write_text("\n".join(f"line {i}" for i in range(40)))

    result = builtin.write_file(str(target), "replaced")

    assert target.read_text() == "replaced"
    assert "Overwrote" in result
    assert "40 lines replaced" in result


def test_write_file_reports_an_os_error_rather_than_raising(tmp_path):
    result = builtin.write_file(str(tmp_path), "content")
    assert "Not a file" in result


def test_edit_file_replaces_a_unique_occurrence(tmp_path):
    target = tmp_path / "config.py"
    target.write_text("DEBUG = False\nPORT = 8080\n")

    result = builtin.edit_file(str(target), "PORT = 8080", "PORT = 9090")

    assert target.read_text() == "DEBUG = False\nPORT = 9090\n"
    assert "replaced 1 occurrence" in result


def test_edit_file_refuses_an_ambiguous_edit_and_writes_nothing(tmp_path):
    # The whole reason to prefer this over replace-first: an ambiguous edit applied to
    # whichever match came first is a silently wrong edit.
    target = tmp_path / "config.py"
    original = "timeout = 30\nretries = 3\ntimeout = 30\n"
    target.write_text(original)

    result = builtin.edit_file(str(target), "timeout = 30", "timeout = 60")

    assert target.read_text() == original  # nothing written
    assert "appears 2 times" in result
    assert "Nothing was written" in result


def test_edit_file_reports_a_missing_match_without_writing(tmp_path):
    target = tmp_path / "config.py"
    target.write_text("PORT = 8080\n")

    result = builtin.edit_file(str(target), "PORT = 1234", "PORT = 9090")

    assert target.read_text() == "PORT = 8080\n"
    assert "No match" in result


def test_edit_file_can_delete_text(tmp_path):
    target = tmp_path / "a.txt"
    target.write_text("keep\nremove me\nkeep\n")

    builtin.edit_file(str(target), "remove me\n", "")

    assert target.read_text() == "keep\nkeep\n"


def test_edit_file_refuses_a_file_it_would_corrupt(tmp_path):
    # read_file decodes with errors="replace" so a model can still read a mostly-text file.
    # Doing that here and writing the result back would replace every undecodable byte in
    # the user's file with U+FFFD, so this path has to be strict.
    target = tmp_path / "data.bin"
    target.write_bytes(b"text \xff\xfe more text")

    result = builtin.edit_file(str(target), "text", "TEXT")

    assert target.read_bytes() == b"text \xff\xfe more text"
    assert "not valid UTF-8" in result


def test_edit_file_missing_path(tmp_path):
    assert "does not exist" in builtin.edit_file(str(tmp_path / "nope.md"), "a", "b")


# ---------------------------------------------------------------------------
# Home-relative paths: a leading ~ is the home directory, not a folder named "~"
# ---------------------------------------------------------------------------


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A temporary home directory, so `~` resolves somewhere the test owns."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    # A cwd that is not the home, so a path read as a relative "~" lands somewhere else.
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    return home


def test_list_directory_expands_a_leading_tilde(home):
    (home / "notes.md").write_text("x")
    assert builtin.list_directory("~") == "notes.md"


def test_read_file_expands_a_leading_tilde(home):
    (home / "notes.md").write_text("hello")
    assert builtin.read_file("~/notes.md") == "hello"


def test_write_file_writes_under_the_home_directory_not_a_folder_named_tilde(home):
    # Before expansion this created ./~/notes.md and reported "Created ~/notes.md", which read
    # as success at the home path.
    result = builtin.write_file("~/notes.md", "hello")

    assert (home / "notes.md").read_text() == "hello"
    assert not Path("~").exists()
    assert str(home / "notes.md") in result


def test_edit_file_expands_a_leading_tilde(home):
    (home / "config.py").write_text("PORT = 8080\n")

    result = builtin.edit_file("~/config.py", "8080", "9090")

    assert (home / "config.py").read_text() == "PORT = 9090\n"
    assert str(home / "config.py") in result


def test_a_missing_tilde_path_is_reported_as_the_path_it_expanded_to(home):
    # The model needs to see where the call actually looked, not the string it sent.
    assert str(home / "nope") in builtin.list_directory("~/nope")
    assert str(home / "nope.md") in builtin.read_file("~/nope.md")


def test_a_relative_path_stays_relative(home):
    # Expansion only: a relative path is not resolved against anything new.
    assert builtin.write_file("rel.md", "x") == "Created rel.md: 1 lines written."
    assert Path("rel.md").read_text() == "x"


def test_environment_variables_in_a_path_are_not_expanded(home, monkeypatch):
    monkeypatch.setenv("SOMEDIR", str(home))
    assert "does not exist" in builtin.list_directory("$SOMEDIR")


# ---------------------------------------------------------------------------
# Tool scoping: groups, ALL_TOOLS, select()
# ---------------------------------------------------------------------------


def test_fs_group_carries_writes_and_all_tools_does_not():
    # Handing over builtin.fs hands over the filesystem; "every built-in" stays
    # non-destructive, the same split compute already has for execute_python/run_command.
    fs_names = {fn.__name__ for fn in builtin.fs}
    all_names = {fn.__name__ for fn in builtin.ALL_TOOLS}

    assert {"write_file", "edit_file"} <= fs_names
    assert {"write_file", "edit_file"}.isdisjoint(all_names)
    assert {"list_directory", "read_file"} <= all_names


def test_select_narrows_a_group_by_name():
    scoped = builtin.select(builtin.fs, exclude=["write_file", "edit_file"])
    assert [fn.__name__ for fn in scoped] == ["list_directory", "read_file"]


def test_select_blocks_a_whole_group_then_re_allows_one_member():
    tools = builtin.select(builtin.ALL_TOOLS, exclude=builtin.fs) + [builtin.read_file]

    names = [fn.__name__ for fn in tools]
    assert "read_file" in names
    assert "list_directory" not in names
    assert names.count("read_file") == 1


def test_select_include_keeps_only_what_is_named():
    scoped = builtin.select(builtin.fs, include={"read_file"})
    assert [fn.__name__ for fn in scoped] == ["read_file"]


def test_select_accepts_tool_objects_as_well_as_names():
    scoped = builtin.select(builtin.fs, exclude=[builtin.write_file, builtin.edit_file])
    assert [fn.__name__ for fn in scoped] == ["list_directory", "read_file"]


def test_unscoped_group_is_exactly_what_all_tools_leaves_out():
    # The group is organized by reach, not subject, and is the one thing ALL_TOOLS omits.
    # If a new built-in lets the model name an arbitrary target, it belongs in both this
    # group and this assertion; if it lands in neither, ALL_TOOLS silently grew a tool that
    # can reach the whole account.
    every_builtin = {
        fn.__name__ for group in (builtin.web, builtin.fs, builtin.compute, builtin.time, builtin.misc) for fn in group
    }
    in_all = {fn.__name__ for fn in builtin.ALL_TOOLS}
    unscoped = {fn.__name__ for fn in builtin.unscoped}

    assert unscoped == {"execute_python", "run_command", "write_file", "edit_file"}
    assert every_builtin - in_all == unscoped
    assert unscoped.isdisjoint(in_all)


def test_there_is_no_safe_tools_alias():
    # Safety is a property of a deployment, not of a tool: get_web_content will fetch an
    # internal endpoint if the model names one. A list promising otherwise is the kind of
    # claim this codebase has had to retract before.
    assert not hasattr(builtin, "SAFE_TOOLS")
    assert not hasattr(builtin, "ALL_SAFE_TOOLS")


def test_select_denies_the_unscoped_group_across_subjects():
    # unscoped cuts across fs and compute, so one exclude covers both subjects.
    scoped = builtin.select(builtin.ALL_TOOLS + builtin.fs + builtin.compute, exclude=builtin.unscoped)

    names = [fn.__name__ for fn in scoped]
    assert {"read_file", "list_directory", "calculate"} <= set(names)
    assert set(names).isdisjoint({"write_file", "edit_file", "execute_python", "run_command"})


def test_select_grants_writes_while_denying_the_shell():
    scoped = builtin.select(builtin.ALL_TOOLS + builtin.fs, exclude=builtin.compute)

    names = {fn.__name__ for fn in scoped}
    assert {"write_file", "edit_file", "read_file"} <= names
    assert names.isdisjoint({"execute_python", "run_command", "calculate"})


def test_select_deduplicates_overlapping_groups():
    # Groups overlap by design now that unscoped cuts across fs and compute, so
    # concatenating two of them is normal. A duplicated name costs tokens on every request
    # and is rejected outright by some providers.
    scoped = builtin.select(builtin.ALL_TOOLS + builtin.fs)

    names = [fn.__name__ for fn in scoped]
    assert len(names) == len(set(names))
    assert "read_file" in names


def test_select_accepts_a_group_naming_tools_the_list_does_not_hold():
    # exclude=builtin.fs against ALL_TOOLS names write_file/edit_file, which ALL_TOOLS does
    # not carry. That is a legitimate deny, not a typo, so it must not raise.
    scoped = builtin.select(builtin.ALL_TOOLS, exclude=builtin.fs)
    assert "read_file" not in {fn.__name__ for fn in scoped}


def test_select_raises_on_a_selector_that_matches_nothing():
    # The reason select() exists instead of a comprehension: a misspelled name in
    # `if t.__name__ != "write_files"` silently keeps the tool you meant to remove, and the
    # failure only surfaces as an agent doing something you thought you had forbidden.
    with pytest.raises(ValueError) as excinfo:
        builtin.select(builtin.fs, exclude=["write_files"])

    assert "write_files" in str(excinfo.value)
    assert "read_file" in str(excinfo.value)  # names what was actually available


def test_read_file_default_reads_a_document_sized_file_whole(tmp_path):
    from aimu.tools import builtin

    doc = tmp_path / "paper.md"
    doc.write_text("\n".join(f"line {i}" for i in range(1500)))

    text = builtin.read_file(str(doc))

    assert "line 1499" in text
    assert "truncated" not in text
