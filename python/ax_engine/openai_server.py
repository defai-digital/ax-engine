import json
import math
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

ALLOWED_CHAT_ROLES = {"system", "user", "assistant", "tool", "function"}
QWEN_CHATML_ASSISTANT_GENERATION_PROMPT = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
QWEN_CHATML_ASSISTANT_GENERATION_PROMPT_NO_THINK = "<|im_start|>assistant\n"
MODEL_OWNER = "ax-engine"
COMPLETION_REQUEST_ERROR = "invalid completion request"
CHAT_COMPLETION_REQUEST_ERROR = "invalid chat completion request"
# The native bindings take u32 for max_output_tokens/top_k and Option<u64> for
# seed (None means unseeded); values outside those ranges must fail validation
# instead of overflowing.
MAX_OUTPUT_TOKENS_LIMIT = 4294967295
TOP_K_LIMIT = 4294967295
# Prompt token ids reach the native binding as Vec<u32>; out-of-range ids fail
# with OverflowError after request validation, i.e. as an HTTP 500.
TOKEN_ID_LIMIT = 4294967295
MAX_SAMPLING_FLOAT = float.fromhex("0x1.fffffep+127")
SEED_LIMIT = 18446744073709551615
SAMPLING_PARAM_KEYS = ("temperature", "top_p", "top_k", "repetition_penalty", "seed", "min_p")


class OpenAiShimError(ValueError):
    pass


def _escape_qwen_chatml_content(content: str) -> str:
    """Escape literal ChatML turn-boundary tokens inside message content.

    Mirrors ``escape_qwen_chatml_content`` in the server's chat.rs (and
    ``ax_engine._escape_qwen_chatml_content``): a message whose content
    happens to contain ``<|im_start|>``/``<|im_end|>`` (pasted ChatML docs,
    or a deliberate attempt) must not be read by the model as a real role
    switch.
    """
    return content.replace("<|im_start|>", "&lt;|im_start|>").replace("<|im_end|>", "&lt;|im_end|>")


def _escape_llama4_content(content: str) -> str:
    """Escape literal Llama 4 header/turn-boundary tokens inside content.

    Mirrors ``escape_llama4_content`` in the server's chat.rs.
    """
    return (
        content.replace("<|header_start|>", "&lt;|header_start|>")
        .replace("<|header_end|>", "&lt;|header_end|>")
        .replace("<|eot|>", "&lt;|eot|>")
    )


def _escape_llama3_content(content: str) -> str:
    """Escape literal Llama 3.x header/turn-boundary tokens inside content.

    Mirrors ``escape_llama3_content`` in the server's chat.rs (and
    ``ax_engine._escape_llama3_content``), for the same reason as
    ``_escape_qwen_chatml_content``.
    """
    return (
        content.replace("<|start_header_id|>", "&lt;|start_header_id|>")
        .replace("<|end_header_id|>", "&lt;|end_header_id|>")
        .replace("<|eot_id|>", "&lt;|eot_id|>")
    )


def render_chat_prompt(
    messages: list[dict[str, Any]],
    model_id: str,
    tools: Any = None,
    tool_choice: Any = None,
) -> str:
    if not isinstance(messages, list):
        raise OpenAiShimError("chat.completions messages must be a list")
    if not messages:
        raise OpenAiShimError("chat.completions requires at least one message")

    template = chat_prompt_template(model_id)
    prompt_parts: list[str] = []
    if template in {"llama3", "llama4"}:
        prompt_parts.append("<|begin_of_text|>")

    qwen_tool_style = qwen_tool_contract_style(model_id)
    rendered_messages: list[tuple[str, str]] = []
    for message in messages:
        if not isinstance(message, dict):
            raise OpenAiShimError("chat.completions message entries must be objects")
        role = str(message.get("role", "")).strip()
        if role not in ALLOWED_CHAT_ROLES:
            raise OpenAiShimError(
                "unsupported chat role; expected one of system, user, assistant, tool, function"
            )
        content = render_chat_content(message.get("content"))
        if role == "assistant":
            rendered_tool_calls = render_assistant_tool_calls(
                message.get("tool_calls"), qwen_tool_style
            )
            if rendered_tool_calls:
                if content.strip():
                    content += "\n\n" if qwen_tool_style in {"function_xml", "coder_xml"} else "\n"
                content += rendered_tool_calls
        rendered_messages.append((role, content))

    if template == "qwen_chatml":
        tool_contract = render_tool_contract_system_message(tools, tool_choice, qwen_tool_style)
        if tool_contract is not None:
            if rendered_messages and rendered_messages[0][0] == "system":
                role, content = rendered_messages[0]
                rendered_messages[0] = (role, f"{content}\n\n{tool_contract}")
            else:
                if qwen_tool_style == "coder_xml":
                    tool_contract = (
                        "You are Qwen, a helpful AI assistant that can interact "
                        "with a computer to solve tasks.\n\n"
                        f"{tool_contract}"
                    )
                rendered_messages.insert(
                    0,
                    ("system", tool_contract),
                )

    qwen_tool_response_open = False
    for role, content in rendered_messages:
        if template == "qwen_chatml":
            escaped = _escape_qwen_chatml_content(content)
            if role in {"tool", "function"}:
                escaped = escaped.replace("<tool_response>", "&lt;tool_response>").replace(
                    "</tool_response>", "&lt;/tool_response>"
                )
                if not qwen_tool_response_open:
                    prompt_parts.append("<|im_start|>user\n")
                    qwen_tool_response_open = True
                prompt_parts.append(f"<tool_response>\n{escaped}\n</tool_response>\n")
            else:
                if qwen_tool_response_open:
                    prompt_parts.append("<|im_end|>\n")
                    qwen_tool_response_open = False
                prompt_parts.append(f"<|im_start|>{role}\n{escaped}<|im_end|>\n")
        elif template == "llama3":
            prompt_parts.append(
                f"<|start_header_id|>{role}<|end_header_id|>\n\n"
                f"{_escape_llama3_content(content)}<|eot_id|>"
            )
        elif template == "llama4":
            prompt_parts.append(
                f"<|header_start|>{role}<|header_end|>\n\n{_escape_llama4_content(content)}<|eot|>"
            )
        else:
            safe_content = content.replace("\\", "\\\\").replace("\n", "\\n")
            prompt_parts.append(f"{role}: {safe_content}\n")

    if qwen_tool_response_open:
        prompt_parts.append("<|im_end|>\n")

    if template == "qwen_chatml":
        prompt_parts.append(qwen_assistant_generation_prompt(model_id))
    elif template == "llama3":
        prompt_parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
    elif template == "llama4":
        prompt_parts.append("<|header_start|>assistant<|header_end|>\n\n")
    else:
        prompt_parts.append("assistant:")
    return "".join(prompt_parts)


def chat_prompt_template(model_id: str) -> str:
    normalized = model_id.lower()
    if "qwen" in normalized or is_qwen35_class_named_finetune(model_id):
        return "qwen_chatml"
    # Llama 4 Instruct uses `<|header_start|>` / `<|eot|>` framing, distinct
    # from the Llama 3.x `<|start_header_id|>` / `<|eot_id|>` markers
    # (server chat.rs renders them as separate templates).
    if "llama-4" in normalized or "llama4" in normalized or "llama_4" in normalized:
        return "llama4"
    if "llama-3" in normalized or "llama3" in normalized or "llama_3" in normalized:
        return "llama3"
    return "plain_role_prefix"


def render_chat_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        rendered: list[str] = []
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "text":
                raise OpenAiShimError(
                    "AX OpenAI MLX shim currently accepts text-only chat messages"
                )
            text = part.get("text")
            if not isinstance(text, str):
                raise OpenAiShimError("text chat content parts require a text field")
            rendered.append(text)
        return "".join(rendered)
    raise OpenAiShimError("chat message content must be a string or text parts")


def qwen_assistant_generation_prompt(model_id: str) -> str:
    if is_qwen_non_thinking_only_model(model_id):
        return QWEN_CHATML_ASSISTANT_GENERATION_PROMPT_NO_THINK
    return QWEN_CHATML_ASSISTANT_GENERATION_PROMPT


def is_qwen_non_thinking_only_model(model_id: str) -> bool:
    normalized = model_id.lower()
    return normalized == "qwen3" or is_qwen_coder_model(model_id)


def is_qwen_coder_model(model_id: str) -> bool:
    normalized = normalize_model_id_token(model_id)
    return "qwen3-coder-next" in normalized or "qwen3-coder" in normalized


def uses_qwen_coder_xml_tool_contract(model_id: str) -> bool:
    """Coder-Next only: XML tool declarations (server chat.rs)."""
    return is_qwen_coder_model(model_id)


def is_qwen38_model_id(model_id: str) -> bool:
    normalized = normalize_model_id_token(model_id)
    return (
        "qwen38" in normalized
        or "qwen3-8-" in normalized
        or normalized.endswith("qwen3-8")
    )


def is_tiel_coder_model(model_id: str) -> bool:
    return model_id in {
        "tiel-coder-35b-axq-mxfp4",
        "tiel-coder-35b-axq-mxfp8",
        "cyber-tiel-coder-35b-axq-mxfp4",
        "cyber-tiel-coder-35b-axq-mxfp8",
        "AutomatosX/AX-Tiel-Coder-35B-A3B-MLX-AXQ-MXFP4-MTP",
        "AutomatosX/AX-Tiel-Coder-35B-A3B-MLX-AXQ-MXFP8-MTP",
        "AutomatosX/AX-Cyber-Tiel-Coder-35B-A3B-MLX-AXQ-MXFP4-MTP",
        "AutomatosX/AX-Cyber-Tiel-Coder-35B-A3B-MLX-AXQ-MXFP8-MTP",
    }


def is_qwen35_class_named_finetune(model_id: str) -> bool:
    normalized = model_id.lower()
    return (
        "holo3" in normalized
        or "holo-3" in normalized
        or "ornith" in normalized
        or is_tiel_coder_model(model_id)
    )


def qwen_tool_contract_style(model_id: str) -> str:
    """Mirror `qwen_tool_contract_style` in the server's chat_requests.rs.

    Hub Qwen3.6/Qwen3.8 templates match Qwen3.5 (JSON tool schemas + `function=`
    calls), not the Coder-Next XML declarations.
    """
    normalized = normalize_model_id_token(model_id)
    if uses_qwen_coder_xml_tool_contract(model_id):
        return "coder_xml"
    if (
        any(
            marker in normalized
            for marker in ("qwen3-next", "qwen3-5", "qwen35", "qwen3-6", "qwen36")
        )
        or is_qwen38_model_id(model_id)
        or is_qwen35_class_named_finetune(model_id)
    ):
        return "function_xml"
    return "json_tools"


def normalize_model_id_token(model_id: str) -> str:
    return "".join(ch if ch.isalnum() else "-" for ch in model_id.lower())


def tool_choice_disables_tools(value: Any) -> bool:
    """Mirror `openai_tool_choice_disables_tools` in the server."""
    if value is False:
        return True
    if isinstance(value, str):
        return value.strip().lower() in {"none", "false", "off", "disabled"}
    return False


def render_tool_contract_system_message(
    tools: Any, tool_choice: Any, style: str = "json_tools"
) -> str | None:
    if not openai_value_is_present(tools) or tool_choice_disables_tools(tool_choice):
        return None
    if style == "function_xml":
        return render_qwen_function_tool_contract_system_message(tools, tool_choice)
    if style == "coder_xml":
        return render_qwen_coder_tool_contract_system_message(tools, tool_choice)
    return render_json_tool_contract_system_message(tools, tool_choice)


def render_json_tool_contract_system_message(tools: Any, tool_choice: Any) -> str:
    lines = [
        "# Tools",
        "",
        "You may call one or more functions to assist with the user query.",
        "",
        "You are provided with function signatures within <tools></tools> XML tags:",
        "<tools>",
    ]
    if isinstance(tools, list):
        lines.extend(json.dumps(tool, separators=(",", ":")) for tool in tools)
    else:
        lines.append(json.dumps(tools, separators=(",", ":")))
    lines.extend(
        [
            "</tools>",
            "",
            "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:",  # noqa: E501
            "<tool_call>",
            '{"name": <function-name>, "arguments": <args-json-object>}',
            "</tool_call>",
        ]
    )
    if tool_choice_forces_tool_call(tool_choice):
        lines.append(
            "The current tool_choice requires using a tool when a matching function is available."
        )
    return "\n".join(lines)


def render_qwen_function_tool_contract_system_message(tools: Any, tool_choice: Any) -> str:
    lines = [
        "# Tools",
        "",
        "You have access to the following functions:",
        "",
        "<tools>",
    ]
    if isinstance(tools, list):
        lines.extend(json.dumps(tool, separators=(",", ":")) for tool in tools)
    else:
        lines.append(json.dumps(tools, separators=(",", ":")))
    lines.extend(
        [
            "</tools>",
            "",
            "If you choose to call a function ONLY reply in the following format with NO suffix:",
            "",
            "<tool_call>",
            "<function=example_function_name>",
            "<parameter=example_parameter_1>",
            "value_1",
            "</parameter>",
            "<parameter=example_parameter_2>",
            "This is the value for the second parameter",
            "that can span",
            "multiple lines",
            "</parameter>",
            "</function>",
            "</tool_call>",
            "",
            "<IMPORTANT>",
            "Reminder:",
            "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags",  # noqa: E501
            "- Required parameters MUST be specified",
            "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after",  # noqa: E501
            "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls",  # noqa: E501
            "</IMPORTANT>",
        ]
    )
    if tool_choice_forces_tool_call(tool_choice):
        lines.append(
            "The current tool_choice requires using a tool when a matching function is available."
        )
    return "\n".join(lines)


def render_qwen_coder_tool_contract_system_message(tools: Any, tool_choice: Any) -> str:
    lines = [
        "# Tools",
        "",
        "You have access to the following tools:",
        "",
        "<tools>",
    ]
    lines.extend(render_xml_tool_blocks(tools))
    lines.extend(
        [
            "</tools>",
            "",
            "If you choose to call a tool ONLY reply in the following format with NO suffix:",
            "",
            "<tool_call>",
            "<function=example_function_name>",
            "<parameter=example_parameter_1>",
            "value_1",
            "</parameter>",
            "<parameter=example_parameter_2>",
            "value_2",
            "</parameter>",
            "</function>",
            "</tool_call>",
            "",
            "<IMPORTANT>",
            "Reminder:",
            "- Function calls MUST follow the specified format: the tool calling block MUST begin with an opening <tool_call> tag and end with a closing </tool_call> tag.",  # noqa: E501
            "- Required parameters MUST be specified",
            "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after",  # noqa: E501
            "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls",  # noqa: E501
            "</IMPORTANT>",
        ]
    )
    if tool_choice_forces_tool_call(tool_choice):
        lines.append(
            "The current tool_choice requires using a tool when a matching function is available."
        )
    return "\n".join(lines)


def render_xml_tool_blocks(tools: Any) -> list[str]:
    if isinstance(tools, list):
        return [block for tool in tools if (block := render_xml_tool_block(tool))]
    block = render_xml_tool_block(tools)
    return [block] if block else []


def render_xml_tool_block(tool: Any) -> str | None:
    if not isinstance(tool, dict):
        return None
    function_candidate = tool.get("function")
    function: dict[Any, Any] = function_candidate if isinstance(function_candidate, dict) else tool
    name = function.get("name")
    if not isinstance(name, str):
        return None

    lines = ["<function>", f"<name>{escape_xml_text(name)}</name>"]
    description = function.get("description")
    if isinstance(description, str):
        lines.append(f"<description>{escape_xml_text(description.strip())}</description>")
    lines.append("<parameters>")
    parameters = function.get("parameters")
    if isinstance(parameters, dict):
        properties = parameters.get("properties")
        if isinstance(properties, dict):
            for param_name, param_fields in properties.items():
                if not isinstance(param_fields, dict):
                    param_fields = {}
                lines.append("<parameter>")
                lines.append(f"<name>{escape_xml_text(str(param_name))}</name>")
                if "type" in param_fields:
                    lines.append(
                        f"<type>{escape_xml_text(stringify_json_scalar(param_fields['type']))}</type>"
                    )
                param_description = param_fields.get("description")
                if isinstance(param_description, str):
                    lines.append(
                        f"<description>{escape_xml_text(param_description.strip())}</description>"
                    )
                for key, value in param_fields.items():
                    if key in {"name", "type", "description"}:
                        continue
                    lines.append(render_extra_xml_field(key, value))
                lines.append("</parameter>")
        for key, value in parameters.items():
            if key in {"type", "properties"}:
                continue
            lines.append(render_extra_xml_field(key, value))
    lines.append("</parameters>")
    for key, value in function.items():
        if key in {"type", "name", "description", "parameters"}:
            continue
        lines.append(render_extra_xml_field(key, value))
    lines.append("</function>")
    return "\n".join(lines)


def render_assistant_tool_calls(tool_calls: Any, style: str = "json_tools") -> str | None:
    if isinstance(tool_calls, dict):
        calls = [tool_calls]
    elif isinstance(tool_calls, list):
        calls = tool_calls
    else:
        return None
    rendered = [
        rendered
        for call in calls
        if (rendered := render_assistant_tool_call(call, style)) is not None
    ]
    return "\n".join(rendered) if rendered else None


def render_assistant_tool_call(tool_call: Any, style: str = "json_tools") -> str | None:
    if not isinstance(tool_call, dict):
        return None
    function = tool_call.get("function")
    if not isinstance(function, dict) or not isinstance(function.get("name"), str):
        return None
    arguments = normalize_tool_arguments(function.get("arguments"))
    if style in {"function_xml", "coder_xml"}:
        return render_qwen_xml_tool_call(function["name"], arguments)
    name = json.dumps(function["name"])
    arguments_json = json.dumps(arguments, separators=(",", ":"))
    return f'<tool_call>\n{{"name": {name}, "arguments": {arguments_json}}}\n</tool_call>'


def render_qwen_xml_tool_call(name: str, arguments: Any) -> str:
    lines = ["<tool_call>", f"<function={escape_xml_text(name)}>"]
    if isinstance(arguments, dict):
        for key, value in arguments.items():
            lines.append(f"<parameter={escape_xml_text(str(key))}>")
            lines.append(escape_xml_text(stringify_json_scalar(value)))
            lines.append("</parameter>")
    lines.extend(["</function>", "</tool_call>"])
    return "\n".join(lines)


def render_extra_xml_field(key: str, value: Any) -> str:
    escaped_key = escape_xml_text(str(key))
    return f"<{escaped_key}>{escape_xml_text(stringify_json_scalar(value))}</{escaped_key}>"


def stringify_json_scalar(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, separators=(",", ":"))


def escape_xml_text(value: str) -> str:
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def unescape_xml_text(value: str) -> str:
    """Reverse of escape_xml_text: restore &lt; &gt; &amp; to < > &."""
    return value.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")


def normalize_tool_arguments(arguments: Any) -> Any:
    if isinstance(arguments, str):
        try:
            return json.loads(arguments)
        except json.JSONDecodeError:
            return arguments
    if arguments is None:
        return {}
    return arguments


def openai_tools_are_enabled(tools: Any, tool_choice: Any) -> bool:
    if tool_choice_disables_tools(tool_choice):
        return False
    return openai_value_is_present(tools) or tool_choice_forces_tool_call(tool_choice)


def client_stop_sequences(payload: dict[str, Any]) -> list[str]:
    """Normalize OpenAI `stop` (string or list) into non-empty strings."""
    raw = payload.get("stop")
    if raw is None:
        return []
    values = [raw] if isinstance(raw, str) else list(raw) if isinstance(raw, list) else []
    return [value for value in values if isinstance(value, str) and value]


def truncate_at_stop(text: str, stops: list[str]) -> tuple[str, bool]:
    """Cut `text` at the first client stop string to complete; `True` when one matched.

    The native MLX session does not apply stop strings at decode (the Rust
    server truncates post-decode too), so the shim must enforce them here.
    Matches rank by end offset, ties by earlier start, as in the Rust server:
    generation emits text left to right, so with stops ``abcd`` and ``bc``
    the turn ends on ``bc`` even though ``abcd`` starts first.
    """
    best: tuple[int, int] | None = None
    for stop in stops:
        index = text.find(stop)
        if index == -1:
            continue
        candidate = (index + len(stop), index)
        if best is None or candidate < best:
            best = candidate
    if best is None:
        return text, False
    return text[: best[1]], True


def split_held_stop_prefix(text: str, stops: list[str]) -> tuple[str, str]:
    """Split pending stream text into (releasable, held) for stop handling.

    ``held`` is the longest suffix of ``text`` that is a proper prefix of
    any stop string. A stop string split across two stream deltas would
    otherwise leak its prefix: the prefix alone fails the stop match, is
    emitted, and the completed match on the next delta can no longer remove
    it. The held suffix is re-examined when the next delta arrives and must
    be flushed at end of stream when no stop ever completes.
    """
    # Most deltas end on a character no stop holds before its last position,
    # so nothing can be held: answer that without scanning suffix lengths.
    if not text or not any(stop.find(text[-1], 0, len(stop) - 1) >= 0 for stop in stops):
        return text, ""
    longest_stop = max(len(stop) for stop in stops)
    for hold_len in range(min(longest_stop - 1, len(text)), 0, -1):
        suffix = text[-hold_len:]
        if any(len(suffix) < len(stop) and stop.startswith(suffix) for stop in stops):
            return text[:-hold_len], suffix
    return text, ""


def tool_choice_forces_tool_call(value: Any) -> bool:
    if value is None or value is False:
        return False
    if isinstance(value, str):
        return value.strip().lower() not in {"", "auto", "none", "false", "off"}
    if isinstance(value, (list, dict)):
        return bool(value)
    if isinstance(value, (int, float)):
        return value != 0
    return bool(value)


def openai_value_is_present(value: Any) -> bool:
    if value is None or value is False:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, dict)):
        return bool(value)
    if isinstance(value, (int, float)):
        return value != 0
    return True


def tool_call_finish(native_finish: str | None) -> str | None:
    """``tool_calls`` only for a clean end of turn, as in the Rust server.

    A call cut off by ``max_tokens`` (``length``) or a cancelled generation
    keeps its native reason, so a client never runs a truncated call as
    though it had finished.
    """
    return "tool_calls" if native_finish in (None, "stop") else native_finish


def resolve_tool_chat_stop(
    text: str, stops: list[str], native_finish: str | None
) -> tuple[str, str | None, bool]:
    """Apply client stops to tool-enabled chat output.

    Returns ``(text, finish_reason, stop_hit)``. A stop that occurs before any
    ``<tool_call>`` opener ends the turn there, as it would have on the
    stream: the call after it would never have been generated. A stop after
    an opener (inside or past a call) loses to a call that parses. Without a
    parsed call the stop applies as in plain chat.
    """
    truncated, stop_hit = truncate_at_stop(text, stops)
    if stop_hit and not tool_call_starts_before(text, len(truncated)):
        return truncated, "stop", True
    return text, native_finish, False


def tool_call_starts_before(content: str, limit: int) -> bool:
    """Whether a valid tool call opens before the given character offset."""
    search_from = 0
    while True:
        start = content.find("<tool_call>", search_from)
        if start < 0 or start >= limit:
            return False
        function, _suffix_start = parse_tool_call_at(content, start)
        if function is not None:
            return True
        search_from = start + len("<tool_call>")


def parse_tool_call_at(content: str, start: int) -> tuple[dict[str, str] | None, int]:
    body_start = start + len("<tool_call>")
    function = None
    suffix_start = len(content)
    end = content.find("</tool_call>", body_start)
    if end < 0:
        function = parse_tool_call_body(content[body_start:].strip())
    while end >= 0 and function is None:
        function = parse_tool_call_body(content[body_start:end].strip())
        suffix_start = end + len("</tool_call>")
        end = content.find("</tool_call>", end + 1)
    return function, suffix_start


def extract_tool_calls(content: str) -> tuple[str, list[dict[str, Any]] | None]:
    """Pull ``<tool_call>`` spans out of ``content``, as the Rust server does.

    Each opener tries every later ``</tool_call>`` in order (arguments may
    contain the closing tag as text), falling back to the end of the text
    only when no closing tag follows. An opener whose body never parses is
    left as content and the scan moves on, so a tag mentioned in prose does
    not hide a real call after it.
    """
    remaining = content
    calls: list[dict[str, Any]] = []
    search_from = 0
    while True:
        start = remaining.find("<tool_call>", search_from)
        if start < 0:
            break
        body_start = start + len("<tool_call>")
        function, suffix_start = parse_tool_call_at(remaining, start)
        if function is None:
            search_from = body_start
            continue
        calls.append(
            {
                "id": f"call_{len(calls)}",
                "type": "function",
                "function": function,
            }
        )
        remaining = remaining[:start] + remaining[suffix_start:]
        search_from = start
    return remaining.strip(), calls or None


def parse_tool_call_body(body: str) -> dict[str, str] | None:
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return parse_qwen_function_tool_call(body)
    return parse_tool_call_function(payload)


def parse_tool_call_function(payload: Any) -> dict[str, str] | None:
    if not isinstance(payload, dict):
        return None
    function = payload.get("function")
    if isinstance(function, dict):
        name = function.get("name")
        arguments = function.get("arguments")
    else:
        name = payload.get("name")
        arguments = payload.get("arguments")
    if not isinstance(name, str):
        return None
    if isinstance(arguments, str):
        arguments_text = arguments
    elif arguments is None:
        arguments_text = "{}"
    else:
        arguments_text = json.dumps(arguments, separators=(",", ":"))
    return {"name": name, "arguments": arguments_text}


def parse_qwen_function_tool_call(body: str) -> dict[str, str] | None:
    function_marker = "<function="
    function_start = body.find(function_marker)
    nested_call_start = body.find("<tool_call>")
    if function_start < 0 or 0 <= nested_call_start < function_start:
        return None
    # A closer before the function opener means this body spans an earlier,
    # separate call's end; the opener it belongs to was already rejected.
    closed_start = body.find("</tool_call>")
    if 0 <= closed_start < function_start:
        return None
    name_start = function_start + len(function_marker)
    name_end = body.find(">", name_start)
    if name_end < 0:
        return None
    name = unescape_xml_text(body[name_start:name_end].strip())
    if not name:
        return None

    body_start = name_end + 1
    close_start = body.find("</function>", body_start)
    inner = body[body_start:] if close_start < 0 else body[body_start:close_start]
    parameters = parse_qwen_tool_parameters(inner)
    if not parameters and inner.strip():
        try:
            arguments = json.dumps(json.loads(inner), separators=(",", ":"))
        except json.JSONDecodeError:
            return None
    else:
        arguments = json.dumps(parameters, separators=(",", ":"))
    return {"name": name, "arguments": arguments}


def parse_qwen_tool_parameters(body: str) -> dict[str, Any]:
    parameters: dict[str, Any] = {}
    parameter_marker = "<parameter="
    offset = 0
    while True:
        parameter_start = body.find(parameter_marker, offset)
        if parameter_start < 0:
            break
        name_start = parameter_start + len(parameter_marker)
        name_end = body.find(">", name_start)
        if name_end < 0:
            break
        name = unescape_xml_text(body[name_start:name_end].strip())
        if not name:
            offset = name_end + 1
            continue
        value_start = name_end + 1
        value_end = _qwen_parameter_value_end(body, value_start)
        raw_value = unescape_xml_text(body[value_start:value_end].strip())
        try:
            value = json.loads(raw_value)
        except json.JSONDecodeError:
            value = raw_value
        parameters[name] = value
        offset = value_end
    return parameters


def _qwen_parameter_value_end(body: str, value_start: int) -> int:
    """End index (exclusive) of a `<parameter=>` value, matching the reference
    `qwen3_coder_xml` parser's alternation: an explicit `</parameter>` close is
    preferred, but a missing close is treated as an implicit terminator at the
    next `<parameter=`, `</function>`, or end of body. Qwen3-Coder models
    frequently truncate or omit the closing tag; the earlier `break`-on-missing
    dropped the whole tool call onto the plain-text path.
    """
    candidates = [body.find(marker, value_start) for marker in ("<parameter=", "</function>")]
    next_implicit = min((idx for idx in candidates if idx >= 0), default=len(body))
    explicit = body.find("</parameter>", value_start)
    # Prefer the explicit close only when it belongs to *this* parameter, i.e.
    # it precedes the next parameter / function close. An explicit close that
    # lands past the next delimiter belongs to a later parameter, so this one
    # was truncated and must end at the implicit delimiter instead of greedily
    # absorbing the following parameter.
    if 0 <= explicit <= next_implicit:
        return explicit
    return next_implicit


def prompt_to_tokens(prompt: Any, tokenizer: Any) -> tuple[list[int], str | None]:
    if isinstance(prompt, str):
        tokens = [int(token) for token in tokenizer.encode(prompt).ids]
        prompt_text: str | None = prompt
    elif isinstance(prompt, list) and all(
        isinstance(token, int) and not isinstance(token, bool) for token in prompt
    ):
        tokens = [int(token) for token in prompt]
        prompt_text = None
    else:
        raise OpenAiShimError("completions prompt must be a string or token id array")
    # The engine rejects an empty token list (EmptyInputTokens) and the native
    # binding takes Vec<u32>; both would otherwise surface as an unhandled 500
    # after the request has already passed the 400 validation chain.
    if not tokens:
        raise OpenAiShimError("completions prompt must not be empty")
    if any(token < 0 or token > TOKEN_ID_LIMIT for token in tokens):
        raise OpenAiShimError("completions prompt token ids must fit in u32")
    return tokens, prompt_text


def finish_reason(reason: str | None) -> str | None:
    if reason == "max_output_tokens":
        return "length"
    if reason == "stop":
        return "stop"
    if reason == "cancelled":
        return "cancel"
    if reason == "content_filter":
        return "content_filter"
    return None


def usage(
    prompt_tokens: list[int],
    output_tokens: list[int],
    prompt_token_count: int | None = None,
    output_token_count: int | None = None,
) -> dict[str, int]:
    # A text-only delegated backend reports authoritative counts while leaving
    # the token arrays empty; prefer the count when present.
    prompt_count = len(prompt_tokens) if prompt_token_count is None else prompt_token_count
    completion_count = len(output_tokens) if output_token_count is None else output_token_count
    return {
        "prompt_tokens": prompt_count,
        "completion_tokens": completion_count,
        "total_tokens": prompt_count + completion_count,
    }


def result_text(result: Any, tokenizer: Any) -> str:
    """Decoded output text: prefer a text-only delegated backend's
    ``output_text`` over decoding its (empty) token array."""
    output_text = getattr(result, "output_text", None)
    if output_text is not None:
        return output_text
    return tokenizer.decode(list(result.output_tokens))


def result_usage(result: Any, prompt_tokens: list[int]) -> dict[str, int]:
    """Usage for a generation result, preferring its authoritative counts."""
    return usage(
        prompt_tokens,
        list(result.output_tokens),
        getattr(result, "prompt_token_count", None),
        getattr(result, "output_token_count", None),
    )


# The pre-tokenizer split regex Qwen3.5-generation models were trained with
# (combining marks stay in the word) and the legacy Qwen2 regex some packs
# still ship. Mirrors `ax-engine-sdk` `restore_qwen3_pretokenizer`.
_LEGACY_QWEN2_PRETOKENIZER_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_QWEN3_PRETOKENIZER_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|"
    r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _is_qwen3_pretokenizer_family(config: dict[str, Any]) -> bool:
    model_types = [config.get("model_type"), (config.get("text_config") or {}).get("model_type")]
    return any(
        isinstance(model_type, str) and model_type.startswith(("qwen3_5", "qwen4"))
        for model_type in model_types
    )


def restore_qwen3_pretokenizer(tokenizer_json: str) -> str | None:
    """Swap the legacy split regex for the Qwen3 one; None when nothing changed."""
    legacy = json.dumps(_LEGACY_QWEN2_PRETOKENIZER_SPLIT)
    if legacy not in tokenizer_json:
        return None
    return tokenizer_json.replace(legacy, json.dumps(_QWEN3_PRETOKENIZER_SPLIT))


def load_tokenizer(tokenizer_path: str | Path, tokenizer_cls: Any) -> Any:
    """Load tokenizer.json, restoring the Qwen3 regex for Qwen3.5+ packs."""
    path = Path(tokenizer_path)
    try:
        config = json.loads((path.parent / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        config = {}
    if isinstance(config, dict) and _is_qwen3_pretokenizer_family(config):
        fixed = restore_qwen3_pretokenizer(path.read_text(encoding="utf-8"))
        if fixed is not None:
            try:
                return tokenizer_cls.from_str(fixed)
            except Exception:  # noqa: BLE001 - fall back to the file as shipped
                pass
    return tokenizer_cls.from_file(str(path))


def gated_stream(gate: Any, chunks: Iterator[str]) -> AsyncIterator[str]:
    """Hold ``gate`` for a stream's whole lifetime.

    The gate is released when the stream is exhausted or the client
    disconnects. Before release, the underlying sync iterator is closed: a
    disconnect only closes this async wrapper, and an inner native stream left
    open would keep the session busy, so the next request admitted through the
    gate would fail with "session already has an active stream".
    """
    import anyio
    from starlette.concurrency import iterate_in_threadpool

    async def _gated_chunks() -> AsyncIterator[str]:
        async with gate:
            try:
                async for chunk in iterate_in_threadpool(chunks):
                    yield chunk
            finally:
                close = getattr(chunks, "close", None)
                if callable(close):
                    with anyio.CancelScope(shield=True):
                        await anyio.to_thread.run_sync(close)

    return _gated_chunks()


def create_app(
    *,
    model_id: str = "qwen3_dense",
    mlx_model_artifacts_dir: str | None = None,
    tokenizer_path: str | Path,
    session_factory: Callable[..., Any] | None = None,
    session_kwargs: dict[str, Any] | None = None,
) -> Any:
    try:
        import anyio
        from fastapi import FastAPI, Request
        from fastapi.responses import JSONResponse, StreamingResponse
        from tokenizers import Tokenizer
    except ImportError as error:
        raise RuntimeError(
            "AX OpenAI MLX shim requires fastapi, uvicorn, and tokenizers. "
            "Install with: pip install 'ax-engine[openai]'"
        ) from error

    tokenizer = load_tokenizer(tokenizer_path, Tokenizer)
    session = build_session(
        model_id=model_id,
        mlx_model_artifacts_dir=mlx_model_artifacts_dir,
        session_factory=session_factory,
        session_kwargs=session_kwargs,
    )
    # Serialize generation behind an async-aware gate. Waiting suspends the
    # ASGI task; with a threading.Lock every waiting handler parks a
    # threadpool thread on acquire(), and a stream holding the lock across
    # its yields can deadlock the server once all worker threads are parked.
    generation_gate = anyio.Semaphore(1)

    def serialized_stream(chunks: Iterator[str]) -> AsyncIterator[str]:
        return gated_stream(generation_gate, chunks)

    @asynccontextmanager
    async def lifespan(_app: Any):
        yield
        close = getattr(session, "close", None)
        if callable(close):
            close()

    app = FastAPI(title="AX Engine MLX OpenAI Shim", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "ax-engine-openai-mlx-shim"}

    @app.get("/v1/models")
    def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": model_id, "object": "model", "owned_by": MODEL_OWNER}],
        }

    @app.post("/v1/completions")
    async def completions(request: Request) -> Any:
        try:
            payload = await request.json()
        except ValueError:
            return openai_error(400, "request body must be valid JSON")
        # Object validation must precede drop_null_sampling_params: its
        # `key in payload` membership checks raise TypeError (a 500) on
        # scalar JSON bodies instead of the intended 400.
        error = validate_payload_object(payload)
        if error is None:
            payload = drop_null_sampling_params(payload)
            error = (
                validate_model(payload, model_id)
                or require_max_tokens(payload)
                or validate_sampling_params(payload)
                or validate_metadata(payload)
                or validate_choice_params(payload, "completion")
            )
        if error is not None:
            return openai_error(*error)

        try:
            input_tokens, _prompt_text = prompt_to_tokens(payload.get("prompt"), tokenizer)
        except OpenAiShimError:
            return openai_error(400, COMPLETION_REQUEST_ERROR)

        if payload.get("stream") is True:
            events = serialized_stream(
                stream_completion_chunks(
                    session,
                    tokenizer,
                    model_id,
                    input_tokens,
                    payload,
                    "completion",
                )
            )
            return StreamingResponse(events, media_type="text/event-stream")

        def _blocking_completion() -> Any:
            return session.generate(input_tokens, **session_generate_kwargs(payload, model_id))

        # generate() blocks for the whole generation; running it inline would
        # park the event loop and stall every concurrent request, /health
        # included. The gate is awaited by the async task, so waiting for it
        # never occupies a threadpool thread.
        async with generation_gate:
            result = await anyio.to_thread.run_sync(_blocking_completion)
        text = result_text(result, tokenizer)
        text, stop_hit = truncate_at_stop(text, client_stop_sequences(payload))
        return {
            "id": f"cmpl-{result.request_id}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": model_id,
            "choices": [
                {
                    "index": 0,
                    "text": text,
                    "finish_reason": "stop" if stop_hit else finish_reason(result.finish_reason),
                }
            ],
            "usage": result_usage(result, input_tokens),
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Any:
        try:
            payload = await request.json()
        except ValueError:
            return openai_error(400, "request body must be valid JSON")
        # Object validation must precede drop_null_sampling_params; see the
        # completions handler.
        error = validate_payload_object(payload)
        if error is None:
            payload = drop_null_sampling_params(payload)
            error = (
                validate_model(payload, model_id)
                or require_max_tokens(payload)
                or validate_sampling_params(payload)
                or validate_metadata(payload)
                or validate_choice_params(payload, "chat")
            )
        if error is not None:
            return openai_error(*error)

        try:
            prompt = render_chat_prompt(
                payload.get("messages") or [],
                model_id,
                payload.get("tools"),
                payload.get("tool_choice"),
            )
            input_tokens, _prompt_text = prompt_to_tokens(prompt, tokenizer)
        except OpenAiShimError:
            return openai_error(400, CHAT_COMPLETION_REQUEST_ERROR)

        parse_tool_calls = openai_tools_are_enabled(
            payload.get("tools"), payload.get("tool_choice")
        )
        if payload.get("stream") is True:
            if parse_tool_calls:

                def _blocking_tool_chat() -> Any:
                    kwargs = session_generate_kwargs(payload, model_id)
                    return session.generate(input_tokens, **kwargs)

                # Blocking generate off the event loop; see the completions
                # handler for rationale.
                async with generation_gate:
                    result = await anyio.to_thread.run_sync(_blocking_tool_chat)
                text = result_text(result, tokenizer)
                # Client stops apply to visible content only; a parsed tool
                # call is never truncated (same contract as the Rust server).
                text, buffered_finish, stop_hit = resolve_tool_chat_stop(
                    text,
                    client_stop_sequences(payload),
                    finish_reason(result.finish_reason),
                )
                events = stream_buffered_tool_chat_chunks(
                    model_id,
                    result.request_id,
                    text,
                    buffered_finish,
                    parse_tool_calls=not stop_hit,
                    include_usage=stream_include_usage(payload),
                    token_usage=result_usage(result, input_tokens),
                )
                return StreamingResponse(events, media_type="text/event-stream")
            gated_events = serialized_stream(
                stream_completion_chunks(
                    session,
                    tokenizer,
                    model_id,
                    input_tokens,
                    payload,
                    "chat",
                )
            )
            return StreamingResponse(gated_events, media_type="text/event-stream")

        def _blocking_chat() -> Any:
            return session.generate(input_tokens, **session_generate_kwargs(payload, model_id))

        # Blocking generate off the event loop; see the completions handler
        # for rationale.
        async with generation_gate:
            result = await anyio.to_thread.run_sync(_blocking_chat)
        text = result_text(result, tokenizer)
        # Client stops apply to visible content only; a parsed tool call is
        # never truncated (same order as the streaming tool-chat path above).
        tool_calls: list[dict[str, Any]] | None = None
        response_finish_reason = finish_reason(result.finish_reason)
        if parse_tool_calls:
            text, response_finish_reason, stop_hit = resolve_tool_chat_stop(
                text, client_stop_sequences(payload), response_finish_reason
            )
            if not stop_hit:
                text, tool_calls = extract_tool_calls(text)
                if tool_calls:
                    response_finish_reason = tool_call_finish(response_finish_reason)
        else:
            text, stop_hit = truncate_at_stop(text, client_stop_sequences(payload))
            if stop_hit:
                response_finish_reason = "stop"
        message: dict[str, Any] = {"role": "assistant", "content": text}
        if tool_calls:
            message["tool_calls"] = tool_calls
        return {
            "id": f"chatcmpl-{result.request_id}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_id,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": response_finish_reason,
                }
            ],
            "usage": result_usage(result, input_tokens),
        }

    def openai_error(status: int, message: str, *, code: str = "invalid_request") -> Any:
        return JSONResponse(
            status_code=status,
            content={"error": openai_error_body(message, code, client_error=status < 500)},
        )

    @app.exception_handler(Exception)
    async def unhandled_exception(_request: Request, exc: Exception) -> Any:
        # Unexpected failures must surface as the OpenAI-style JSON error
        # envelope instead of Starlette's plain-text 500. The code is distinct
        # from client 400s and the engine message is surfaced, mirroring the
        # Rust server's server_error/engine_error responses.
        return openai_error(500, str(exc), code="internal_error")

    return app


def build_session(
    *,
    model_id: str,
    mlx_model_artifacts_dir: str | None,
    session_factory: Callable[..., Any] | None,
    session_kwargs: dict[str, Any] | None,
) -> Any:
    factory: Callable[..., Any]
    if session_factory is None:
        from . import Session

        factory = Session
    else:
        factory = session_factory
    kwargs: dict[str, Any] = {"model_id": model_id, "mlx": True}
    if mlx_model_artifacts_dir is not None:
        kwargs["mlx_model_artifacts_dir"] = mlx_model_artifacts_dir
    kwargs.update(session_kwargs or {})
    return factory(**kwargs)


def validate_model(payload: dict[str, Any], model_id: str) -> tuple[int, str] | None:
    requested = payload.get("model")
    if requested is not None and requested != model_id:
        return (
            400,
            f"requested model {requested} does not match configured model {model_id}",
        )
    return None


def validate_payload_object(payload: Any) -> tuple[int, str] | None:
    if not isinstance(payload, dict):
        return 400, "OpenAI-compatible MLX shim request body must be a JSON object"
    # Reject malformed flags before selecting the response type or starting generation.
    stream = payload.get("stream")
    if stream is not None and not isinstance(stream, bool):
        return 400, "stream must be a boolean"
    options = payload.get("stream_options")
    if options is not None:
        if not isinstance(options, dict):
            return 400, "stream_options must be an object"
        include_usage = options.get("include_usage")
        if include_usage is not None and not isinstance(include_usage, bool):
            return 400, "stream_options.include_usage must be a boolean"
    return None


def requested_max_tokens(payload: dict[str, Any]) -> tuple[str, Any]:
    """The effective output-token budget key and raw value.

    ``max_completion_tokens`` takes precedence over the legacy ``max_tokens``
    (docs/API-COMPATIBILITY.md; the Rust server resolves them in the same
    order). The key is returned so validation errors name the field the
    client actually set.
    """
    if payload.get("max_completion_tokens") is not None:
        return "max_completion_tokens", payload["max_completion_tokens"]
    return "max_tokens", payload.get("max_tokens")


def require_max_tokens(payload: dict[str, Any]) -> tuple[int, str] | None:
    key, max_tokens = requested_max_tokens(payload)
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
        return 400, f"OpenAI-compatible MLX shim requires {key} > 0"
    if max_tokens > MAX_OUTPUT_TOKENS_LIMIT:
        return (
            400,
            f"OpenAI-compatible MLX shim requires {key} <= {MAX_OUTPUT_TOKENS_LIMIT}",
        )
    return None


def drop_null_sampling_params(payload: dict[str, Any]) -> dict[str, Any]:
    """Treat explicit JSON null sampling parameters as absent.

    OpenAI clients routinely send ``"temperature": null``; without this,
    ``float(None)`` turns a well-formed request into a server error.
    """
    if any(key in payload and payload[key] is None for key in SAMPLING_PARAM_KEYS):
        normalized = dict(payload)
        for key in SAMPLING_PARAM_KEYS:
            if key in normalized and normalized[key] is None:
                del normalized[key]
        return normalized
    return payload


def validate_sampling_params(payload: dict[str, Any]) -> tuple[int, str] | None:
    for key in ("temperature", "top_p", "repetition_penalty", "min_p"):
        value = payload.get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return 400, f"OpenAI-compatible MLX shim requires {key} to be numeric"
        # Python accepts unbounded integers and JSON exponent overflow. Reject
        # values that overflow either float() or the native f32 binding before
        # committing stream headers or calling the engine.
        try:
            numeric = float(value)
        except OverflowError:
            return 400, f"OpenAI-compatible MLX shim requires {key} to be a finite float32"
        if not math.isfinite(numeric) or abs(numeric) > MAX_SAMPLING_FLOAT:
            return 400, f"OpenAI-compatible MLX shim requires {key} to be a finite float32"
    for key, limit in (("top_k", TOP_K_LIMIT), ("seed", SEED_LIMIT)):
        value = payload.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            return 400, f"OpenAI-compatible MLX shim requires {key} to be an integer"
        if value is not None and value < 0:
            return 400, f"OpenAI-compatible MLX shim requires {key} to be non-negative"
        if value is not None and value > limit:
            return 400, f"OpenAI-compatible MLX shim requires {key} to be <= {limit}"
    min_p = payload.get("min_p")
    if min_p is not None and not 0.0 <= float(min_p) <= 1.0:
        return 400, "OpenAI-compatible MLX shim requires min_p to be within [0, 1]"
    # The Python session has no presence/frequency penalty or logit_bias
    # input; silently ignoring a non-neutral value would answer 200 as though
    # it had been applied.
    for key in ("presence_penalty", "frequency_penalty"):
        value = payload.get(key)
        if value is not None and value != 0:
            return 400, f"OpenAI-compatible MLX shim does not support {key}"
    if payload.get("logit_bias"):
        return 400, "OpenAI-compatible MLX shim does not support logit_bias"
    return None


def default_repetition_penalty(model_id: str, temperature: float) -> float:
    """Default penalty when the request sends none, matching the Rust server.

    Greedy requests keep 1.0 so the deterministic argmax fast path stays on;
    sampled Qwen/Gemma requests get the mild 1.1 default (GLM keeps 1.0).
    """
    if temperature <= 0.0:
        return 1.0
    normalized = model_id.lower()
    if "glm" in normalized:
        return 1.0
    if "qwen" in normalized or "gemma" in normalized:
        return 1.1
    return 1.0


MAX_CLIENT_STOP_SEQUENCES = 4
MAX_CLIENT_STOP_SEQUENCE_BYTES = 256


def validate_choice_params(payload: dict[str, Any], endpoint: str) -> tuple[int, str] | None:
    """Reject choice-count, logprob and stop options the shim cannot honor.

    Mirrors the Rust server: one choice per request, and malformed ``stop``
    fails closed. The shim returns no logprobs at all, so any logprob request
    is refused instead of answering 200 without them.
    """
    for key in ("n", "best_of"):
        value = payload.get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            return 400, f"OpenAI-compatible MLX shim requires {key} to be a positive integer"
        if value != 1:
            return 400, f"{key} above 1 is not supported; AX generates one choice per request"
    logprobs = payload.get("logprobs")
    if endpoint == "chat":
        requested = logprobs is True or bool(payload.get("top_logprobs"))
    else:
        requested = logprobs is not None and logprobs is not False
    if requested:
        return 400, "OpenAI-compatible MLX shim does not support logprobs"
    stop = payload.get("stop")
    if stop is None:
        return None
    if isinstance(stop, str):
        stops = [stop]
    elif isinstance(stop, list) and all(isinstance(item, str) for item in stop):
        stops = stop
    else:
        return 400, "stop must be a string or an array of strings"
    if len(stops) > MAX_CLIENT_STOP_SEQUENCES:
        return (
            400,
            f"stop accepts at most {MAX_CLIENT_STOP_SEQUENCES} sequences (received {len(stops)})",
        )
    for sequence in stops:
        if not sequence:
            return 400, "stop sequences must not be empty"
        try:
            byte_length = len(sequence.encode("utf-8"))
        except UnicodeEncodeError:
            # JSON escapes can carry unpaired surrogates into Python strings.
            return 400, "stop sequences must be valid UTF-8"
        if byte_length > MAX_CLIENT_STOP_SEQUENCE_BYTES:
            return (
                400,
                f"stop sequences must be at most {MAX_CLIENT_STOP_SEQUENCE_BYTES} bytes",
            )
    return None


def validate_metadata(payload: dict[str, Any]) -> tuple[int, str] | None:
    metadata = payload.get("metadata")
    if metadata is not None and not isinstance(metadata, str):
        return 400, "OpenAI-compatible MLX shim requires metadata to be a string"
    return None


def session_generate_kwargs(payload: dict[str, Any], model_id: str = "") -> dict[str, Any]:
    """Sampling kwargs shared by every generate/stream_generate call site.

    ``min_p`` is forwarded only when the client provided it so the shim keeps
    working against sessions built before min_p existed. The output-token
    budget resolves through :func:`requested_max_tokens` so
    ``max_completion_tokens`` is honored as validated.
    """
    temperature = float(payload.get("temperature", 0.0))
    default_rp = default_repetition_penalty(model_id, temperature)
    _max_tokens_key, max_tokens = requested_max_tokens(payload)
    seed = payload.get("seed")
    kwargs: dict[str, Any] = {
        "max_output_tokens": int(max_tokens),
        "temperature": temperature,
        "top_p": float(payload.get("top_p", 1.0)),
        "top_k": int(payload.get("top_k", 0)),
        "repetition_penalty": float(payload.get("repetition_penalty", default_rp)),
        "seed": int(seed) if seed is not None else None,
        "stop_sequences": client_stop_sequences(payload) or None,
        "metadata": payload.get("metadata"),
    }
    if payload.get("min_p") is not None:
        kwargs["min_p"] = float(payload["min_p"])
    return kwargs


def stream_include_usage(payload: dict[str, Any]) -> bool:
    """True when ``stream_options.include_usage`` asks for a final usage chunk.

    The requested chunk carries an empty ``choices`` array, mirroring the Rust
    server's ``stream_usage_chunk`` (docs/API-COMPATIBILITY.md).
    """
    options = payload.get("stream_options")
    return isinstance(options, dict) and options.get("include_usage") is True


def stream_completion_chunks(
    session: Any,
    tokenizer: Any,
    model_id: str,
    input_tokens: list[int],
    payload: dict[str, Any],
    kind: str,
) -> Iterator[str]:
    """Emit one SSE chunk per generation event.

    Mutually-exclusive access to the session is enforced by the caller (see
    ``serialized_stream`` in ``create_app``): this generator must run inside
    the generation gate for its whole lifetime, so it never takes a lock
    itself.

    The HTTP status is committed before this generator runs, so a session
    failure cannot become an error status: it emits a final SSE
    ``event: error`` frame carrying the OpenAI error envelope (the shape the
    Rust server and the language SDKs parse) followed by ``data: [DONE]``,
    keeping any partial content already streamed.
    """
    stream_id = f"{'chatcmpl' if kind == 'chat' else 'cmpl'}-{int(time.time() * 1000)}"
    created = int(time.time())
    include_usage = stream_include_usage(payload)
    accumulated_tokens: list[int] = []
    prev_text_len = 0
    role_emitted = False
    stops = client_stop_sequences(payload)
    held_text = ""
    stop_hit = False
    streamed_delta_text = False
    # Authoritative counts from the terminal response (a text-only delegated
    # backend leaves the token arrays empty).
    response_prompt_token_count: int | None = None
    response_output_token_count: int | None = None
    try:
        kwargs = session_generate_kwargs(payload, model_id)
        generator = session.stream_generate(input_tokens, **kwargs)
        for event in generator:
            if event.event == "step" and (event.delta_tokens or event.delta_text is not None):
                accumulated_tokens.extend(event.delta_tokens)
                # Prefer engine-provided delta_text: cumulative re-decode corrupts
                # multi-token glyphs (ZWJ emoji) when a partial sequence yields
                # U+FFFD that is then counted as "already sent".
                if event.delta_text is not None:
                    streamed_delta_text = True
                    new_text = event.delta_text
                    if new_text:
                        # Keep prev_text_len aligned for any residual flush path.
                        prev_text_len += len(new_text)
                else:
                    full_text = tokenizer.decode(accumulated_tokens)
                    # A trailing U+FFFD run marks an incomplete UTF-8 sequence
                    # a later token may complete. Counting it as emitted
                    # swallows the finished glyph (the complete decode can be
                    # shorter than its replacement-char placeholder), so only
                    # the stable prefix advances prev_text_len; the response
                    # flush below re-decodes and emits any held-back remainder.
                    stable_text = full_text.rstrip("\ufffd")
                    new_text = stable_text[prev_text_len:]
                    prev_text_len = len(stable_text)
                if new_text and stops:
                    # Client stop strings are enforced on the visible text:
                    # emit only up to the match, then finish with "stop". A stop
                    # split across two deltas must not leak its already-emitted
                    # prefix, so the longest suffix of the pending text that
                    # could still complete a stop is held back until the next
                    # delta disambiguates it.
                    #
                    # Only the held suffix and the new delta are searched. Text
                    # already emitted cannot start a match: every suffix of the
                    # stream that is a proper prefix of a stop lies inside
                    # ``held_text`` (see ``split_held_stop_prefix``), and a
                    # match completed by an earlier delta ended the stream.
                    # Searching the whole emitted text again on every delta
                    # made a long stream quadratic in its length.
                    pending, stop_hit = truncate_at_stop(held_text + new_text, stops)
                    if stop_hit:
                        new_text, held_text = pending, ""
                    else:
                        new_text, held_text = split_held_stop_prefix(pending, stops)
                if new_text:
                    emit_role = kind == "chat" and not role_emitted
                    role_emitted = role_emitted or emit_role
                    yield sse_chunk(
                        stream_id,
                        created,
                        model_id,
                        new_text,
                        None,
                        kind,
                        emit_role=emit_role,
                    )
                if stop_hit:
                    if kind == "chat" and not role_emitted:
                        yield sse_chunk(
                            stream_id, created, model_id, "", None, kind, emit_role=True
                        )
                    yield sse_chunk(stream_id, created, model_id, "", "stop", kind)
                    break
            elif event.event == "response" and event.response is not None:
                response_prompt_token_count = getattr(event.response, "prompt_token_count", None)
                response_output_token_count = getattr(event.response, "output_token_count", None)
                # Flush any remaining text from incomplete UTF-8 sequences when
                # the stream path never supplied delta_text (legacy fallback).
                # On a delta_text stream prev_text_len counts engine delta
                # lengths, which can diverge from a cumulative re-decode (a
                # max_tokens cut inside a multi-codepoint sequence decodes to a
                # trailing U+FFFD the engine deliberately withheld), so the
                # re-decode flush must be skipped there entirely; the
                # delta_text-is-None check on this event cannot detect that.
                remaining = ""
                if accumulated_tokens and not streamed_delta_text and event.delta_text is None:
                    final_text = tokenizer.decode(accumulated_tokens)
                    remaining = final_text[prev_text_len:]
                # No later delta can complete a stop. Release the held prefix and
                # legacy decoder remainder together so a stop spanning both cannot
                # leak, and report the same finish reason as the non-stream path.
                # As above, a match cannot start in text already emitted.
                pending = held_text + remaining
                held_text = ""
                if pending and stops:
                    pending, stop_hit = truncate_at_stop(pending, stops)
                if pending:
                    emit_role = kind == "chat" and not role_emitted
                    role_emitted = role_emitted or emit_role
                    yield sse_chunk(
                        stream_id,
                        created,
                        model_id,
                        pending,
                        None,
                        kind,
                        emit_role=emit_role,
                    )
                # OpenAI spec: the role must appear in at least one chunk. If no
                # content chunks were emitted (0-token completion), emit a role-only
                # chunk before the finish_reason chunk so clients can read the role.
                if kind == "chat" and not role_emitted:
                    yield sse_chunk(stream_id, created, model_id, "", None, kind, emit_role=True)
                yield sse_chunk(
                    stream_id,
                    created,
                    model_id,
                    "",
                    "stop" if stop_hit else finish_reason(event.response.finish_reason),
                    kind,
                )
    except Exception as error:
        yield sse_error_chunk(str(error))
        yield "data: [DONE]\n\n"
        return
    if include_usage:
        yield sse_usage_chunk(
            stream_id,
            created,
            model_id,
            usage(
                input_tokens,
                accumulated_tokens,
                response_prompt_token_count,
                response_output_token_count,
            ),
            kind,
        )
    yield "data: [DONE]\n\n"


def sse_chunk(
    stream_id: str,
    created: int,
    model_id: str,
    text: str,
    reason: str | None,
    kind: str,
    *,
    emit_role: bool = False,
) -> str:
    if kind == "chat":
        delta: dict[str, Any] = {"content": text}
        if emit_role:
            delta["role"] = "assistant"
        choice: dict[str, Any] = {
            "index": 0,
            "delta": delta,
            "finish_reason": reason,
        }
        object_name = "chat.completion.chunk"
    else:
        choice = {"index": 0, "text": text, "finish_reason": reason}
        object_name = "text_completion.chunk"
    payload = {
        "id": stream_id,
        "object": object_name,
        "created": created,
        "model": model_id,
        "choices": [choice],
    }
    return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"


def sse_usage_chunk(
    stream_id: str,
    created: int,
    model_id: str,
    token_usage: dict[str, int],
    kind: str,
) -> str:
    """Final chunk for ``stream_options.include_usage``: empty choices + usage."""
    object_name = "chat.completion.chunk" if kind == "chat" else "text_completion.chunk"
    payload = {
        "id": stream_id,
        "object": object_name,
        "created": created,
        "model": model_id,
        "choices": [],
        "usage": token_usage,
    }
    return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"


def sse_error_chunk(message: str, code: str = "internal_error") -> str:
    """Terminal SSE error frame for failures after the response has started.

    Mirrors the Rust server's stream error event: an ``event: error`` frame
    whose data is the OpenAI error envelope the language SDKs parse. The
    caller follows it with ``data: [DONE]``.
    """
    payload = {"error": openai_error_body(message, code, client_error=False)}
    return f"event: error\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n"


def openai_error_body(message: str, code: str, *, client_error: bool) -> dict[str, Any]:
    """OpenAI error object with the same fields as the Rust server's ``ErrorBody``."""
    return {
        "type": "invalid_request_error" if client_error else "server_error",
        "code": code,
        "param": None,
        "message": message,
    }


def stream_buffered_tool_chat_chunks(
    model_id: str,
    request_id: int,
    text: str,
    terminal_reason: str | None,
    *,
    parse_tool_calls: bool = True,
    include_usage: bool = False,
    token_usage: dict[str, int] | None = None,
) -> Iterator[str]:
    stream_id = f"chatcmpl-{request_id}"
    created = int(time.time())
    content, tool_calls = extract_tool_calls(text) if parse_tool_calls else (text, None)
    role_emitted = False
    if content:
        yield chat_sse_payload(
            stream_id,
            created,
            model_id,
            {"role": "assistant", "content": content},
            None,
        )
        role_emitted = True
    if tool_calls:
        delta_tool_calls = [
            {
                "index": index,
                "id": call["id"],
                "type": call["type"],
                "function": {
                    "name": call["function"]["name"],
                    "arguments": call["function"]["arguments"],
                },
            }
            for index, call in enumerate(tool_calls)
        ]
        delta: dict[str, Any] = {"tool_calls": delta_tool_calls}
        if not role_emitted:
            delta["role"] = "assistant"
        yield chat_sse_payload(stream_id, created, model_id, delta, None)
        terminal_reason = tool_call_finish(terminal_reason)
        role_emitted = True
    if not role_emitted:
        yield chat_sse_payload(
            stream_id,
            created,
            model_id,
            {"role": "assistant", "content": ""},
            None,
        )
    yield chat_sse_payload(stream_id, created, model_id, {}, terminal_reason)
    if include_usage and token_usage is not None:
        yield sse_usage_chunk(stream_id, created, model_id, token_usage, "chat")
    yield "data: [DONE]\n\n"


def chat_sse_payload(
    stream_id: str,
    created: int,
    model_id: str,
    delta: dict[str, Any],
    reason: str | None,
) -> str:
    payload = {
        "id": stream_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_id,
        "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
    }
    return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"


def main() -> None:
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Run the AX Engine MLX OpenAI shim")
    parser.add_argument("--model-id", default="qwen3_dense")
    parser.add_argument("--mlx-model-artifacts-dir", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=31418)
    args = parser.parse_args()

    app = create_app(
        model_id=args.model_id,
        mlx_model_artifacts_dir=args.mlx_model_artifacts_dir,
        tokenizer_path=args.tokenizer,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
