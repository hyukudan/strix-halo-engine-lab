"""Client-side observations of the direct chat SSE contract. Never dispatch a generated tool."""
from __future__ import annotations

import json
import time

IDENTITY = "tool-frame-deltas@1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def tool_request(path):
    body = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(body, dict) and set(body) == {"messages", "tools"} and
            all(isinstance(v, list) and v for v in body.values()), "provide only messages and tools")
    require(all(isinstance(t, dict) and t.get("type") == "function" and isinstance(t.get("function"), dict) and
                t["function"].get("name") for t in body["tools"]),
            "need named function tools")
    return body


def collect(events, start, candidate, clock=time.monotonic):
    """Reassemble by index, preserving argument bytes, content and reasoning across event boundaries."""
    final = usage = first_name = first_arguments = None
    headers = 0
    content, reasoning, calls, ids = [], [], [], set()
    for payload in events:
        elapsed = (clock() - start) * 1000
        if payload == b"[DONE]":
            require(final is not None and usage is not None and first_arguments is not None and
                    all(t["arguments"] for t in calls), "incomplete tool stream")
            receipt = final["strix"].get("chat_tool_deltas")
            require((receipt is not None) == candidate, "wrong tool delivery policy")
            if candidate:
                require(receipt["identity"] == IDENTITY and
                        receipt["calls"] == receipt["closed_before_finish"] == len(calls) and
                        receipt["early_names"] == headers > 0 and first_name <= first_arguments,
                        "no early closed-call evidence")
            final["usage"] = usage
            final["assistant"] = dict(content="".join(content), reasoning="".join(reasoning), calls=calls)
            return final, dict(wall_ms=elapsed, first_name_ms=first_name, first_arguments_ms=first_arguments)
        event = json.loads(payload)
        require("error" not in event and usage is None, "failed stream or data after usage")
        if not event["choices"]:
            require(final is not None, "usage before finish")
            usage = event["usage"]
            continue
        require(final is None and len(event["choices"]) == 1, "extra tool completion")
        choice = event["choices"][0]
        delta = choice["delta"]
        content.append(delta.get("content") or "")
        reasoning.append(delta.get("reasoning_content") or "")
        for part in delta.get("tool_calls", ()):
            i, function = part.get("index"), part.get("function")
            require(type(i) is int and 0 <= i <= len(calls), "invalid tool index")
            require(isinstance(function, dict) and isinstance(function.get("arguments"), str), "invalid arguments")
            if i == len(calls):
                require(part.get("type") == "function" and part.get("id") and part["id"] not in ids and
                        function.get("name") and (candidate or function["arguments"]), "invalid tool header")
                if not function["arguments"]:
                    headers += 1
                ids.add(part["id"])
                calls.append(dict(name=function["name"], arguments=""))
                if first_name is None:
                    first_name = elapsed
            else:
                require(candidate and "id" not in part and "type" not in part and "name" not in function and
                        function["arguments"],
                        "duplicate tool header")
            args = function["arguments"]
            if args:
                require(not calls[i]["arguments"] and isinstance(json.loads(args), dict),
                        "expected one settled argument object")
                calls[i]["arguments"] = args
                if first_arguments is None:
                    first_arguments = elapsed
        if choice["finish_reason"] is not None:
            require(choice["finish_reason"] == "tool_calls", "expected a complete tool response")
            final = event
    raise ValueError("tool stream ended without [DONE]")
