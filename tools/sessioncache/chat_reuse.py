"""Replay against matching greedy servers with cache disabled (cold) and fresh (warm).

Use server root URLs and full chat receipts. Supply --image only on vision routes.
TTFT is client time to first nonempty content. Single samples are diagnostic.
"""
import argparse
import base64
import json
from pathlib import Path
import time
import urllib.request


def stream(url, body):
    request = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
    pieces = []
    first = usage = ids = finish = None
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=120) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise ValueError("chat stream error")
            if event.get("usage"):
                usage = event["usage"]
            if "token_ids" in event.get("strix", {}):
                ids = event["strix"]["token_ids"]
            for choice in event["choices"]:
                content = choice["delta"].get("content")
                if content:
                    if first is None:
                        first = (time.monotonic() - start) * 1000
                    pieces.append(content)
                finish = choice.get("finish_reason") or finish
        else:
            raise ValueError("truncated chat stream")
    if not usage or not ids or first is None or finish not in ("stop", "length"):
        raise ValueError("missing chat output, finish, usage or token IDs")
    prompt = usage["prompt_tokens"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    if (type(prompt) is not int or type(cached) is not int or not 0 <= cached < prompt
            or not isinstance(ids, list) or len(ids) != usage["completion_tokens"]):
        raise ValueError("invalid token accounting")
    return ("".join(pieces), ids, finish), dict(prompt_tokens=prompt, reused_tokens=cached,
                                              evaluated_tokens=prompt - cached, ttft_ms=first)


def replay(cold, warm, image=None, send=stream):
    messages = []

    def request(content):
        messages.append(dict(role="user", content=content))
        return dict(messages=messages.copy(), temperature=0, max_tokens=64, stream=True,
                    stream_options=dict(include_usage=True), return_token_ids=True)

    prior, stats = send(warm, request("Responde en español en una frase. ¿Por qué el cielo es azul?"))
    if stats["reused_tokens"]:
        raise ValueError("warm server must start with an empty cache")
    cases = [("multilingual", "その説明を日本語で一文にまとめてください。")]
    if image:
        cases.append(("image_append", [dict(type="text", text="Describe this image in English."),
                                       dict(type="image_url", image_url=dict(url=image))]))
    for name, content in cases:
        messages.append(dict(role="assistant", content=prior[0]))
        body = request(content)
        reference, baseline = send(cold, body)
        result, current = send(warm, body)
        # The last generated ID can still be pending at the live frontier.
        frontier = stats["prompt_tokens"] + len(prior[1]) - 1
        if baseline["reused_tokens"] or baseline["prompt_tokens"] != current["prompt_tokens"]:
            raise ValueError(name + ": contaminated cold replay or unequal prompts")
        if current["reused_tokens"] < frontier or current["evaluated_tokens"] >= baseline["evaluated_tokens"]:
            raise ValueError(name + ": prior context reread")
        if reference != result:
            raise ValueError(name + ": deterministic output differs")
        yield dict(case=name, cold=baseline, warm=current,
                   ttft_saved_ms=baseline["ttft_ms"] - current["ttft_ms"])
        prior, stats = result, current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cold")
    parser.add_argument("--warm")
    parser.add_argument("--image", type=Path, help="PNG for vision-capable servers")
    parser.add_argument("--dry-run", action="store_true", help="plan only, no HTTP or qualification")
    args = parser.parse_args()
    image = None
    if args.image:
        data = args.image.read_bytes()
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            parser.error("expected a PNG")
        image = "data:image/png;base64," + base64.b64encode(data).decode()
    if args.dry_run:
        print("PLAN warm Spanish seed, cold/warm multilingual Japanese follow-up")
        print("PLAN cold/warm image_append" if image else "SKIP image_append (requires --image)")
        return
    if not args.cold or not args.warm or args.cold.rstrip("/") == args.warm.rstrip("/"):
        parser.error("supply distinct --cold and --warm server roots")
    for row in replay(args.cold, args.warm, image):
        print(json.dumps(row), flush=True)
    if not image:
        print("SKIP image_append (requires --image)")


if __name__ == "__main__":
    main()
