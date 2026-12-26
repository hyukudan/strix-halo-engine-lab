"""Loopback HTTP test. Only the device calls are substituted."""
import json
import re
import subprocess
import sys
import urllib.request

with subprocess.Popen([sys.argv[1], "http"], stderr=subprocess.PIPE, text=True) as server:
    try:
        for line in server.stderr:
            print(line, end="")
            match = re.search(r"READY (http://127.0.0.1:\d+)", line)
            if match:
                break
        else:
            raise RuntimeError("no listener")
        data = {"model": "test", "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0, "max_tokens": 3, "enable_thinking": False}
        req = urllib.request.Request(match[1] + "/v1/chat/completions",
                                     json.dumps(data).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as response:
            result = json.load(response)
        assert result["choices"][0]["message"]["content"] == "ABC", result
        assert result["usage"]["completion_tokens"] == 3, result
        assert server.wait(timeout=10) == 0
    finally:
        if server.poll() is None:
            server.kill()
