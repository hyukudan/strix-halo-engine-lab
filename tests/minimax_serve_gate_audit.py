#!/usr/bin/env python3
"""Check start-gate ordering across the native service and the shared shell."""
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def ordered(path, *steps):
    source = (ROOT / path).read_text(encoding="utf-8")
    position = 0
    for step in steps:
        found = source.find(step, position)
        if found == -1:
            raise AssertionError(f"{path}: missing or out of order: {step}")
        position = found + len(step)


ordered(
    "src/device/hip_gate.cpp",
    "void bind_hip_service(",
    'if (!envcfg::flag("STRIX_HIP_SERVICE_GATE", true, EnvFlagMatch::exact)) return;',
    "apply_runtime_policy(",
    "bind_hip(Request{}",
)
ordered(
    "src/minimax/serve/serve_runtime.cpp",
    "std::unique_ptr<ServiceAssets> load_native_service(const ServePreparation& p) {\n"
    "    strix::device::bind_hip_service();\n"
    "    return std::make_unique<NativeAssets>(p);\n}",
)
ordered(
    "src/minimax/serve/session_service.cpp",
    "if(!loader)loader=load_native_service;",
    "f.sampling_default = SampledAcceptance::coupled;",
    "f.validate=[]",
    "if (s.sampler_options.acceptance != SampledAcceptance::coupled)",
    "p->sampler_options = s.sampler_options;",
    "f.create=[loader]",
    "const auto& p=prepared(s);",
    "return std::make_unique<Service>(p,loader(p),s.description);",
    'factories.install("minimax",',
)
ordered(
    "src/serve/run.cpp",
    "if (family_inspect)",
    "serve_session(config, service, owner_on_caller);",
    "auto service = factory->create(selection);",
    "service->startup()",
    "service->follow()",
    "serve_leader(*service, false);",
)
ordered(
    "src/serve/serve_session.cpp",
    "server.listen();",
    "service.listening(config, server.port());",
    "std::thread owner(run_owner);",
)
print("MiniMax serve gate audit PASS")
