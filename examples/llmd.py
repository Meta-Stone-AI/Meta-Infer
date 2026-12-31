"""Render the official llm-d file discovery and Envoy setup for one SGLang P/D pair."""

import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit

EPP = "ghcr.io/llm-d/llm-d-router-endpoint-picker@sha256:8c6b24302ed21a1c4aa6ba2306187236519a8fdc92282998b33e65c6a446c516"
SIDECAR = "ghcr.io/llm-d/llm-d-router-disagg-sidecar@sha256:b9f4a7c85dca3869ed296cc7e94823d414c260514af356a92850fdcab330e396"
ENVOY = "envoyproxy/envoy@sha256:8de97e654644827d62afdbf7e1d3dc9fee01a8690d410dd1c63a30dc6b6cecbb"


def typed(kind, **values):
    return {"@type": "type.googleapis.com/" + kind, **values}


def socket(address, port):
    return {"socket_address": {"address": address, "port_value": port}}


def cluster(name, host, port, *, grpc=False, worker=False):
    definition = {
        "name": name,
        "type": "STATIC",
        "connect_timeout": "3s",
        "load_assignment": {
            "cluster_name": name,
            "endpoints": [{"lb_endpoints": [{"endpoint": {"address": socket(host, port)}}]}],
        },
    }
    if grpc or worker:
        protocol = "http2_protocol_options" if grpc else "http_protocol_options"
        settings = {"explicit_http_config": {protocol: {}}}
        if worker:
            # Keep the upstream pool shorter than Uvicorn's five-second idle timer.
            settings["common_http_protocol_options"] = {"idle_timeout": "3s"}
        key = "envoy.extensions.upstreams.http.v3.HttpProtocolOptions"
        definition["typed_extension_protocol_options"] = {key: typed(key, **settings)}
    return definition


def endpoint(name, addr, port, role):
    return {
        "name": name,
        "address": addr,
        "port": str(port),
        "labels": {"llm-d.ai/role": role},
    }


def listener(name, addr, port, filters):
    return {
        "name": name,
        "address": socket(addr, port),
        "filter_chains": [{"filters": filters}],
    }


def route(match, cluster, *, bypass=False):
    data = {
        "match": match,
        "route": {"cluster": cluster, "timeout": "1800s", "idle_timeout": "1800s"},
    }
    if bypass:
        data["typed_per_filter_config"] = {
            "envoy.filters.http.ext_proc": typed(
                "envoy.extensions.filters.http.ext_proc.v3.ExtProcPerRoute",
                disabled=True,
            )
        }
    return data


def service(image, command, **kwargs):
    return {
        "image": image,
        "network_mode": "host",
        "runtime": "runc",
        "restart": "no",
        "cpus": 2,
        "mem_limit": "4g",
        "command": command,
        **kwargs,
    }


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", required=True, type=Path)
parser.add_argument("--host", required=True)
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--internal-base", type=int, required=True)
parser.add_argument("--prefill", required=True)
parser.add_argument("--decode", required=True)
parser.add_argument("--bootstrap-port", type=int, required=True)
a = parser.parse_args()
P, D = (urlsplit(s) for s in (a.prefill, a.decode))
if P.scheme != "http" or D.scheme != "http" or not P.port or not D.port:
    parser.error("prefill and decode must be HTTP endpoints with explicit ports")
if P.hostname != a.host:
    parser.error("the frontend must share the prefill bootstrap address")
base = a.internal_base
sidecar, epp, epp_health, epp_metrics, relay, prefill_relay = range(base, base + 6)
a.out.mkdir(parents=True, exist_ok=False)


def save(name, data):
    (a.out / name).write_text(json.dumps(data, indent=2) + "\n")


save(
    "endpoints.json",
    {
        "endpoints": [
            endpoint("prefill", a.host, prefill_relay, "prefill"),
            endpoint("decode", a.host, sidecar, "decode"),
        ]
    },
)
plugins = [
    {
        "type": "file-discovery",
        "parameters": {"path": "/opt/llmd/endpoints.json", "watchFile": False},
    },
    {"type": "always-disagg-pd-decider"},
    {
        "type": "disagg-profile-handler",
        "parameters": {"deciders": {"prefill": "always-disagg-pd-decider"}},
    },
    {"type": "random-picker"},
]
for role in ("prefill", "decode"):
    plugins.append(
        {
            "name": role + "-only",
            "type": "label-selector-filter",
            "parameters": {
                "matchExpressions": [{"key": "llm-d.ai/role", "operator": "In", "values": [role]}]
            },
        }
    )
save(
    "epp.json",
    {
        "apiVersion": "llm-d.ai/v1",
        "kind": "EndpointPickerConfig",
        "plugins": plugins,
        "schedulingProfiles": [
            {
                "name": r,
                "plugins": [{"pluginRef": r + "-only"}, {"pluginRef": "random-picker"}],
            }
            for r in ("prefill", "decode")
        ],
        "dataLayer": {"discovery": {"endpoints": {"pluginRef": "file-discovery"}}},
    },
)

remove = [
    "x-llm-d-prefiller-host-port",
    "x-prefiller-host-port",
    "x-gateway-destination-endpoint",
    "x-llm-d-epp-profile",
    "x-llm-d-encoder-hosts-ports",
]
management = [
    route({"path": p}, "decode_worker", bypass=True)
    for p in (
        "/health",
        "/model_info",
        "/server_info",
        "/v1/models",
        "/v1/messages/count_tokens",
    )
]
model_routes = [
    route({"path": p}, "sidecar")
    for p in (
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/responses",
        "/v1/messages",
    )
]
filters = [
    {
        "name": "envoy.filters.http.header_mutation",
        "typed_config": typed(
            "envoy.extensions.filters.http.header_mutation.v3.HeaderMutation",
            mutations={"request_mutations": [{"remove": h} for h in remove]},
        ),
    },
    {
        "name": "envoy.filters.http.ext_proc",
        "typed_config": typed(
            "envoy.extensions.filters.http.ext_proc.v3.ExternalProcessor",
            grpc_service={"envoy_grpc": {"cluster_name": "epp", "authority": f"localhost:{epp}"}},
            processing_mode={
                "request_header_mode": "SEND",
                "response_header_mode": "SEND",
                "request_body_mode": "FULL_DUPLEX_STREAMED",
                "response_body_mode": "FULL_DUPLEX_STREAMED",
                "request_trailer_mode": "SEND",
                "response_trailer_mode": "SEND",
            },
            failure_mode_allow=False,
            message_timeout="30s",
        ),
    },
    {
        "name": "envoy.filters.http.router",
        "typed_config": typed("envoy.extensions.filters.http.router.v3.Router"),
    },
]
manager = typed(
    "envoy.extensions.filters.network.http_connection_manager.v3.HttpConnectionManager",
    stat_prefix="llmd",
    stream_idle_timeout="1800s",
    route_config={
        "name": "llmd",
        "virtual_hosts": [{"name": "inference", "domains": ["*"], "routes": management + model_routes}],
    },
    http_filters=filters,
)


def http_listener(name, host, port, configuration):
    return listener(
        name,
        host,
        port,
        [
            {
                "name": "envoy.filters.network.http_connection_manager",
                "typed_config": configuration,
            }
        ],
    )


def worker_listener(name, host, port):
    # Keep the two HTTP pools independent. The sidecar can keep its connection
    # to Envoy open while Envoy recycles idle connections to the worker.
    configuration = typed(
        "envoy.extensions.filters.network.http_connection_manager.v3.HttpConnectionManager",
        stat_prefix=name,
        stream_idle_timeout="1800s",
        common_http_protocol_options={"idle_timeout": "120s"},
        route_config={
            "name": name,
            "virtual_hosts": [
                {
                    "name": name,
                    "domains": ["*"],
                    "routes": [route({"prefix": "/"}, name)],
                }
            ],
        },
        http_filters=[filters[-1]],
    )
    return http_listener(name, host, port, configuration)


save(
    "envoy.json",
    {
        "static_resources": {
            "listeners": [
                http_listener("frontend", a.host, a.port, manager),
                worker_listener("prefill_worker", a.host, prefill_relay),
                worker_listener("decode_worker", "127.0.0.1", relay),
            ],
            "clusters": [
                cluster("epp", "127.0.0.1", epp, grpc=True),
                cluster("sidecar", a.host, sidecar),
                cluster("prefill_worker", P.hostname, P.port, worker=True),
                cluster("decode_worker", D.hostname, D.port, worker=True),
            ],
        }
    },
)
save(
    "compose.json",
    {
        "services": {
            "epp": service(
                EPP,
                [
                    "--secure-serving=false",
                    "--pool-name=glm53",
                    "--config-file=/opt/llmd/epp.json",
                    f"--grpc-port={epp}",
                    f"--grpc-health-port={epp_health}",
                    f"--metrics-port={epp_metrics}",
                    "--grpc-max-recv-msg-size=32MiB",
                    "--grpc-max-send-msg-size=32MiB",
                ],
                volumes=[
                    "./epp.json:/opt/llmd/epp.json:ro",
                    "./endpoints.json:/opt/llmd/endpoints.json:ro",
                ],
            ),
            "sidecar": service(
                SIDECAR,
                [
                    "--secure-serving=false",
                    "--kv-connector=sglang",
                    f"--port={sidecar}",
                    f"--model-server-port={relay}",
                    "--prefill-max-retries=0",
                ],
                environment={"SGLANG_BOOTSTRAP_PORT": str(a.bootstrap_port)},
            ),
            "envoy": service(
                ENVOY,
                ["-c", "/etc/envoy/envoy.json", "--disable-hot-restart"],
                volumes=["./envoy.json:/etc/envoy/envoy.json:ro"],
            ),
        }
    },
)
