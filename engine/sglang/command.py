"""Engine-specific command construction. No inference framework imports."""

from metainfer.env import getenv


def sglang(model, role, options, roles):
    if model == "glm54-nvfp4" and role == "router":
        from models.glm54.plan import router_command

        return router_command(options)
    module = "sglang_router.launch_router" if role == "router" else "sglang.launch_server"
    argv = ["/opt/sglang/bin/python3", "-u", "-m", module]
    for name, values in options.items():
        argv.extend([name, *values])
    if role != "router":
        return argv
    if model == "hy4":
        key = "METAINFER_HY4_ROUTER"
        backend = getenv(key, source=roles.get("router", {}).get("env", {}))
        if backend is None:
            backend = getenv(key)
        if backend != "sgl-router":
            return argv
    from metainfer.native_router import command

    served = roles["decode"]["options"].get("--served-model-name", options["--model-path"])
    return command(options, served[0])


def sglang_check(argv):
    if argv[0] in {"/opt/sglang/bin/sgl-router", "/runtimes/glm54-nvfp4/bin/sgl-router"}:
        from metainfer.native_router import check

        check(argv)
        return None
    return [argv[0], "-u", "-m", "metainfer.check", *argv[3:]]
