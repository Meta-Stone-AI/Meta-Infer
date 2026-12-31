"""Check real engine imports and command syntax without starting a worker."""

import argparse
import importlib
import sys


def main():
    module, *arguments = sys.argv[1:]
    engine = importlib.import_module(module)
    if module == "sglang_router.launch_router":
        engine.parse_router_args(arguments)
    else:
        from sglang.srt.server_args import ServerArgs

        parser = argparse.ArgumentParser(allow_abbrev=False)
        ServerArgs.add_cli_args(parser)
        parser.parse_args(arguments)
    print(f"PASS: {engine.__file__} imported and accepted the arguments")


if __name__ == "__main__":
    main()
