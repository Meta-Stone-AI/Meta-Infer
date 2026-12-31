"""Router and worker endpoint contracts for the complete image."""

import unittest

from metainfer.plan import parser, resolve
from metainfer.native_router import BINARY


def router(model, *extra):
    return resolve(
        parser().parse_args(
            [
                "--model",
                model,
                "--role",
                "router",
                "--dry-run",
                "--prefill-host",
                "192.0.2.10",
                "--decode-host",
                "192.0.2.12",
                *extra,
            ]
        )
    )


class RouterTest(unittest.TestCase):
    def test_two_and_three_host_topologies(self):
        for model, model_id, p, d, entry in [
            ("step5", "step5", 29821, 29822, 29800),
            ("glm53", "/weights", 30114, 30117, 30452),
        ]:
            with self.subTest(model=model):
                plan = router(model, "--model-path", "/weights")
                self.assertEqual(plan["gpus_per_container"], 0)
                argv = plan["argv"]
                self.assertEqual(argv[:4], [BINARY, "--model-id", model_id, "--no-tokenizer"])
                i = argv.index("--worker-urls") + 1
                self.assertEqual(argv[i : i + 2], [f"http://192.0.2.10:{p}", f"http://192.0.2.12:{d}"])
                self.assertEqual(argv[argv.index("--port") + 1], str(entry))

    def test_reject_worker_options(self):
        for model in ("glm53", "step5"):
            for extra in [
                ("--rank", "0"),
                ("--ib", "ib0"),
                ("--trust-remote-code",),
                ("--decode-host", "192.0.2.10"),
            ]:
                with self.subTest(model=model, extra=extra), self.assertRaises(ValueError):
                    router(model, *extra)
