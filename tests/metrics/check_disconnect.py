"""Run the first-scrape shutdown regression under both loop policies."""

import asyncio
import unittest

import uvloop

from check_prometheus import TestPrometheusExposition

if __name__ == "__main__":
    passed = True
    for policy in (asyncio.DefaultEventLoopPolicy, uvloop.EventLoopPolicy):
        asyncio.set_event_loop_policy(policy())
        print(policy, flush=True)
        suite = unittest.TestSuite(
            TestPrometheusExposition("test_first_scrape_disconnect_during_shutdown") for _ in range(3)
        )
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        passed &= result.wasSuccessful() and result.testsRun == 3 and not result.skipped
    raise SystemExit(0 if passed else 1)
