import unittest
from experiments.enterprise_agent_firecracker_sandbox_browser_pool_966.run import evaluate_agent_firecracker_sandbox_966


class TestEnterpriseAgentFirecrackerSandbox966(unittest.TestCase):
    def test_firecracker_cow_startup_and_tco(self) -> None:
        res = evaluate_agent_firecracker_sandbox_966()
        self.assertEqual(res["guide_id"], 966)
        self.assertEqual(res["h5_id"], 581)
        target = res["target_firecracker_cow_cdp_pool"]
        self.assertEqual(target["snapshot_wakeup_ms"], 125)
        self.assertAlmostEqual(target["ram_reduction_pct"], 68.3, places=1)
        self.assertAlmostEqual(target["savings_usd_m"], 1.56, places=2)


if __name__ == "__main__":
    unittest.main()
