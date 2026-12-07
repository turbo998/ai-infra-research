import unittest
from experiments.enterprise_agent_sandbox_e2b_aca_vs_firecracker_microvm_snapshot_sizer.run import (
    evaluate_enterprise_agent_sandbox_sizer,
)


class TestEnterpriseAgentSandboxSizer(unittest.TestCase):
    def test_enterprise_agent_sandbox_metrics(self) -> None:
        res = evaluate_enterprise_agent_sandbox_sizer()
        self.assertEqual(res["guide_id"], 872)
        base = res["baseline_cold_vm_and_stalled_gpu_wait"]
        tgt = res["target_firecracker_cow_snapshot_plus_kv_offload"]
        self.assertEqual(base["stalled_llm_h200_gpus_during_boot"], 48)
        self.assertEqual(tgt["active_llm_h200_gpus"], 16)
        self.assertEqual(tgt["uffd_snapshot_restore_latency_ms"], 120.0)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 2.31, places=2)


if __name__ == "__main__":
    unittest.main()
