import unittest
from experiments.enterprise_agent_sandbox_firecracker_kata_gvisor_e2b_microvm_sizer.run import run_model


class TestEnterpriseAgentSandboxMicroVmSizer(unittest.TestCase):
    def test_cow_microvm_density_and_tco(self) -> None:
        res = run_model()
        self.assertAlmostEqual(res["snapshot_and_density"]["spawn_speedup_x"], 25.5, places=1)
        self.assertEqual(res["snapshot_and_density"]["dirty_delta_ram_mb_per_vm"], 280)
        self.assertEqual(res["fleet_and_tco"]["unshared_cpu_nodes"], 160)
        self.assertEqual(res["fleet_and_tco"]["recommended_cpu_nodes"], 24)
        self.assertEqual(res["fleet_and_tco"]["savings_vs_cloud_usd"], 4_752_000.0)


if __name__ == "__main__":
    unittest.main()
