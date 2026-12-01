import unittest

from experiment_suite import build_suite


class ExperimentSuiteTests(unittest.TestCase):
    def test_final_matrix_counts_and_normalized_loads(self):
        common = dict(
            num_requests=1000, source="sharegpt", dataset="ShareGPT.json",
            engine="minitorch", model_name="gpt2", backend="cuda",
            attention="cuda", ttft_slo=2.0, tpot_slo=0.1,
        )
        matrices = build_suite(
            "all", capacity_rps=4.0, sarathi_budget=64,
            budget_sweep=(16, 32, 64, 128), slo_multipliers=(1.5, 2, 3),
            base_ttft_slo=1.0, base_tpot_slo=0.05, common=common,
        )
        self.assertEqual(72, len(matrices["main"]))  # one of the two models
        self.assertEqual(24, len(matrices["bursty"]))
        self.assertEqual(16, len(matrices["budget"]))
        self.assertEqual(72, len(matrices["slo-tightness"]))
        self.assertEqual(24, len(matrices["adaptive-ablation"]))
        self.assertEqual(
            {0.25, 0.5, 0.75, 0.9, 1.0, 1.1},
            {config.arrival_rate / config.capacity_rps for config in matrices["main"]},
        )
        self.assertTrue(all(config.seed in {0, 1, 2} for config in matrices["main"]))

    def test_poster_matrix_keeps_systems_and_seeds(self):
        common = dict(
            num_requests=10, source="sharegpt", dataset="ShareGPT.json",
            engine="minitorch", model_name="gpt2", backend="cuda",
            attention="cuda", ttft_slo=2.0, tpot_slo=0.1,
            slo_tpot_target="token",
        )
        matrices = build_suite(
            "main", capacity_rps=4.0, sarathi_budget=64,
            budget_sweep=(16, 32, 64), slo_multipliers=(1.5, 2, 3),
            base_ttft_slo=1.0, base_tpot_slo=0.05, common=common,
            main_loads=(0.75, 1.0, 1.1), reported_seeds=(0, 1, 2),
        )
        configs = matrices["main"]
        self.assertEqual(36, len(configs))
        self.assertEqual({"static", "orca", "sarathi", "slo"},
                         {config.scheduler for config in configs})
        self.assertEqual({0, 1, 2}, {config.seed for config in configs})
        self.assertEqual({0.75, 1.0, 1.1},
                         {config.arrival_rate / config.capacity_rps for config in configs})
        self.assertTrue(all(config.slo_tpot_target == "token" for config in configs))


if __name__ == "__main__":
    unittest.main()
