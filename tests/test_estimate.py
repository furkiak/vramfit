import unittest

from vramfit.cli import main, max_context
from vramfit.models import CATALOG, estimate, find


class EstimateTests(unittest.TestCase):
    def test_llama_8b_q4_weights_match_published_gguf_size(self):
        # The Q4_K_M GGUF of Llama 3.1 8B is about 4.9 GB (4.58 GiB).
        w = find("llama3.1:8b").weights_gib("Q4_K_M")
        self.assertAlmostEqual(w, 4.53, delta=0.25)

    def test_llama_8b_kv_cache_at_8k(self):
        # 2 * 32 layers * 8 heads * 128 * 8192 * 2 bytes = 1 GiB
        self.assertAlmostEqual(find("llama3.1:8b").kv_cache_gib(8192), 1.0, places=3)

    def test_verdicts(self):
        m = find("llama3.1:8b")
        self.assertEqual(estimate(m, "Q4_K_M", 8192, 12, 32).verdict, "gpu")
        self.assertEqual(estimate(m, "Q4_K_M", 8192, 4, 32).verdict, "partial")
        self.assertEqual(estimate(m, "Q4_K_M", 8192, 0, 32).verdict, "cpu")
        self.assertEqual(estimate(find("llama3.3:70b"), "F16", 8192, 8, 16).verdict, "no")

    def test_context_is_capped_at_model_maximum(self):
        e = estimate(find("gemma2:9b"), "Q4_K_M", 131072, 24, 32)
        self.assertEqual(e.ctx, 8192)

    def test_max_context(self):
        m = find("llama3.1:8b")
        self.assertEqual(max_context(m, "F16", 8), 0)
        ctx = max_context(m, "Q4_K_M", 12)
        self.assertGreater(ctx, 32768)
        self.assertEqual(estimate(m, "Q4_K_M", ctx, 12, 0).verdict, "gpu")

    def test_find(self):
        self.assertIsNotNone(find("Llama3.1:8B"))
        self.assertIsNotNone(find("mixtral"))
        self.assertIsNone(find("qwen3"))  # ambiguous
        self.assertTrue(all(m.layers > 0 for m in CATALOG))

    def test_cli_runs(self):
        self.assertEqual(main(["--vram", "8", "--ram", "16", "--json"]), 0)
        self.assertEqual(main(["llama3.1:8b", "--vram", "8", "--ram", "16"]), 0)
        self.assertEqual(main(["nope", "--vram", "8"]), 2)


if __name__ == "__main__":
    unittest.main()
