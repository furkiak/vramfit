import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from vramfit import ollama
from vramfit.cli import main

TAGS = {"models": [
    {"name": "llama3.1:8b", "size": 4920753328,
     "details": {"parameter_size": "8.0B", "quantization_level": "Q4_K_M"}},
    {"name": "custom-model:latest", "size": 2019393189,
     "details": {"parameter_size": "3.2B", "quantization_level": "Q4_K_M"}},
    {"name": "nomic-embed-text:latest", "size": 274302450,
     "details": {"parameter_size": "137M", "quantization_level": "F16"}},
]}

SHOW = {
    "llama3.1:8b": {"model_info": {
        "general.architecture": "llama", "llama.block_count": 32, "llama.attention.head_count": 32,
        "llama.attention.head_count_kv": 8, "llama.embedding_length": 4096, "llama.context_length": 131072}},
    "custom-model:latest": {"model_info": {
        "general.architecture": "llama", "llama.block_count": 28, "llama.attention.head_count": 24,
        "llama.attention.head_count_kv": 8, "llama.attention.key_length": 128, "llama.context_length": 131072}},
    "nomic-embed-text:latest": {"model_info": {"general.architecture": "nomic-bert"}},
}


class FakeOllama(BaseHTTPRequestHandler):
    def _send(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(TAGS)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self._send(SHOW[body["model"]])

    def log_message(self, *args):
        pass


class OllamaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), FakeOllama)
        cls.host = f"127.0.0.1:{cls.server.server_port}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def test_reads_installed_models(self):
        models = {m.name: m for m in ollama.installed(self.host)}
        self.assertEqual(set(models), {"llama3.1:8b", "custom-model:latest"})  # embedding model skipped
        m = models["custom-model:latest"]
        self.assertEqual((m.layers, m.kv_heads, m.head_dim), (28, 8, 128))
        self.assertAlmostEqual(m.weights_gib("Q4_K_M"), 2019393189 / 1024 ** 3)
        self.assertEqual(models["llama3.1:8b"].head_dim, 128)  # from embedding_length / head_count

    def test_cli(self):
        self.assertEqual(main(["--ollama", "--host", self.host, "--vram", "8", "--ram", "16"]), 0)

    def test_unreachable(self):
        with self.assertRaises(OSError):
            ollama.installed("127.0.0.1:1")
        self.assertEqual(main(["--ollama", "--host", "127.0.0.1:1"]), 2)


if __name__ == "__main__":
    unittest.main()
