"""Exercise the endpoint preflight against a synthetic loopback service, not a model."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread
import unittest

from pilot.probe_stock_endpoint import KEY, MODEL, TOOL_NAME, VALUE, connect_target, probe


def reply(message, finish_reason, *, model=MODEL):
    return {"model": model, "choices": [{"finish_reason": finish_reason, "message": {"role": "assistant", **message}}]}


@contextmanager
def server(*, listed=MODEL, responded=MODEL, args=None, redirect=False, answer=VALUE):
    traffic = []

    class Endpoint(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_json(self, payload):
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            traffic.append((self.path, None))
            if redirect:
                self.send_response(302)
                self.send_header("Location", "/unsafe-destination")
                self.end_headers()
            else:
                self.send_json({"data": [{"id": listed}]})

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            traffic.append((self.path, request))
            if len(request["messages"]) == 1:
                call = {"type": "function", "id": "sample-call", "function": {"name": TOOL_NAME,
                        "arguments": json.dumps({"key": KEY}) if args is None else args}}
                self.send_json(reply({"tool_calls": [call], "content": None}, "tool_calls", model=responded))
            else:
                observation = request["messages"][-1]
                if observation.get("tool_call_id") != "sample-call" or json.loads(observation["content"]) != {"value": VALUE}:
                    self.send_json(reply({"content": "incorrect observation"}, "stop"))
                else:
                    self.send_json(reply({"content": answer}, "stop"))

    with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as http:
        thread = Thread(target=http.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{http.server_port}/v1", traffic
        finally:
            http.shutdown()
            thread.join(timeout=1)


class EndpointTests(unittest.TestCase):
    def test_real_http_loopback_fixture(self):
        with server() as (endpoint, traffic):
            receipt = probe(endpoint, timeout=5)
        self.assertEqual([path for path, _ in traffic], ["/v1/models", "/v1/chat/completions", "/v1/chat/completions"])
        self.assertTrue(receipt["accepted_tool_result"])
        self.assertFalse(receipt["release_lineage_verified_by_probe"])
        self.assertEqual(traffic[-1][1]["messages"][-1]["tool_call_id"], "sample-call")

    def test_refuses_wrong_inventory_and_redirect_before_any_completion(self):
        for kwargs, error in (({"listed": "Prime"}, "not uniquely advertised"), ({"redirect": True}, "302")):
            with self.subTest(kwargs=kwargs), server(**kwargs) as (endpoint, traffic):
                with self.assertRaisesRegex(ValueError, error):
                    probe(endpoint, timeout=5)
                self.assertEqual(traffic, [("/v1/models", None)])

    def test_refuses_wrong_completion_model_and_duplicate_tool_arguments(self):
        for kwargs, error in (({"responded": "Prime"}, "different model"),
                              ({"args": f'{{"key":"wrong","key":"{KEY}"}}'}, "Duplicate JSON key")):
            with self.subTest(kwargs=kwargs), server(**kwargs) as (endpoint, traffic):
                with self.assertRaisesRegex(ValueError, error):
                    probe(endpoint, timeout=5)
                self.assertEqual(len(traffic), 2)

    def test_refuses_answer_not_supported_by_tool_result(self):
        with server(answer="wrong") as (endpoint, _):
            with self.assertRaisesRegex(ValueError, "did not return the tool result"):
                probe(endpoint, timeout=5)

    def test_endpoint_does_not_resolve_hosts_or_accept_proxies_or_auth(self):
        for endpoint in ("http://localhost:8000/v1", "https://somewhere.invalid/v1", "http://user@127.0.0.1:8000/v1",
                         "http://127.0.0.1:8000/v1?url=example.com", "http://127.0.0.1:0/v1"):
            with self.subTest(endpoint=endpoint), self.assertRaisesRegex(ValueError, "literal loopback"):
                connect_target(endpoint)
        self.assertEqual(connect_target("http://[::1]:8000/v1"), ("::1", 8000))


if __name__ == "__main__":
    unittest.main()
