"""Exercise the development-panel runner against synthetic loopback services, never a model."""

from contextlib import contextmanager, redirect_stdout, redirect_stderr
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
from threading import Thread
import tempfile
import time
import unittest
from unittest.mock import patch

from pilot import run_panel
from pilot.families import TOOLS, make_cases, reference, task_tools
from pilot.paired_panel import summarize as reduce_pairs
from pilot.prepare import DECODE_SEEDS

MODEL = "test/mini-frozen-ep2"
CASES = {case.prompt: case for case in make_cases("dev")}


def message(calls=None, content=None, finish="stop"):
    body = {"role": "assistant", "content": content}
    if calls:
        body["tool_calls"] = [{"id": f"call-{i}", "type": "function",
                               "function": {"name": name, "arguments": arguments}}
                              for i, (name, arguments) in enumerate(calls, 1)]
        finish = "tool_calls"
    return {"model": MODEL, "choices": [{"index": 0, "finish_reason": finish, "message": body}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7}}


@contextmanager
def server(mode="oracle", *, listed=MODEL, delay=0.0):
    traffic = []

    class Endpoint(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_json(self, payload, status=200):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                # The client abandons the socket on its own deadline; that is the timeout under test.
                pass

        def do_GET(self):
            traffic.append(("GET", self.path, None))
            self.send_json({"data": [{"id": listed}]})

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            traffic.append(("POST", self.path, request))
            if delay:
                time.sleep(delay)
            case = CASES[request["messages"][0]["content"]]
            answer, planned = reference(case)
            made = sum(len(m.get("tool_calls") or []) for m in request["messages"] if m["role"] == "assistant")
            if mode == "wrong_model":
                payload = message(content="{}")
                payload["model"] = "other/model"
                self.send_json(payload)
            elif mode == "error":
                self.send_json({"error": "boom"}, status=500)
            elif mode == "loop":
                plan = planned or [{"name": "catalog_lookup", "arguments": {"catalog": "current", "item": "x"}}]
                call = plan[0]
                self.send_json(message([(call["name"], json.dumps(call["arguments"]))]))
            elif mode == "bad_arguments":
                self.send_json(message([("catalog_lookup", "not-a-json-object")]))
            elif mode == "invalid_call":
                self.send_json(message([("catalog_lookup", json.dumps({"catalog": "current", "item": "x"}))]))
            elif mode == "mismatch":
                # Schema-valid arguments that can never match the case: the replay phase cannot advance.
                name = task_tools(case)[0]["function"]["name"]
                self.send_json(message([(name, json.dumps({key: "mismatch" for key in TOOLS[name][1]}))]))
            elif made < len(planned):
                self.send_json(message([(planned[made]["name"], json.dumps(planned[made]["arguments"]))]))
            else:
                self.send_json(message(content=json.dumps(answer)))

    with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as http:
        thread = Thread(target=http.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{http.server_port}/v1", traffic
        finally:
            http.shutdown()
            thread.join(timeout=1)


def case_of(family):
    return next(case for case in sorted(make_cases("dev"), key=lambda c: c.id) if case.family == family)


class PanelRunnerTests(unittest.TestCase):
    def test_tool_free_case_succeeds_in_one_turn(self):
        case = case_of("combined-remainders")
        with server() as (endpoint, traffic):
            record = run_panel.episode(case, run_panel.connect_target(endpoint), MODEL, 37, 30.0, 6)
        self.assertEqual(record["outcome"], "success")
        self.assertTrue(record["answer_correct"] and record["final_state_correct"])
        self.assertEqual((record["turns"], record["calls"], record["redundant_calls"]), (1, 0, 0))
        self.assertEqual(record["prompt_tokens"], 11)
        sent = traffic[-1][2]
        self.assertEqual((sent["model"], sent["temperature"], sent["seed"], sent["stream"]), (MODEL, 0, 37, False))
        self.assertEqual(sent["tools"], [])

    def test_tool_case_runs_the_declared_sequence_and_grades_final_state(self):
        case = case_of("reservation-recovery")
        with server() as (endpoint, traffic):
            record = run_panel.episode(case, run_panel.connect_target(endpoint), MODEL, 107, 30.0, 6)
        self.assertEqual(record["outcome"], "success")
        self.assertEqual(record["calls"], 3)
        self.assertEqual(record["schema_valid_calls"], 3)
        self.assertEqual(record["transition_errors"], 0)
        self.assertEqual(len(traffic[-1][2]["messages"]), 7)  # user, 3 x (assistant, tool)
        self.assertEqual(len(traffic[-1][2]["tools"]), 2)

    def test_wrong_model_id_refused_before_any_episode(self):
        with server(listed="Prime") as (endpoint, traffic):
            with self.assertRaisesRegex(ValueError, "not uniquely advertised"):
                run_panel.advertised(run_panel.connect_target(endpoint), MODEL, time.monotonic() + 5)
        self.assertEqual([entry[1] for entry in traffic], ["/v1/models"])

    def test_completion_reporting_another_model_aborts(self):
        case = case_of("combined-remainders")
        with server(mode="wrong_model") as (endpoint, _):
            with self.assertRaisesRegex(ValueError, "different model ID"):
                run_panel.episode(case, run_panel.connect_target(endpoint), MODEL, 37, 30.0, 6)

    def test_repeating_the_wrong_phase_is_a_budget_exhausted_failure(self):
        case = case_of("reservation-recovery")
        with server(mode="loop") as (endpoint, _):
            record = run_panel.episode(case, run_panel.connect_target(endpoint), MODEL, 37, 30.0, 2)
        self.assertEqual(record["outcome"], "failure")
        self.assertTrue(record["budget_exhausted"])
        self.assertFalse(record["timed_out"])
        self.assertGreaterEqual(record["transition_errors"], 1)

    def test_identical_repeated_call_is_recorded_as_redundant(self):
        # Schema-valid but never matching: the phase cannot advance, so a second identical call is redundant.
        case = case_of("reservation-recovery")
        with server(mode="mismatch") as (endpoint, _):
            record = run_panel.episode(case, run_panel.connect_target(endpoint), MODEL, 37, 30.0, 2)
        self.assertEqual(record["outcome"], "failure")
        self.assertEqual(record["calls"], 2)
        self.assertEqual(record["schema_valid_calls"], 2)
        self.assertEqual(record["transition_errors"], 2)
        self.assertEqual(record["redundant_calls"], 1)

    def test_malformed_arguments_are_a_recorded_protocol_error(self):
        case = case_of("reservation-recovery")
        with server(mode="bad_arguments") as (endpoint, _):
            record = run_panel.episode(case, run_panel.connect_target(endpoint), MODEL, 37, 30.0, 6)
        self.assertEqual(record["outcome"], "failure")
        self.assertIsNotNone(record["protocol_error"])
        self.assertIn("Expecting value", record["protocol_error"])

    def test_call_outside_the_declared_tools_is_graded_not_a_protocol_error(self):
        case = case_of("budgeted-kit")  # declares no tools
        with server(mode="invalid_call") as (endpoint, _):
            record = run_panel.episode(case, run_panel.connect_target(endpoint), MODEL, 37, 30.0, 1)
        self.assertEqual(record["outcome"], "failure")
        self.assertIsNone(record["protocol_error"])
        self.assertEqual((record["calls"], record["schema_valid_calls"]), (1, 0))

    def test_deadline_produces_a_true_timeout(self):
        case = case_of("combined-remainders")
        with server(delay=0.6) as (endpoint, _):
            record = run_panel.episode(case, run_panel.connect_target(endpoint), MODEL, 37, 0.2, 6)
        self.assertEqual(record["outcome"], "timeout")
        self.assertTrue(record["timed_out"])
        self.assertFalse(record["budget_exhausted"])


class CommandLineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.episodes = self.root / "episodes.jsonl"
        self.rows = self.root / "rows.json"

    def run_cli(self, endpoint, *extra, limit="2"):
        argv = ["run_panel", "--endpoint", endpoint, "--model", MODEL, "--arm", "stock",
                "--seed", str(DECODE_SEEDS[0]), "--episodes", str(self.episodes), "--rows", str(self.rows),
                "--limit", limit, *extra]
        with patch("sys.argv", argv), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return run_panel.main()

    def test_partial_panel_writes_graded_episodes_and_reducer_rows(self):
        with server() as (endpoint, _):
            self.assertEqual(self.run_cli(endpoint, "--partial-ack"), 0)
        records = [json.loads(line) for line in self.episodes.read_text().splitlines()]
        rows = json.loads(self.rows.read_text())
        self.assertEqual(len(records), 2)
        self.assertEqual({r["arm"] for r in records}, {"stock"})
        self.assertEqual({r["outcome"] for r in records}, {"success"})
        self.assertEqual(rows, [{"case_id": r["case_id"], "decode_seed": 37,
                                 "arm": "stock", "outcome": "success"} for r in records])
        self.assertGreater(records[0]["prompt_tokens"], 0)

    def test_partial_panel_without_ack_refused(self):
        with server() as (endpoint, _):
            with self.assertRaises(SystemExit) as exit_result:
                self.run_cli(endpoint)
        self.assertEqual(exit_result.exception.code, 2)
        self.assertFalse(self.episodes.exists())

    def test_existing_output_and_unlisted_seed_refused(self):
        self.episodes.write_text("keep me\n")
        with server() as (endpoint, _):
            with self.assertRaises(SystemExit):
                self.run_cli(endpoint, "--partial-ack")
        self.assertEqual(self.episodes.read_text(), "keep me\n")
        argv = ["run_panel", "--endpoint", "http://127.0.0.1:1/v1", "--model", MODEL, "--arm", "stock",
                "--seed", "999", "--episodes", str(self.rows), "--rows", str(self.rows)]
        with patch("sys.argv", argv), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                run_panel.main()

    def test_server_error_aborts_without_writing_a_score(self):
        with server(mode="error") as (endpoint, _):
            with self.assertRaises(SystemExit) as exit_result:
                self.run_cli(endpoint, "--partial-ack")
        self.assertEqual(exit_result.exception.code, 1)
        self.assertFalse(self.episodes.exists())
        self.assertFalse(self.rows.exists())

    def test_non_loopback_endpoint_refused(self):
        argv = ["run_panel", "--endpoint", "https://example.invalid/v1", "--model", MODEL, "--arm", "stock",
                "--seed", str(DECODE_SEEDS[0]), "--episodes", str(self.episodes), "--rows", str(self.rows)]
        with patch("sys.argv", argv), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                run_panel.main()


class ReducerCompatibilityTests(unittest.TestCase):
    def test_partial_panel_cannot_score(self):
        families = {case.id: case.family for case in make_cases("dev")}
        rows = [{"case_id": case, "decode_seed": DECODE_SEEDS[0], "arm": arm, "outcome": "success"}
                for case, arm in ((case_of("combined-remainders").id, "stock"),
                                  (case_of("combined-remainders").id, "challenger"))]
        with self.assertRaisesRegex(ValueError, "Incomplete paired panel"):
            reduce_pairs(families, (DECODE_SEEDS[0],), rows)


if __name__ == "__main__":
    unittest.main()
