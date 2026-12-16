"""Exercise timing-sensitive stream delivery over a real loopback socket."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import unittest

import engines


class StreamingDeliveryTests(unittest.TestCase):
    def test_flushed_short_frame_reaches_client_before_server_continues(self):
        received = threading.Event()
        delivered_before_finish = []

        class Lines(list):
            def append(self, line):
                super().append(line)
                if '"content": "first"' in line:
                    received.set()

        class Log(dict):
            def __setitem__(self, key, value):
                super().__setitem__(key, Lines() if key == 'sse_lines' else value)

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get('Content-Length', 0)))
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Connection', 'close')
                self.end_headers()
                first = {'choices': [{'delta': {'content': 'first'}}]}
                frame = ('data: ' + json.dumps(first) + '\n\n').encode()
                assert len(frame) < 512
                self.wfile.write(frame)
                self.wfile.flush()
                # No fragile elapsed-time threshold: the server waits for the
                # actual client parser to consume this frame before finishing.
                delivered_before_finish.append(received.wait(3))
                last = {'choices': [{'delta': {}, 'finish_reason': 'stop'}],
                        'usage': {'prompt_tokens': 2, 'completion_tokens': 1}}
                self.wfile.write(('data: ' + json.dumps(last) + '\n\ndata: [DONE]\n\n').encode())
                self.wfile.flush()
                self.close_connection = True

        with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                result = engines._run_streaming(
                    f'http://127.0.0.1:{server.server_port}/v1/chat/completions', {}, 5, Log())
            finally:
                server.shutdown()
                thread.join(timeout=5)
        self.assertEqual([True], delivered_before_finish)
        self.assertEqual('first', result['output_text'])
        self.assertEqual('stop', result['finish_reason'])
        self.assertTrue(result['usage_present'])


class DecodeYardstickTests(unittest.TestCase):
    """Both decode rates are recorded for every engine: the client's stream window and the
    engine's own `timings.predicted_per_second`; decode_tps prefers the second."""

    def _run(self, final_extra):
        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get('Content-Length', 0)))
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Connection', 'close')
                self.end_headers()
                for piece in ('a', 'b', 'c'):
                    frame = {'choices': [{'delta': {'content': piece}}]}
                    self.wfile.write(('data: ' + json.dumps(frame) + '\n\n').encode())
                    self.wfile.flush()
                    threading.Event().wait(0.02)
                last = {'choices': [{'delta': {}, 'finish_reason': 'length'}],
                        'usage': {'prompt_tokens': 2, 'completion_tokens': 3}}
                last.update(final_extra)
                self.wfile.write(('data: ' + json.dumps(last) + '\n\ndata: [DONE]\n\n').encode())
                self.wfile.flush()
                self.close_connection = True

        with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                return engines._run_streaming(
                    f'http://127.0.0.1:{server.server_port}/v1/chat/completions', {}, 5)
            finally:
                server.shutdown()
                thread.join(timeout=5)

    def test_server_timer_and_stream_window_are_both_recorded(self):
        result = self._run({'timings': {'predicted_n': 3, 'predicted_ms': 40.0, 'predicted_per_second': 50.0}})
        self.assertEqual(50.0, result['server_decode_tps'])
        self.assertGreater(result['stream_decode_tps'], 0.0)
        self.assertNotEqual(result['stream_decode_tps'], result['server_decode_tps'])
        self.assertEqual(50.0, result['decode_tps'])
        self.assertEqual('server', result['decode_timing_source'])

    def test_without_timings_decode_is_the_stream_window(self):
        result = self._run({})
        self.assertEqual(0.0, result['server_decode_tps'])
        self.assertGreater(result['stream_decode_tps'], 0.0)
        self.assertEqual(result['stream_decode_tps'], result['decode_tps'])
        self.assertEqual('stream_window', result['decode_timing_source'])

    def test_parallel_cells_average_both_rates(self):
        ok = [{'decode_tps': 10.0, 'stream_decode_tps': 8.0, 'server_decode_tps': 10.0, 'completion_tokens': 3,
               't_first_abs': 1.0, 't_last_abs': 2.0, 't_start_abs': 0.5, 't_end_abs': 2.1},
              {'decode_tps': 20.0, 'stream_decode_tps': 16.0, 'server_decode_tps': 20.0, 'completion_tokens': 3,
               't_first_abs': 1.0, 't_last_abs': 2.0, 't_start_abs': 0.5, 't_end_abs': 2.1}]
        agg = engines._aggregate_parallel(ok)
        self.assertEqual(12.0, agg['stream_decode_tps'])
        self.assertEqual(15.0, agg['server_decode_tps'])


if __name__ == '__main__':
    unittest.main()
