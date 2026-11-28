from __future__ import annotations

import json
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from SRT_H.dagger.envs import exists
from SRT_H.dagger.session import FlowDAgger

UI_HTML_PATH = Path(__file__).with_name('ui.html')


class _QuietHTTPServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


def _json_routes(session: FlowDAgger):
    def rollout(b):
        traj = session.rollout(use_steering = bool(b.get('use_steering', False)), seed = b.get('seed'))
        return {'trajectory': traj.to_dict()}

    def oracle(b):
        acts = session.oracle_chunk(int(b['traj_id']), int(b['chunk_idx']))
        return {'oracle_actions': acts.tolist()}

    def preview(b):
        return session.preview(
            int(b['traj_id']),
            int(b['chunk_idx']),
            np.asarray(b['edited_actions'], dtype = np.float32),
            resimulate = bool(b.get('resimulate', True)),
        )

    def commit(b):
        return session.commit_correction(
            int(b['traj_id']),
            int(b['chunk_idx']),
            np.asarray(b['edited_actions'], dtype = np.float32),
            label = str(b.get('label', '')),
        )

    def finish_episode(b):
        return session.finish_episode(
            hand_back = bool(b.get('hand_back', False)),
            use_steering = b.get('use_steering'),
            auto_commit = str(b.get('auto_commit', 'gate')),
        )

    def finish_takeover(b):
        return session.finish_takeover(
            hand_back = bool(b.get('hand_back', True)),
            use_steering = bool(b.get('use_steering', True)),
        )

    def adapt(b):
        return session.adapt(
            steps = int(b.get('steps', 260)),
            evaluate = bool(b.get('evaluate', True)),
            rollout_next = bool(b.get('rollout_next', False)),
        )

    return {
        '/api/rollout': rollout,
        '/api/oracle': oracle,
        '/api/preview': preview,
        '/api/commit': commit,
        '/api/commit_traj': lambda b: session.commit_trajectory(int(b['traj_id'])),
        '/api/critique': lambda b: session.critique(int(b['traj_id']), int(b['chunk_idx']), int(b['score'])),
        '/api/episode/finish': finish_episode,
        '/api/takeover/finish': finish_takeover,
        '/api/discard': lambda b: session.discard_interventions(int(b['traj_id'])),
        '/api/accept': lambda b: {'num_autonomous': session.accept_autonomous(int(b['traj_id']))},
        '/api/adapt': adapt,
        '/api/revert': lambda b: session.revert_last_adapt(),
        '/api/save': lambda b: {'path': session.save(b.get('path'))},
    }


def _live_routes(session: FlowDAgger):
    def start_ep(b):
        return session.start_episode(
            seed = b.get('seed'),
            use_steering = bool(b.get('use_steering', True)),
            traj_id = b.get('traj_id'),
            step = b.get('step'),
        )

    return {
        '/api/episode/start': start_ep,
        '/api/episode/step': lambda b: session.step_episode(action = b.get('action'), label = str(b.get('label', ''))),
        '/api/takeover/start': lambda b: session.start_takeover(int(b['traj_id']), b.get('chunk_idx'), step = b.get('step')),
        '/api/takeover/step': lambda b: session.step_takeover(b['action'], label = str(b.get('label', ''))),
    }


def make_dagger_server(session: FlowDAgger, host: str = '127.0.0.1', port: int = 7860) -> ThreadingHTTPServer:
    """Thin HTTP/1.1 keep-alive server exposing a `FlowDAgger` session."""
    json_routes = _json_routes(session)
    live_routes = _live_routes(session)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, body: bytes, ctype: str, extra: dict[str, str] | None = None):
            try:
                self.send_response(code)
                self.send_header('Content-Type', ctype)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _json(self, code: int, data: dict):
            self._send(code, json.dumps(data).encode(), 'application/json')

        def _live_reply(self, state: dict):
            if 'image/jpeg' in self.headers.get('Accept', '') and exists(session._live):
                return self._send(200, session._live.frame, 'image/jpeg', {'X-State': json.dumps(state)})
            return self._json(200, state)

        def do_GET(self):
            path = self.path.split('?', 1)[0]
            try:
                if path == '/':
                    return self._send(200, UI_HTML_PATH.read_bytes(), 'text/html; charset=utf-8')

                with session._lock:
                    if path == '/api/state':
                        return self._json(200, session.serialize_state())
                    if path == '/api/live/frame' and exists(session._live):
                        return self._send(200, session._live.frame, 'image/jpeg')

                    parts = path.strip('/').split('/')
                    if len(parts) == 3 and parts[:2] == ['api', 'traj']:
                        return self._json(200, session.serialize_trajectory(int(parts[2])))
                    if len(parts) == 5 and parts[:2] == ['api', 'traj'] and parts[3] == 'frame':
                        jpg = session.trajectories[int(parts[2])].frame_jpeg(int(parts[4]))
                        return self._send(200, jpg, 'image/jpeg')

                self._json(404, {'error': 'not found'})
            except Exception as err:
                self._json(500, {'error': str(err)})

        def do_POST(self):
            path = self.path.split('?', 1)[0]
            try:
                length = int(self.headers.get('Content-Length', 0))
                body = json.loads(self.rfile.read(length) or b'{}')

                with session._lock:
                    if path in live_routes:
                        return self._live_reply(live_routes[path](body))
                    if path in json_routes:
                        return self._json(200, json_routes[path](body))

                self._json(404, {'error': 'not found'})
            except Exception as err:
                self._json(400, {'error': str(err)})

    return _QuietHTTPServer((host, port), Handler)


def launch_dagger_gui(session: FlowDAgger, *, host: str = '127.0.0.1', port: int = 7860, open_browser: bool = False):
    server = make_dagger_server(session, host = host, port = port)
    url = f'http://{host}:{server.server_address[1]}'
    print(f'FlowDAgger GUI ({session.title}) running at {url}')
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
