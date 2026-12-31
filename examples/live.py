"""Local, on-demand FDTD server. Only one browser tab controls the active run."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import threading
import traceback

import numpy as np

from . import basic_chain, yee_loop


class Simulation:
    def __init__(self, backend):
        self.backend = backend
        self.xp = basic_chain.array_module(backend)
        self.device = 'NumPy CPU'
        if backend == 'cuda':
            props = self.xp.cuda.runtime.getDeviceProperties(self.xp.cuda.Device().id)
            self.device = props['name'].decode() + ' · CUDA'
        self.session = None

    def reset(self, mode, gain, position, absorption, dielectric):
        if mode not in ('line', 'volume') or type(position) is not int or not 8 <= position <= 56:
            raise ValueError('invalid source position or mode')
        for x, lo, hi in [(gain, 0, 5), (absorption, 0, 3), (dielectric, 1, 8)]:
            if type(x) not in (float, int) or not lo <= x <= hi:
                raise ValueError('parameter outside allowed interval')
        self.mode = mode
        self.step = 0
        self.session = secrets.token_hex(16)
        self.frames = (basic_chain.advance(self.backend, gain, position, absorption)
                       if mode == 'line' else yee_loop.advance(self.backend, gain, dielectric))
        return {'id': self.session, 'device': self.device}

    def advance(self, session, step, impulse):
        if not self.session or session != self.session or type(step) is not int or step != self.step:
            raise ValueError('仿真已重置或步号不匹配，请重新初始化')
        if type(impulse) not in (float, int) or not -5 <= impulse <= 5 or (impulse and not step):
            raise ValueError('invalid impulse')
        try:
            frame = self.frames.send(impulse if step else None)
            if self.mode == 'line':
                e, spectrum, *_ = frame
                frame = self.xp.concatenate([e[0, 0], spectrum[:, 0, 0].ravel()])
            if self.backend == 'cuda':
                frame = self.xp.asnumpy(frame)
            if not np.isfinite(frame).all():
                raise FloatingPointError('nonfinite field')
            self.step += 1
            return frame.astype('<f8', copy=False).tobytes()
        except Exception:
            self.session = None
            raise


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, body, content='application/json', status=200):
        self.send_response(status)
        self.send_header('Content-Type', content)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Frame-Options', 'DENY')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != '/' or self.headers.get('Host') != self.server.address:
            return self.send_error(404)
        self.reply(self.server.page, 'text/html; charset=utf-8')

    def do_POST(self):
        if (self.headers.get('Host') != self.server.address
                or self.headers.get('Origin') != 'http://' + self.server.address
                or self.headers.get('Content-Type') != 'application/json'
                or self.path not in ('/reset', '/step')):
            return self.send_error(403)
        try:
            length = int(self.headers['Content-Length'])
            if not 0 < length <= 1024:
                raise ValueError('invalid size')
            request = json.loads(self.rfile.read(length))
            with self.server.lock:
                if self.path == '/reset':
                    result = self.server.sim.reset(**request)
                    body, content = json.dumps(result).encode(), 'application/json'
                else:
                    body, content = self.server.sim.advance(**request), 'application/octet-stream'
        except (ValueError, TypeError) as error:
            return self.reply(str(error).encode(), 'text/plain; charset=utf-8', 400)
        except Exception:
            traceback.print_exc()
            return self.reply(b'Solver failed. See terminal.', 'text/plain', 500)
        self.reply(body, content)


def serve(backend, port):
    with ThreadingHTTPServer(('127.0.0.1', port), Handler) as server:
        server.address = '127.0.0.1:' + str(server.server_port)
        server.sim = Simulation(backend)
        server.lock = threading.Lock()
        server.page = Path(__file__).with_name('live.html').read_bytes()
        print('http://' + server.address, server.sim.device, flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['cuda', 'numpy'], default='cuda')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    serve(args.backend, args.port)
