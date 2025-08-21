import json
from http.server import HTTPServer, BaseHTTPRequestHandler
import threading

class Status:
    latest = {
        'env': 'UNKNOWN',
        'symbols': [],
        'predictions': {}
    }

class SimpleHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps(Status.latest).encode())

def run_dashboard(port: int = 8080):
    server = HTTPServer(('0.0.0.0', port), SimpleHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


