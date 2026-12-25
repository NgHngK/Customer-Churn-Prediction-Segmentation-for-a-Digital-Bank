import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

DEPLOYMENT = Path(__file__).resolve().parent / 'deployment'
API = 'http://127.0.0.1:8000/health'
WEB = 'http://127.0.0.1:8501'


def is_up(url):
    try:
        with urllib.request.urlopen(url, timeout=3) as response:
            return response.status == 200
    except OSError:
        return False


def start(url, folder, *args):
    if is_up(url):
        return None
    process = subprocess.Popen([sys.executable, '-m', *args], cwd=folder)
    for _ in range(300):
        if is_up(url):
            return process
        if process.poll() is not None:
            break
        time.sleep(0.3)
    process.terminate()
    raise SystemExit(f'Could not start {args[0]}. See the message above.')


processes = []
try:
    processes.append(start(API, DEPLOYMENT, 'uvicorn', 'api.main:app', '--port', '8000'))
    processes.append(start(WEB, DEPLOYMENT / 'dashboard', 'streamlit', 'run', 'app.py', '--server.port', '8501'))
    webbrowser.open(WEB)
    running = [p for p in processes if p]
    print(f'\nDashboard: {WEB}' + ('\nPress Ctrl+C to stop.' if running else ' (already running)'), flush=True)
    while running and all(p.poll() is None for p in running):
        time.sleep(1)
except KeyboardInterrupt:
    pass
finally:
    for process in processes:
        if process:
            process.terminate()
