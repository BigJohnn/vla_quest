import json, os, sys, tempfile, subprocess, secrets, webbrowser, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
ROOT=Path(__file__).resolve().parent
TOKEN=secrets.token_urlsafe(24)
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ('/','/index.html'): self.send_error(404); return
        body=(ROOT/'index.html').read_text(encoding='utf-8').replace('%%LOCAL_TOKEN%%',TOKEN).encode()
        self.send_response(200); self.send_header('Content-Type','text/html; charset=utf-8'); self.send_header('Cache-Control','no-store'); self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        if self.path!='/test' or self.headers.get('X-Arena-Token')!=TOKEN or self.headers.get('Origin') not in (None, f'http://127.0.0.1:{self.server.server_port}'): self.send_error(403); return
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=60000: raise ValueError('请求大小不合法')
            req=json.loads(self.rfile.read(size)); level=req['level']; code=req['code']
            if level not in ('euler','attention','lora','grad') or not isinstance(code,str): raise ValueError('任务不合法')
            with tempfile.TemporaryDirectory(prefix='vla-quest-') as d:
                p=Path(d)/'submission.py'; p.write_text(code,encoding='utf-8')
                try:
                    r=subprocess.run([sys.executable,str(ROOT/'judge.py'),level,str(p)],cwd=d,capture_output=True,text=True,timeout=35)
                    lines=[l for l in r.stdout.splitlines() if l.startswith('ARENA_RESULT:')]
                    result=json.loads(lines[-1][13:]) if lines else {'error':(r.stderr or r.stdout or '无输出')[-2500:]}
                except subprocess.TimeoutExpired: result={'error':'运行超过 35 秒，检查死循环或环境加载。'}
        except Exception as e: result={'error':str(e)}
        body=json.dumps(result,ensure_ascii=False).encode(); self.send_response(200); self.send_header('Content-Type','application/json; charset=utf-8'); self.end_headers(); self.wfile.write(body)
if __name__=='__main__':
    try: server=ThreadingHTTPServer(('127.0.0.1',8765),Handler)
    except OSError: server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    url=f'http://127.0.0.1:{server.server_port}/'; print('VLA FRONTIER:',url,'\nCtrl+C 退出。仅运行自己信任的代码；本地执行并非安全沙箱。',flush=True)
    threading.Timer(.4,lambda:webbrowser.open(url)).start()
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
