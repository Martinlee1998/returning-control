"""Exact historical RPC class required by the frozen prompt module import."""
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/"results/revision_20261130/interactive/llm_pilot"

class RPC:
    def __init__(self,command):
        self.err=(OUT/'gpu.stderr.log').open('a')
        self.p=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.err,text=True,bufsize=1)
    def call(self,obj):
        self.p.stdin.write(json.dumps(obj)+'\n');self.p.stdin.flush()
        while True:
            s=self.p.stdout.readline()
            if not s:raise RuntimeError('worker_exit_'+str(self.p.poll()))
            if s.startswith('@@'):
                r=json.loads(s[2:])
                if not r['ok']:raise RuntimeError(r['error'])
                return r
    def close(self):
        self.p.stdin.close(); self.p.wait(timeout=120);self.err.close()
