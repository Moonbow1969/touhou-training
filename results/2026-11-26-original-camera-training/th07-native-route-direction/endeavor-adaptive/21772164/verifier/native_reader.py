"""Verify a TH07 route source from recorded actions, same-window RGB, and the native four-tick journal."""
import argparse
import csv
import hashlib
import io
import json
import tarfile
from itertools import combinations
from pathlib import Path
import numpy as np
from route_contract import EXPECTED, load_contract
from stock_gate import validate

def require(ok,message):
    if not ok:
        raise ValueError(message)

def digest(data):
    return hashlib.sha256(data).hexdigest()

class Source:
    def __init__(self,path):
        self.path=path
        self.tar=None
        if path.is_file():
            self.tar=tarfile.open(path)
            self.members={m.name.removeprefix('./'):m for m in self.tar.getmembers() if m.isfile()}
    def read(self,name):
        if self.tar is None:
            return (self.path/name).read_bytes()
        return self.tar.extractfile(self.members[name]).read()
    def present(self,name):
        return (self.path/name).is_file() if self.tar is None else name in self.members
    def json(self,name):
        return json.loads(self.read(name))
    def camera(self,arm):
        rows=[json.loads(x) for x in self.read(arm+'/decisions.ndjson').splitlines()]
        raw=np.frombuffer(self.read(arm+'/cameras.bin'),np.uint8).reshape(-1,46272)
        obs=[q for q in rows if 'camera_sha256' in q]
        require(len(obs)==len(raw),'camera record count')
        for q,v in zip(obs,raw):
            require(q['camera_sha256']==digest(v[:13824]) and q['rgb_sha256']==digest(v[13824:46080]),'camera byte provenance')
        return rows,raw

