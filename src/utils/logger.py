"""JSONL detection logger."""
import json
import os


class JsonlLogger:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "a", buffering=1)

    def write(self, obj):
        self.f.write(json.dumps(obj) + "\n")

    def close(self):
        self.f.close()
