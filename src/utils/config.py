"""YAML config loader."""
import yaml


def load_yaml(p):
    with open(p) as f:
        return yaml.safe_load(f)
