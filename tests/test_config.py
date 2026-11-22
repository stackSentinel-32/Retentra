"""Tests for config.py."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from telecom_poc.config import load_config, config_hash


def test_load_config_returns_dict():
    cfg = load_config()
    assert isinstance(cfg, dict)


def test_load_config_has_required_keys():
    cfg = load_config()
    assert "project" in cfg
    assert "paths" in cfg
    assert "data" in cfg
    assert "split" in cfg
    assert "target" in cfg
    assert "sampling" in cfg


def test_config_seed():
    cfg = load_config()
    assert cfg["project"]["seed"] == 42


def test_config_hash_is_hex_string():
    cfg = load_config()
    h = config_hash(cfg)
    assert isinstance(h, str)
    assert len(h) == 64
    int(h, 16)  # must be valid hex


def test_config_hash_deterministic():
    cfg = load_config()
    assert config_hash(cfg) == config_hash(cfg)


def test_config_hash_changes_with_content():
    cfg = load_config()
    cfg2 = dict(cfg)
    cfg2["_test_key"] = "different"
    assert config_hash(cfg) != config_hash(cfg2)
