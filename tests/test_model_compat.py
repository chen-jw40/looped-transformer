from pathlib import Path

import pytest

from ouro_pipeline.model_compat import patch_cache


def test_cache_patch_is_self_contained_and_idempotent(tmp_path):
    source = '''from typing import Optional
import torch
from transformers.cache_utils import Cache

def needs_universal_cache(cache, max_cache_size):
    return True

class UniversalTransformerCache(Cache):
    pass

def unrelated_forward(x):
    return x + 1
'''
    path = tmp_path / 'modeling_ouro.py'
    path.write_text(source)
    patch_cache(tmp_path)
    first = path.read_bytes()
    patch_cache(tmp_path)
    assert path.read_bytes() == first
    patched = first.decode()
    assert 'super().__init__(DynamicLayer)' in patched
    assert 'return x + 1' in patched
    compile(patched, str(path), 'exec')


def test_unknown_model_revision_is_rejected_without_modifying_code(tmp_path):
    path = tmp_path / 'modeling_ouro.py'
    path.write_text('class DifferentModel: pass\n')
    with pytest.raises(ValueError, match='Unexpected Ouro'):
        patch_cache(tmp_path)
    assert path.read_text() == 'class DifferentModel: pass\n'
