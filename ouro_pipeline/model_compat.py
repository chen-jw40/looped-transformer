"""Apply the retained Ouro cache compatibility fix for Transformers 4.55."""
import ast
from pathlib import Path

CACHE_DEFINITIONS = {
    'needs_universal_cache': '''def needs_universal_cache(
    cache: Optional[Cache], max_cache_size: Optional[int]
) -> bool:
    if cache is None:
        return True
    if isinstance(cache, UniversalTransformerCache):
        return False
    if not isinstance(cache, Cache):
        return False
    can_grow = getattr(cache, "layer_class_to_replicate", None) is not None
    if can_grow:
        # Dynamic caches can extend to any index, so let them be
        return False
    cache_layers = getattr(cache, "layers", [])
    if max_cache_size is not None and len(cache_layers) < max_cache_size:
        try:
            cached_tokens = cache.get_seq_length()
        except Exception:
            cached_tokens = 0
        if cached_tokens > 0:
            raise ValueError(
                "The provided cache cannot store all Universal Transformer iterations. Please "
                "instantiate Ouro.modeling_ouro.UniversalTransformerCache and pass it as past_key_values."
            )
        return True
    return False''',
    'UniversalTransformerCache': '''class UniversalTransformerCache(Cache):
    """Cache implementation that supports Ouro's multi-step Universal Transformer loops."""

    def __init__(self, max_cache_size: Optional[int] = None):
        # Transformers 4.55 stores cache tensors in Cache.layers. Each physical
        # layer at each UT step needs a separate dynamic slot.
        super().__init__(DynamicLayer)
        self.layers = []
        self.max_cache_size = max_cache_size
        if max_cache_size:
            self.append_new_layers(max_cache_size - 1)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if layer_idx < 0:
            raise ValueError(f"layer_idx must be non-negative, got {layer_idx}")

        if self.max_cache_size is not None and layer_idx >= self.max_cache_size:
            raise IndexError(
                f"Cache index {layer_idx} exceeds configured max_cache_size={self.max_cache_size}. "
                "Check total_ut_steps and num_hidden_layers."
            )

        return super().update(key_states, value_states, layer_idx, cache_kwargs)

    def get_max_length(self) -> Optional[int]:
        return None

    def get_usable_length(
        self, new_seq_length: int, layer_idx: Optional[int] = 0
    ) -> int:
        return self.get_seq_length(layer_idx)

    def clear(self) -> None:
        logger.debug("Clearing UniversalTransformerCache")
        for layer in self.layers:
            layer.keys = None
            layer.values = None''',
}

def patch_cache(model_directory):
    path = Path(model_directory) / 'modeling_ouro.py'
    source = path.read_text()
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    replacements = []
    found = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in CACHE_DEFINITIONS:
            replacements.append((node.lineno - 1, node.end_lineno, CACHE_DEFINITIONS[node.name] + '\n'))
            found.add(node.name)
        elif isinstance(node, ast.ImportFrom) and node.module == 'transformers.cache_utils':
            replacements.append((node.lineno - 1, node.end_lineno, 'from transformers.cache_utils import Cache, DynamicLayer\n'))
    if found != set(CACHE_DEFINITIONS):
        raise ValueError('Unexpected Ouro remote code; pinned cache definitions are missing')
    for start, end, replacement in sorted(replacements, reverse=True):
        lines[start:end] = [replacement]
    updated = ''.join(lines)
    compile(updated, str(path), 'exec')
    if updated != source:
        path.write_text(updated)
