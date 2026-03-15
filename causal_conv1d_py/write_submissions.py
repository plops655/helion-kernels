"""
Generate candidate helion.Config objects for each benchmark shape.
Iterates over a grid of tunable parameters and yields (shape, config) pairs.
"""

import itertools
import helion

# The 3 benchmark shapes from task.yml
BENCHMARK_SHAPES = [
    (1, 1536, 2048, 4),
    (1, 2560, 2048, 4),
    (1, 2560, 4096, 4),
]

# Search space for each config knob
SEARCH_SPACE = {
    "block_sizes_rd":    [1, 24, 8, 16, 32, 64, 128, 256, 512, 1024],
    "block_sizes_rs":    [32, 64, 128, 256, 512, 1024],
    "num_warps":         [2, 4, 8, 16],
    "num_stages":        [2, 3, 4, 5],
    # "static_ranges":     [None, [True]],
    # "indexing":          [None, "block_ptr"],
    # "l2_groupings":      [None, [4], [8]],
    # "pid_type":          [None, "persistent_interleaved"],
}


def _build_config(params: dict) -> helion.Config:
    """Build a helion.Config from a flat param dict."""
    kwargs = {
        "block_sizes": [params["block_sizes_rd"], params["block_sizes_rs"]],
        "num_warps": params["num_warps"],
        "num_stages": params["num_stages"],
    }
    for key in ("static_ranges", "indexing", "l2_groupings", "pid_type"):
        if key in params and params[key] is not None:
            kwargs[key] = params[key]
    return helion.Config(**kwargs)


def config_to_dict(params: dict) -> dict:
    """Convert a param dict to a JSON-serializable dict."""
    return {
        "block_sizes": [params["block_sizes_rd"], params["block_sizes_rs"]],
        "num_warps": params["num_warps"],
        "num_stages": params["num_stages"],
        "static_ranges": params.get("static_ranges"),
        "indexing": params.get("indexing"),
        "l2_groupings": params.get("l2_groupings"),
        "pid_type": params.get("pid_type"),
    }


def generate_configs():
    """
    Yield (shape, params_dict, helion.Config) for every combination
    of benchmark shape x config search space.
    """
    keys = list(SEARCH_SPACE.keys())
    values = [SEARCH_SPACE[k] for k in keys]

    for combo in itertools.product(*values):
        params = dict(zip(keys, combo))
        try:
            cfg = _build_config(params)
        except Exception:
            continue
        for shape in BENCHMARK_SHAPES:
            yield shape, params, cfg


def total_configs():
    """Return the total number of (shape, config) pairs."""
    n_combos = 1
    for v in SEARCH_SPACE.values():
        n_combos *= len(v)
    return n_combos * len(BENCHMARK_SHAPES)


if __name__ == "__main__":
    total = total_configs()
    print(f"Search space: {total} (shape, config) pairs")
    for shape, params, cfg in generate_configs():
        print(f"  {shape} -> {config_to_dict(params)}")
        break  # just show first one as a sanity check
