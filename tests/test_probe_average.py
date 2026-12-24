import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from probe_average import average  # noqa: E402


def test_chunked_average_equals_whole_array_average():
    rng = np.random.default_rng(0)
    maps = [rng.integers(0, 256, (7, 5, 5), dtype=np.uint8) for _ in range(2)]
    expected = np.round((maps[0].astype(np.float32) + maps[1]) / 2).astype(np.uint8)
    out = average(maps, chunk=3)
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out, expected)
