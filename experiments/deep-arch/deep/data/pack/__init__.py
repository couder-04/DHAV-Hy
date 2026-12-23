"""Write collect episodes as memory-mapped packs with a sealed test shard.

Inputs are collect folders and a split manifest. PackWriter writes the
arrays and their hashes. PackedView maps selected train and validation sets.

Examples
--------
>>> writer = PackWriter(directories, split_path, pack_path)
>>> manifest = writer.write()
>>> view = open_packed(pack_path, sets=("train",))
"""

from deep.data.pack.format import DERIVED_NAMES, ROWS, SEALED
from deep.data.pack.verify import verify
from deep.data.pack.view import PackedView, open_packed
from deep.data.pack.writer import PackWriter, derived

__all__ = [
    "DERIVED_NAMES",
    "ROWS",
    "SEALED",
    "PackWriter",
    "PackedView",
    "derived",
    "open_packed",
    "verify",
]
