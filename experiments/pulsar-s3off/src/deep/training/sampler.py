"""The episode sampler: a pure function of (train keys, seed, update)."""

import hashlib

import numpy as np

CACHED_EPOCHS = 4


class EpisodeSampler:
    """Batches of `batch` positions into the train episode list.

    Epoch k is permutation k (seeded by (seed, k)) of the list sorted by key; batches run on across
    epochs. Stateless apart from the update counter.
    """

    def __init__(self, n: int, seed: int, batch: int) -> None:
        if n < 1:
            raise ValueError("no train episodes")
        self.n, self.seed, self.batch = n, int(seed), int(batch)
        self._orders = {}

    def order(self, epoch: int) -> np.ndarray:
        """Return the episode order of one epoch, int64 (n,)."""
        if epoch not in self._orders:
            if len(self._orders) > CACHED_EPOCHS:
                self._orders.clear()
            self._orders[epoch] = np.random.default_rng([self.seed, epoch]).permutation(self.n)
        return self._orders[epoch]

    def batch_at(self, update: int) -> np.ndarray:
        """Return the train episode indices of one update, int64 (batch,)."""
        positions = np.arange(update * self.batch, (update + 1) * self.batch)
        return np.array(
            [self.order(int(position // self.n))[position % self.n] for position in positions],
            np.int64,
        )

    def receipt(self, updates: int, keys: list[str]) -> str:
        """Return the SHA-256 of the ordered episode keys of every update.

        Equal across arms means the same training stream.
        """
        digest = hashlib.sha256()
        for update in range(updates):
            batch_keys = "|".join(keys[index] for index in self.batch_at(update))
            digest.update((batch_keys + "\n").encode())
        return digest.hexdigest()
