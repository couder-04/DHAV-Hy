"""Learned gear selector trainer: train_sf.py's world and randomisation, PPO over 3 gait logits (see gear_rl.py)."""

import gear_rl

gear_rl.install()
import train_sf  # noqa: E402

train_sf.main()
