# D14 plots — media

Figures for `D14_media_writeup.md`. Source: `figures_src/d11_d15.py`.

## 1. The media inventory

![Inventory](figures/d14_inventory.png)

Media by kind and by location: 344 MB in total, 73 MiB of it duplicates.

There is no GIF, WebM, MOV, SVG or PDF in the set — the WhatsApp "GIF" is an MP4. Each WhatsApp copy
is 120 B smaller than the repo original because the `encoder=Lavf63.1.102` tag is dropped, which is
how we know the repo copies are the originals. None of the 13 chat-named image files exists in the
workspace under its name.

## 2. What the showcase clips claim

![Clip claims](figures/d14_clip_claims.png)

The speed each showcase clip claims, against the real wheel ceiling. Only one clip is within what
the hardware could deliver.

Source: `hybrid_gait_broken_lego_bricks/videos/`, 7 clips at 1280x720/30, recorded with `s2r=off`
and ideal physics. The actuator law behind them is unverified: the recorder wraps a
`drive_world_s2r.py` that is absent from the workspace, and `orgsim.py` used
`actuator_model="auto"` until 6 Dec.

## 3. The six max-speed figures

![Figure status](figures/d14_figure_status.png)

Reusability of the six max-speed figures. Five cannot be reused.

They exist only inside `max_speed_and_reward_pack.zip` (1,331,211 B, 30 Nov) and appear in no names
list. `fig_curve.png` survives because it plots the 21 Nov measured curve — but even there, its
19.03 rad/s marker is still assumption A3.
