# Three.js reconstruction from prompt images

Entry point: `main.py` -> `async generate(image, seed, witness) -> str | None`. The modules are written by `miner404/`, which keeps its
plans in `miner404/versions.py`.

The pipeline and the comparer weights in `miner404/weights` are public code of another entry of this competition (round 14). Changed
here: which photos get the helper library, and how the views count when the lean is chosen (`miner404/pitch_view.py`), the
least lean of low objects (`miner404/camera.py`), and the plan of photos that are not 1328 x 1328: one line of edits and two
late edits (`one2c` in `miner404/versions.py`). Licenses are in `NOTICE.md` and `miner404/weights/LICENSE`.

One draft and all edits run through the competition witness. Every call is sent only if its worst case stays inside the credit and call
limits (`miner404/budget.py`, `miner404/pricing.json`). The comparer runs on the CPU, offline.
