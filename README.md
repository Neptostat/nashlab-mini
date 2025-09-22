# NashLab

Tiny toolkit to compute Nash equilibria for 2-player normal-form games.

## Features
- Enumerates **pure** Nash equilibria for any m×n game.
- Closed-form **mixed** equilibrium for **2×2** games.
- **Fictitious play** heuristic for larger games (often good in zero-sum).

## Install & Run
- Requires Python 3.9+ and NumPy.
```bash
pip install numpy
python examples.py
```

## API
See `nash.py` for:
- `pure_nash(A,B)` -> list[(i,j)]
- `mixed_2x2(A,B)` -> { "pure": [...], "mixed": (x,y) | None }
- `fictitious_play(A,B,iters=20000,tol=1e-6,seed=0)` -> (x,y)
