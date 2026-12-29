# Volume 3: Iterative Methods

Requires NumPy, SciPy, and Matplotlib.

In `Codes/python`:

- One function per file; `from iterative_methods import *` loads them all.
- `test_chap1.py` to `test_chap8_9.py`, `test_koyna.py`, and `test_cylinder.py` test the functions.
- `chap1_examples.py`, `chap2_3_examples.py`, `chap4_5_examples.py`, `chap6_7_examples.py`, and `chap8_9_examples.py`
  recompute the numbers of the examples.
- `koyna_volume3.py` recomputes the numbers and the figures of the dam in three dimensions. For example,
  `python3 koyna_volume3.py steps 7 14`. The larger cases, with `n` equal to 21 and 28, take long and require several GB
  of memory.
- `cylinder_volume3.py` recomputes those of the flow around the cylinder: `python3 cylinder_volume3.py drag 8 16`.
- `figures.py` computes the data of the figures of Chapters 4 and 5.

Run the programs from inside `Codes/python`.

The same functions in MATLAB, tested in GNU Octave, are in [`volume3/Codigos/matlab`](../../volume3/Codigos/matlab),
with names and comments in Portuguese.
