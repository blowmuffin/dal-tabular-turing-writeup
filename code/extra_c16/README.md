# From `c15` to `c16`: one more naming model

This folder is needed only if `c16` is one of the selected files. `c14` and `c15` do not use it.

`c16` is `c15` with one more term in the nine columns `G1` to `G9`; the column `synthetic` is the same, character for character.

- `contrast.py`: for every table, 36,000 fresh rows of our own copies of the nine generators, fitted on one half of the real rows. Each row is described against the other half: how likely every cell is given the cells before it and after it, and how well the 25 strongest column pairs fit. LightGBM learns which generator made a row. The signal of generator g is log p(g) minus the log of the sum of the other eight.
- `add_contrast.py`: log odds of every G column of `c15` + 0.3 x signal.
- `gen2_ll.py`: six density scores that `contrast.py` reads.

Inputs: the competition files, `c15`, and the neural copies of G3 and G6 (152 files `gen_nn_test_s0..3_Txx.npz`: for a rebuild from `gen2_out.zip` of the notebook `rbnn`; for our exact file from `nn/gen2_out.zip`, see `MANIFEST.csv`; the smaller stored part `dal-gen2-rbnn` holds only 38 of them). Labels of synthetic rows are read only for the column block of G2 in T06 and T22, as in the rest of the route. CPU only, about 20 minutes with four processes.

```bash
export TT_DATA=<competition files> TT_CACHE=<empty folder> TT_SUBS=<folder for the csv>      # all paths absolute
for k in 0 1; do python -P extra_c16/contrast.py step=run run=$k nn=<folder of the gen_nn files> out=<work>; done      # part=0/4 .. 3/4 for four processes
python -P extra_c16/contrast.py step=join runs=0,1 out=<work> file=<work>/signal.parquet
python -P extra_c16/add_contrast.py base=<c15 csv> sig=<work>/signal.parquet name=c16
```

Checked on 2026-12-27 from a copy of this folder with an empty `TT_CACHE`: with our neural copies and the uploaded `c15` it gives the uploaded `c16` byte for byte (`987faf83...e105`). 15 tables were computed in that run, 14 of them the ones whose neural copies differ between our runs; the signal of the other 23 came from a run of the same script an hour earlier. A rebuild from the competition files (neural copies of a second `rbnn`, rebuilt `c15`) agrees with it inside every table at a rank correlation of 0.992 or more in `synthetic` and 0.998 in the G columns.

How it was chosen, in plain words: the signal is one of about 45 that we tried on the same 40 labeled table-generator pairs. The weight 0.3 was read off 15 of these pairs. On labeled rows, tables left out in turn, `c16` is better than `c15` by 0.0015 of the score (0.0009 to 0.0021). That number was measured on one copy seed of the members; added to the average of four seeds that the file uses, the gain in naming is 0.0008 of AUC (-0.0011 to 0.0022), about 0.0004 of the score. Counting only generators that our own model finds in the test tables, the gain is between 0 and 0.0003.
