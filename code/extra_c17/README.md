# From `c15` to `c17`: one more naming model, trained on more copies

This folder is needed only if `c17` is one of the selected files. It is complete in itself; `c14`, `c15` and `c16` do not use it.

`c17` is `c15` with one more term in the nine columns `G1` to `G9`; the column `synthetic` is the same, character for character. It is the idea of `c16` with one model on twelve times as many rows and a larger weight.

- `contrast.py`, `gen2_ll.py`: the features and the copies, the same code as in `extra_c16/`. Copies of the nine generators are fitted on real rows of the table; each row is described by how likely every cell is given the cells before it and after it, and by how well the 25 strongest column pairs fit.
- `pool.py`: twelve runs of these copies (432,000 rows a table) go into ONE LightGBM with nine classes and 800 trees. For G3 and G6 the rows are drawn with repeats from 16,000 different rows a table, the output of the neural fits. It also writes a smaller form (four runs, 400 trees), which the file does not use.
- `join_pool.py`: signal of generator g = log p(g) minus the log of the sum of the other eight.
- `add_contrast.py`: log odds of every G column of `c15` + 0.5 x signal.

Inputs: the competition files, `c15`, and the 152 files `gen_nn_test_s0..3_Txx.npz` (for a rebuild from `gen2_out.zip` of the notebook `rbnn`). No pretrained model is used in this step. Labels of synthetic rows are read only for the column block of G2 in T06 and T22, as in the rest of the route; labeled rows are scored like test rows, never trained on.

```bash
export TT_DATA=<competition files> TT_CACHE=<empty folder> TT_SUBS=<folder for the csv>      # all paths absolute
python -P extra_c17/pool.py runs=6,7,8,9,10,11,12,13,14,15,16,17 pools=4:400,12:800 q=all nn=<folder of the gen_nn files> part=0/12 out=<work>      # part=0/12 .. 11/12; finished tables are skipped
python -P extra_c17/join_pool.py in=<work> form=pool12 file=<work>/signal.parquet
python -P extra_c17/add_contrast.py base=<c15 csv> sig=<work>/signal.parquet name=c17 w=0.5
```

Time: 10 to 35 minutes a table with two threads and about 1 GB of memory; twelve processes on four Kaggle CPU notebooks needed 64 to 98 minutes.

**Exact file and rebuild.** The signal of our file was computed on two machines: 14 tables on our laptop, 24 in Kaggle notebooks. Between the two machines the last digits of the features can differ, and in three of the seven tables that we computed on both from equal inputs the numbers part, probably because a tree split tips over (lowest rank correlation of a column .987). On one machine a repeat gives the same bytes. So the exact file `fd009257...f3aa` comes from the stored signal and the last command. A rebuild of all 38 tables on Kaggle, on the rebuilt `c15` and the rebuilt neural copies, agrees with it in every table: `synthetic` at least .992, `G` columns at least .996 (rank correlation, bar .95).

Checked on 2026-12-27 from a copy of this folder with an empty `TT_CACHE`: T24 and T36 computed with all twelve runs (11 and 4 minutes); T24 equal to our stored numbers, T36 (stored: from Kaggle) at .993 or more in every column. With T24 from that run, the stored numbers of the other 37 tables and the uploaded `c15`, the last two commands give `fd009257...f3aa` byte for byte.

How it was chosen, in plain words: the signal is one of about 45 that we tried on the same 40 labeled table-generator pairs. The larger amount of rows was tested first (four runs), then repeated with new copies, then raised to twelve runs. The weight 0.5 was fixed after the first of these tests, on the same pairs. Added to the averaged models of the file, `c17` names better than `c16` by 0.0021 of AUC when rows of different tables are compared (0.0008 to 0.0034), and by nothing measurable among the labeled rows of one table (-0.0002, -0.0021 to 0.0016). In the score that is between 0 and about 0.001.
