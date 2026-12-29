# From `c15` to `c19`: old row features in models trained on our own copies

This folder is needed only if `c19` is one of the selected files. It is complete in itself; `c14` to `c17` do not use it.

`c19` changes `c15` in two places, both with models that are trained only on copies we generated from the real rows of the same table:

1. **Naming (`G1` to `G9`).** `naming.py`: the model of `extra_c17/` (one LightGBM with nine classes, 432,000 copies a table, 800 trees) with seven more groups of row features. `sib` similarity to neighbouring real rows, `fp` further row descriptions, `heap` digit habits, `edge` values at the minimum or maximum and empty cells of pair tables, `rel` exact relations between columns, `g2` scores of the column split of G2, `cell` every cell against a prediction from the rest of its row. `add_naming.py`: log odds of every G column of `c15` + 0.5 x log(p of the generator / sum of the other eight).
2. **Detection (`synthetic`).** `detection.py`: the same features and copies with a tenth class, real rows that are neither source of the copies nor reference. 400 trees, two runs, four model seeds averaged. `add_detection.py`: H = log odds of synthetic from the ten probabilities, with class shares estimated on the unlabeled test rows of the table; new score = old score (before its scaling to 0..1) + 1.0 x -log(1.001 - rank of H inside the table).

Inputs: the competition files, `c15`, the 152 files `gen_nn_test_s0..3_Txx.npz` (for a rebuild from `gen2_out.zip` of the notebook `rbnn`), and for step 2 the four files `icl_parts_test_icl_heap_s0..3.parquet`, which the build of `c15` writes into `TT_CACHE`; they give one scale a table. No pretrained model is used in these two steps. Labels of synthetic rows are read only for the column block of G2 in T06 and T22, as in the rest of the route; labeled rows are never trained on here.

```bash
export TT_DATA=<competition files> TT_CACHE=<cache of the build of c15> TT_SUBS=<folder for the csv>      # all paths absolute, run from the folder above this one
python -P extra_c19/naming.py runs=6,7,8,9,10,11,12,13,14,15,16,17 trees=800 q=all forms=all nn=<folder of the gen_nn files> part=0/12 out=<work>/n      # part=0/12 .. 11/12; finished tables are skipped
python -P extra_c19/detection.py mode=test seeds=0,1,2,3 nruns=2 trees=400 forms=tenall nn=<folder of the gen_nn files> part=0/12 out=<work>/d          # the same
python -P extra_c19/join_naming.py in=<work>/n form=all file=<work>/signal.parquet
python -P extra_c19/add_naming.py base=<c15 csv> sig=<work>/signal.parquet name=c19n w=.5
python -P extra_c19/add_detection.py base=<TT_SUBS>/c19n.csv sig=<work>/d name=c19 w=1
```

Time: `detection.py` 1 to 4 minutes a file (152 files); `naming.py` 14 to 78 minutes a table with two threads and up to 4 GB of memory. On Kaggle three CPU notebooks of 88 to 108 minutes and five of 100 to 118 minutes.

**Exact file and rebuild.** The detection signal of our file was computed on two machines: 26 tables in Kaggle notebooks, 12 on our laptop; the naming signal on Kaggle only. A second run on another machine or on rebuilt neural copies gives other last digits, now and then another tree split. Rebuild from empty caches against our file, rank correlation inside a table: `synthetic` 0.998 in the mean, lowest 0.993 (T27); columns `G1` to `G9`: 0.996 in the mean, lowest single column 0.960 (G9 of T18); the same generator on top in 98.4 % of the rows. SHA-256 of the rebuilt file: `47322c8872fc9ec647b486167083d0873a6c97f68bab26fd3e12d394215cadd4`.

How it was chosen, in plain words: the seven groups had failed one by one, between 17 and 27 December, in models trained on the 2,000 labeled rows. We tested them again in the model that is trained on copies, all seven at once as the first question, with the pass mark written before the run. Naming, 40 labeled table-generator pairs, 32 tables: +0.0029 (+0.0018 to +0.0041) over the same model without them; repeated with new copies on half of the tables +0.0021, before +0.0020 on the same pairs. Detection, held-out real rows: +0.0066 on a split kept for the confirmation, of which about +0.0015 is left on the tables where our comparison was fair. The naming numbers compare rows of different tables; measured inside the tables with test rows as rivals, on the 26 pairs present in the test, the gain of the file over `c17` is +0.0009 (+0.0001 to +0.0018). The same 40 pairs were used for many choices before these, so the true gain is probably smaller. SHA-256 of our file: `f8156ba84e0967abacd2449049c5ea076fa2c5caf79d0699fb1a5a571d97e0b0`.
