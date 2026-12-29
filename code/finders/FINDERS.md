# The scripts that found the repaired copies

The route in `README.md` does not run them: the blocks and settings they led to stand as constants in `src/repair.py`. They are here so that a reader can see how each constant was chosen (`WRITEUP.md`, section 5). They are research scripts, copied as they were, with short names and comments from our working notes. Only the blocks of T06 and T22 are computed again in the route itself (`src/repair.py`, from labeled rows).

**Four of them run from this folder as they are:** `ba_blocks.py`, `ba_compare.py`, `lead_g2size.py` and, with a cache folder that has the layout below, `ba_judge.py`. Example, 20 seconds on a laptop, prints the block of T36:

```bash
TT_DATA=<competition files> OMP_NUM_THREADS=2 python -P finders/ba_blocks.py tables=T36 seed=0 nn=<folder with gen_nn_test_s0_T36.npz, output of the notebook rbnn> out=t36.csv
```

**All others hold a fixed path of our laptop** (`D:/kaggle/tabulardatakaggle`, written in the first lines) and read intermediate files that nothing in this folder makes under these names. To run one, replace the path and lay out the files as described.

| Script | Question it answers | Fixed path | Reads, besides the competition files | Those files come from |
|---|---|---|---|---|
| `ba_blocks.py` | second rule: G2 block of every table from the unlabeled test file | no | `gen_nn_test_s<draw>_<table>.npz` (folder given by `nn=`) | notebook `rbnn` |
| `ba_judge.py` | the same rule on made-up files with a known answer | no | `<TT_CACHE>/tv0`, `tv1`: the same files | notebook `rbnn`, sorted by draw by hand |
| `ba_compare.py` | its blocks against those of `src/repair.py` | no | as `ba_blocks.py` | |
| `lead_g2size.py` | how many columns does G2 redraw (labeled rows) | no | nothing | |
| `eng_g2size.py` | the same, with test rows named G2 as well | yes | `engineer/post_<t>.npz` | `eng_floor30.py` |
| `eng_floor30.py` | counts of rows per generator; writes the `post_` files | yes | scores of models V, N, W; `pop_size.csv` | notebooks `rbv rbn rbw`; `src/pop_size.py` |
| `eng_g2split.py` (`lab=1`) | blocks of the right size, first version | yes | `post_<t>.npz` | `eng_floor30.py` |
| `cr06_split.py` | **T17, T30**: one rule for all tables, with pairs of rows. Worded after we had looked at single test rows: see the head of the file and `WRITEUP.md`, sections 1 and 5 | yes | `engineer/g2split_lab.pkl`; scores of V, N, W | `eng_g2split.py lab=1`; notebooks |
| `lead_t22split.py` | is the block of T22 stable when half of the labels are used | yes | `g2split_lab.pkl`, `split_final.pkl` | `eng_g2split.py`, `cr06_split.py` |
| `au01_feat.py` | rows of rival copies, described as in the model | yes | `split_final.pkl`; `tv<draw>/icl_gin2_test_*`; if present, neural copies of an older trial (`grid_nn_t01`) | `cr06_split.py`; `src/gen2_dump.py step=feat more=1`; the trial: **nothing here makes it** |
| `au02_fit.py` | a reader (LightGBM) for these rows | yes | output of `au01_feat.py`; `tv<draw>/icl_gin2_test_*` | see above |
| `au03_choose.py`, `au13_split.py`, `au14_null.py` | functions for the next two; search by likelihood and its made-up files | yes | output of `au02_fit.py`; `split_final.pkl` | see above |
| `au17_generic.py`, `au19_split.py` | **T21, T35**: a G2 without a known block names rows, the rows show the block | yes | output of `au02_fit.py` (`tag` for `pan=G`) | see above |
| `lead_g2hidden.py`, `lead_g2power.py` | own check of T21 and T30; functions for the next one | yes | `split_final.pkl`; `tv1/gen_nn_test_s1_*`; scores of V, N, W | `cr06_split.py`; notebooks |
| `lead_g2scan.py` | **T23, T36**: search over all blocks, against made-up files | yes | as above | as above |
| `cr12_g9pairs.py` | which pairs of columns does the true G9 keep | yes | nothing | |
| `cr18_sel.py` | the same for unlabeled rows named G9 | yes | scores of V and of an older trial with another G9 copy, on the validation split | the trial: **nothing here makes it** |
| `cr23_g9fit.py` | **T38**: which of 17 settings of the G9 copy fits the labeled rows | yes | only its own output (it imports the two scripts above for their functions) | |
| `lead_rescan_src.py`, `lead_rescan_feat.py` | rows of 22 rival copies with the block in use now | yes (the first only names files below our `cache/`) | output of `au01_feat.py`; inputs of the repaired tables in our own folders (`a211/<t>`, `critic2/..`) | `src/repair.py step=feat`, sorted by hand |
| `lead_rescan.py` | reads every rival copy with the model (GPU) | yes | output of `lead_rescan_feat.py`; `ft_g0.ckpt`, `ft_g1.ckpt` | |
| `lead_rescan_judge.py`, `cr76_judge.py` | **T03, T13**: is a rival copy better than the one in use | yes | output of `lead_rescan.py`; `pop_size.csv` | |
| `cr80_half.py` | what does a wrong repair cost on half of the draws, and on all | yes | output of `lead_rescan.py` | |

Not here: the scripts that compared a repaired table in the full model before it was accepted, and those behind the numbers for T30 and T35 in section 5 of the write-up that say "compared in the classifier". They rest on several hundred stored files.

**Changes against our working copy:** the descriptions of two files and one path. `ba_blocks.py`: the path to `src/`, and three places in its description. One half sentence there was wrong ("without these files it runs too"): the script does run without the neural copies, but then wrongly calls for a repair of T17. `cr06_split.py`: its first line said "no table looked at by hand", which is not true of how the rule came about; it now says what was looked at. Nothing that computes was changed.
