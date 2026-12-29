# Dal Tabular Turing Test: code and route to the submission files

Status of this text: draft of 2026-12-26. Places marked `[TO FILL: ...]` wait for a run or a decision; search for `TO FILL` before publishing.

## 1. What the solution is

The competition has 38 anonymized tables. A test table mixes real rows with rows made by nine synthetic-data generators, `G1` to `G9`. For every test row we give a score for "synthetic" and one score per generator. Only 40 of the table-generator pairs have labeled rows (50 each), and a generator is mostly met in a table where it has no labels.

1. **Own copies of the generators.** From the 2,000 labeled rows we worked out which family of method each generator belongs to, and wrote our own version of each. Fitted on the real training rows of a table, they give labeled training rows for all nine generators in all 38 tables.
2. **One classifier inside each table.** TabICLv2, a pretrained in-context model for tables, gets real rows and copies as context and gives every test row ten probabilities: real, or copy of G1 to G9. Test rows with a clear answer then join the context with their guessed class, and the rest is scored again.
3. **Fine-tuning.** Part of the models use TabICLv2 weights that we trained further on our own copies, never on test rows or on the organizers' labels.
4. **Combination.** Several such models and several random draws of the copies are averaged. A detector and a naming model that are trained across tables on the labeled rows are mixed in.
5. **Repaired copies.** In eleven tables one copy did not fit and was replaced. How each was found, and how sure it is, stands in `WRITEUP.md`, section 5. Two of them (T17, T30) come from a rule that we worded after looking at single test rows; `WRITEUP.md` says so in section 1.

`WRITEUP.md` describes the method, the validation and its limits. This file is about running it.

## 2. The submission files

| Name | What it is | Written by | SHA-256 |
|---|---|---|---|
| `c15` | average over eight draws of the copies for two of the three models, repairs in eleven tables | last notebook `end8`, file `rb_c15.csv` | `4b40a84ba2cb0bd40d529b24174be2a6401ebda725e66fa82ac4ad2a5a948396` (the uploaded file, public score 0.955). Rebuilt from the competition files on 2026-12-27: `88fab671f5c35996b385a67593a10c72219d25db0c91f9a559fd44f05c7a1b3b`, rank correlation of `synthetic` with the uploaded file inside a table 0.997 on the mean (section 5, with a remark on what that shows) |
| `c19` | `c15` with the naming model of `c17` on more row features, and the same features in one more model for `synthetic`; public score 0.958 | `extra_c19/`, after `end8` (CPU, eight notebooks of 1.5 to 2 hours; its own `README.md`) | `f8156ba84e0967abacd2449049c5ea076fa2c5caf79d0699fb1a5a571d97e0b0` (the uploaded file). Rebuilt: `47322c8872fc9ec647b486167083d0873a6c97f68bab26fd3e12d394215cadd4`, rank correlation inside a table: `synthetic` 0.993 at least |
| `c17` | `c15` with one more naming model in the columns `G1` to `G9`, trained on 432,000 rows a table; public score 0.956 | `extra_c17/`, after `end8` (CPU, four notebooks of 1 to 1.6 hours; its own `README.md`) | `fd009257b2a5d0a4989085e85408492bf3d761e08b30d3494a43fbfefb4af3aa` (the uploaded file) |
| `c16` | the first form of `c17`: 36,000 rows a table and a smaller weight; public score 0.955 | `extra_c16/`, after `end8` (CPU, about 20 minutes; its own `README.md`) | `987faf83cd486824b010b40fb1ac337c7f4bff14269199a77e5d123265b5e105` (the uploaded file) |
| `c14` | four draws, repairs in nine tables; public score 0.954 | last notebook `end` (or `end8`), file `rb_c14.csv` | `61c4534d32be2c8b2eb0c2f46fc3ca5020e3fba9cc7dd673dc3f5b901ff484b0` (the uploaded file; see section 5) |

`c15r` is the step between them: `c14` plus the repairs of T03 and T13, still four draws (file `rb_rep.csv`; SHA-256 `0759882b35979f2a1f0065ad7a0de272dd9b3ba776a817c58c2866b77f8cb917` from our stored parts). [TO FILL: which two files were selected on Kaggle.]

## 3. What is in this folder

| Path | Content |
|---|---|
| `src/` | the 40 modules that the route needs, byte copies of the ones that ran, but for the description at the head of `repair.py` |
| `kernels/` | the scripts that pack `src/` into Kaggle notebooks (options that the route does not use are left in and may need files that are not here: `ll=1`, `virt=`, `pair=`) |
| `run/make_notebooks.sh`, `run/notebooks.sh` | build all notebooks; start them, wait and fetch their output |
| `check/cmp_final.py` | compares a rebuilt csv with another one, table by table |
| `check/verify_manifest.py` | compares this folder, and the large files if you name their folder, with `MANIFEST.csv` |
| `requirements/` | `cpu.txt` (CPU steps, installed by the notebooks), `kaggle_gpu.txt` (versions of the GPU notebooks), two package lists of the laptop |
| `weights_as_run/` | the two notebooks that made the fine-tuned weights, exactly as they ran (they do not check the hash of the TabICLv2 file they start from; the log names it) |
| `extra_c16/` | the step from `c15` to `c16`; `c14` and `c15` do not need it |
| `extra_c17/` | the step from `c15` to `c17`, complete in itself; the other files do not need it |
| `extra_c19/` | the step from `c15` to `c19`, complete in itself; the other files do not need it |
| `finders/` | the scripts that found the repairs; they document the choice, the route does not run them (`finders/FINDERS.md`) |
| `LICENSE_NOTES.md` | models and libraries with version, release date, licence, source |
| `LICENSE_PROPOSAL.txt` | a proposal for the licence of our code and weights, not in force yet |
| `MANIFEST.csv` | every file here with SHA-256, and the large files that are published apart |

Comments in the code carry numbers such as `A136` or `IDEAS A136`, and names such as `RULES`, `LESSONS`, `EXPERIMENTS`, `docs/PROBLEM.md` or `docs/host_answers.md`. They point to our private notes, which are not here and are not needed to run the code; the answers of the organizers that we rely on stand in `WRITEUP.md`, section 9. Paths that start with `cache/`, `research/`, `research_notes/` or `docs/` in a comment belong to our working folder. `src/icl_self.py` still has a switch for another model (`model=limix`); no command of the route sets it, and the module behind it is not here.

## 4. The route from the competition files to the csv

**You need** a Kaggle account that has joined the competition, the Kaggle command line tool with your access data (we used version 2.2.5; it must know `kernels push --accelerator`), Python 3.13 (what we used; the option `-P` needs 3.11 at least) and `bash`. The GPU steps need two Tesla T4 (a Kaggle GPU session): about 16 hours of session for `c14` alone, about 25 for `c15`, the longest single notebook 5.4 hours. The weekly GPU quota of an account was 30 hours for us. The rest is CPU.

**Inputs:** the competition files (attached to the notebooks by Kaggle), the two fine-tuned weight files `ft_g0.ckpt` and `ft_g1.ckpt` (section 6; without them steps 7, 9, 10 and 11 cannot start), and the TabICLv2 checkpoint, which the package `tabicl` downloads from Hugging Face; `src/base_model.py` stops the run if its SHA-256 is another one.

Notebooks are named in the order `cpu`, `rb..` (draws 0 to 3 of the copies), `sd..` (draws 4 to 7), `end`. Each one reads the finished output of the ones before it. "Draw" below is the random seed of one full set of copies.

| Step | Notebook | Reads the output of | What it does | Output | Time | Hardware |
|---|---|---|---|---|---|---|
| 1 | `cpu` | - | features of every row for the models across tables, seeds 0 to 3; matrices for step 6 | `cache_cpu.zip`, 16 csv | 198 min, measured | CPU |
| 2 | `rbnn` | - | neural copies of G3 and G6, draws 0 to 3 | `gen2_out.zip` (122 MB) | 58 min, measured | 2 x T4 |
| 3 | `sdnn` | - | the same, draws 4 to 7 | `gen2_out.zip` (122 MB) | 57 min, measured | 2 x T4 |
| 4 | `rbself` | `rbnn` | all nine copies, row features, first pass and second pass with the original weights | `gen2_out.zip` (94 MB) | 64 min, measured | 2 x T4 |
| 5 | `sdself` | `sdnn` | the same, draws 4 to 7 | `gen2_out.zip` (94 MB) | 67 min, measured | 2 x T4 |
| 6 | `rbicl` | `cpu` | in-context features for the detector across tables | `gen2_out.zip` (167 MB) | 59 min, measured | 2 x T4 |
| 7 | `rbv` | `rbnn`, weights | model V, draws 0 to 3 | `gen2_out.zip` (108 MB) | 111 min, measured | 2 x T4 |
| 8 | `rbn` | `rbnn`, `rbself` | model N, draws 0 to 3 | `gen2_out.zip` (32 MB) | 296 min, measured | 2 x T4 |
| 9 | `rbw` | `rbnn`, `rbself`, weights | model W, draws 0 to 3 | `gen2_out.zip` (32 MB) | 324 min, measured | 2 x T4 |
| 10 | `sdv` | `sdnn`, weights | model V, draws 4 to 7 | `gen2_out.zip` (108 MB) | 109 min, measured | 2 x T4 |
| 11 | `sdw` | `sdnn`, `sdself`, weights | model W, draws 4 to 7 | `gen2_out.zip` (32 MB) | 298 min, measured | 2 x T4 |
| 12a | `end` | 1, 2, 4, 6, 7, 8, 9 | detector and naming model across tables, combination | `rb_c8.csv`, `rb_c10.csv`, `rb_c14.csv`, `rb_rep.csv`, `sha256.txt` | 100 min, from the log of `end8` (30 to 67 min on a laptop) | CPU |
| 12b | `end8` | the same and 5, 10, 11 | the same, and the file with eight draws | also `rb_c15.csv` | 102 min, measured | CPU |

"Measured" times are from the logs of the notebooks. The others are estimates. Waiting in Kaggle's queue comes on top: on 2026-12-26 it took from seconds to more than two hours. The run of `end8` first timed a small piece for 8 minutes; they are not counted. The last notebook sets `OMP_WAIT_POLICY=PASSIVE` and `GOMP_SPINCOUNT=0`: one of its steps starts 12 threads, and on the 4 processors of a Kaggle CPU session threads that spin while they wait block each other. Without the two settings the stage that holds this step had not finished after five hours; with them it took 79 minutes. They change the waiting, not the number of threads.

For `c14` alone skip steps 3, 5, 10, 11 and use `end`. `rb_c8.csv` and `rb_c10.csv` are two earlier files of ours, kept as a check.

**What the models are.** V: row features plus 25 more, fine-tuned weights. N: the same features, the reference enlarged by test rows that the first pass judged real, original weights. W: the inputs of N with the fine-tuned weights. The combination weighs V : N : W as 1 : 1 : 2.

**Commands.** In the folder of this file:

```bash
export KAGGLE_OWNER=<your Kaggle account>
export WEIGHTS=dataset:<account>/<name>       # step 0: where the two weight files are published, or notebook:<account>/<name>. [TO FILL: address]
bash run/make_notebooks.sh                    # builds 13 notebooks under kernels/, sends nothing; they hold your account name

bash run/notebooks.sh push cpu                # step 1
bash run/notebooks.sh push rbnn sdnn          # steps 2 and 3, two GPU sessions
bash run/notebooks.sh wait rbnn sdnn
bash run/notebooks.sh push rbself sdself      # steps 4 and 5
bash run/notebooks.sh wait rbself sdself cpu
bash run/notebooks.sh push rbv rbicl          # then, two at a time: rbw sdw, rbn sdv
bash run/notebooks.sh wait rbv rbicl
bash run/notebooks.sh push rbw sdw
bash run/notebooks.sh wait rbw sdw
bash run/notebooks.sh push rbn sdv
bash run/notebooks.sh wait rbn sdv
bash run/notebooks.sh push end8               # step 12
bash run/notebooks.sh wait end8               # -> out/end8/rb_c15.csv, rb_c14.csv, sha256.txt
```

**The weights.** `rbv`, `rbw`, `sdv` and `sdw` search all their inputs for `ft_g0.ckpt` and stop if it is not there. `WEIGHTS` puts the published source into their `kernel-metadata.json`: a dataset under `dataset_sources`, the output of a notebook under `kernel_sources`. Without `WEIGHTS` they expect a notebook `dal-gen2-ft` of your own account, that is the new weights of section 6. A dataset for the weights must hold these two files and nothing else: the GPU notebooks also unpack every `gen2_out.zip` that they find in their inputs, and with our stored parts (section 7) beside the weights they would find our finished files in their work folder, read them or skip the step that makes them, and report no error.

`wait` asks every three minutes and gives up after 15 hours per notebook (`LIMIT`, in minutes); the notebook goes on, and you can call `wait` again. After fetching it stops if a job ended with another code than 0, and prints the line `files in the output` of the log.

**Compare that line with this table before the next step.** It counts the files for every kind **and every draw** (`_s0` to `_s3` in the `rb..` notebooks, `_s4` to `_s7` in the `sd..` ones). There are 38 tables, 11 of them with a repaired copy. The very last line of a log is `done .. min`.

| Notebook | What must stand there for each of its four draws |
|---|---|
| `rbnn`, `sdnn` | `gen_nn_test_s<draw>`: 38 |
| `rbself`, `sdself` | `icl_gen2s0_test_s<draw>` (first pass): 38, `icl_gen2s2_test_s<draw>` (second pass): 38 |
| `rbv`, `sdv` | the same two, and `rep/icl_gen2s2_test_s<draw>`: 11 |
| `rbn`, `rbw`, `sdw` | `icl_gen2s2_test_s<draw>`: 38, `rep/icl_gen2s2_test_s<draw>`: 11 |
| `rbicl` | `icl_ssl_test_s<draw>`, `icl_rep_test_s<draw>`, `icl_cond_test_s<draw>`: 38 each |
| `cpu` | another line: `build exit 0 .. files 16` |
| `end`, `end8` | no count to check: they count their inputs themselves and stop if one is wrong |

All rows of the GPU notebooks were compared with the logs of our runs.

**Versions.** The CPU notebooks install the packages of `requirements/cpu.txt`. The GPU notebooks install `tabicl` only and take torch, numpy, pandas and the rest from the image of the day; nothing pins that image. Each log starts with two lines that name the versions: compare them with `requirements/kaggle_gpu.txt`.

**What the notebooks run inside** (for a reader who wants single steps; the paths are Linux paths of a Kaggle session):

```bash
python -P src/build_final.py part=cpu seeds=0,1,2,3                                       # cpu
python -P src/gen2_dump.py step=src mode=test seed=0                                      # rbnn: source rows of the copies
python -P src/gen_nn.py mode=test seed=0 n=2000                                           #       neural copies
python -P src/gen2_dump.py step=feat mode=test seed=0 n=600                               # rbself: copies and features
python -P src/icl_self.py mode=test seed=0 variants=s2                                    #         two passes
python -P src/gen2_dump.py step=feat mode=test seed=0 n=600 more=1                        # rbv
python -P src/icl_self.py mode=test seed=0 variants=s2 ft=<folder>/ft_g{}.ckpt
python -P src/gen2_dump.py step=feat mode=test seed=0 n=600 more=1 aug=<first pass> tf=0  # rbn, rbw: one third of the test rows (tf=0, 1, 2), joined by icl_merge.py
python -P src/repair.py step=feat mode=test seed=0 n=600 more=1 tables=T22                # the same for a table with a repaired copy
python -P src/repair.py split=T22                                                         # prints the column block of that repair
```

The folders come from three environment variables: `TT_DATA` (competition files), `TT_CACHE` (intermediate files), `TT_SUBS` (csv files). A step skips files that exist, so use an empty `TT_CACHE` for a rebuild.

## 5. What to expect from a rebuild

- **The combination step is exact.** From our stored parts (`MANIFEST.csv`, rows "stored part") the last notebook gives the uploaded `c14` byte for byte. Build the notebooks and put the seven zips into folders with exactly these names: `dal-rebuild-cpu/cache_cpu.zip` and `dal-gen2-rbnn`, `dal-gen2-rbself`, `dal-gen2-rbicl`, `dal-gen2-rbv`, `dal-gen2-rbn`, `dal-gen2-rbw`, each with its `gen2_out.zip`. Then, on a CPU with the packages of `requirements/cpu.txt` (30 to 43 min on a laptop):

  ```bash
  mkdir -p work result      # both empty; all four paths absolute, as in our run
  RB_I=<folder of the stored parts> RB_W="$PWD/result" RB_R="$PWD/work" RB_D=<folder of the competition files> RB_N=1 python kernels/rebuild_kernel/end/run.py
  sha256sum result/rb_c14.csv     # 61c4534d...84b0
  ```

  We made this run on 2026-12-26 from a copy of the folder you are reading, with the notebook built there (32 minutes, 4 to 6 GB of free memory). It gave the hash above, and `rb_rep.csv` (`c15r`) came out as `0759882b...b917`, also the wanted one. On 2026-12-27 we made it again with the last notebook as it is now (30 minutes): the same two hashes.

  `RB_N=1`: these parts hold the finished in-context features of the detector for all tables but one, so the zip of `rbicl` has one file per kind.
- **The steps before it are not exact to the last digit.** GPU sums differ between runs and machines. One more difference is known: the stored neural copies of `c14` were made when the order of equally frequent category levels still depended on the version of pandas. This was corrected on 2026-12-23 (`levels` in `src/replicas.py`), so in 14 tables (T02 T04 T05 T10 T11 T15 T17 T18 T23 T27 T30 T32 T35 T37) a rebuild trains its networks on other codes and gets other copies; in the other 24 tables the rebuilt neural copies equal the stored ones bit for bit.
- **How close it comes.** Notebook `rbicl`, rebuilt on 2026-12-27: the three in-context scores of the detector, averaged over the four draws, agree with the stored ones inside a table at 0.998 on the mean (rank correlation), lowest table 0.991. Notebook `rbself`, rebuilt from the competition files on 2026-12-26: rank correlation of P(real) with the stored scores inside a table 0.9987 on the mean, lowest table 0.992. Model V (`rbv`): 0.9987, lowest 0.993. Model N (`rbn`): 0.9893, lowest 0.948 (T27; the only value below 0.95), next 0.970. Model W (`rbw`): 0.9937, lowest 0.972. The mean of the three as it is used in the file (V + N + 2 W): 0.9953, lowest 0.983 (T24). In the eleven repaired tables the lowest value is 0.996 for V, 0.970 for N and 0.978 for W. Two of our own draws agree at 0.82 (`rbself`), 0.87 (V) and 0.86 (W), so a rebuild differs far less than another random draw. CPU part, rebuilt 2026-12-23: 0.974 or better. The limit that we fixed on 2026-12-24 for calling a rebuild good: the same bytes for the combination step, and inside every table a rank correlation with the stored file of at least 0.97 for the CPU part and 0.95 for the mean of the GPU models. We expect such a file to score within 0.002 of the uploaded one; that is an expectation, not a measurement. **The final files**, rebuilt on 2026-12-27 from the outputs of steps 1 to 11, rank correlation with the uploaded file inside a table: `c14`: column `synthetic` 0.9961 on the mean, lowest 0.988 (T27), columns G1 to G9 0.9987, lowest table 0.996 (T17); `c15`: `synthetic` 0.9974, lowest 0.992 (T24), G1 to G9 0.9991, lowest 0.997 (T04). (For a table, the G columns are averaged with weights: the number of rows that the uploaded file gives to each generator, over the quarter of the rows ranked most synthetic.) For `c15` this says less than it seems: the uploaded file was itself made with the outputs of `sdv` and `sdw`, so the draws 4 to 7 are the same files on both sides, and only the draws 0 to 3 and the steps after them were computed a second time. The rebuilt files were not uploaded, so their score is not known.
- **Compare two files:** `TT_DATA=<competition files> python -P check/cmp_final.py out/end8/rb_c14.csv <uploaded csv>`.
- `src/dann_dump.py` computes and writes its file as soon as it is imported. Run it, never import it.
- The number of CPU threads (`OMP_NUM_THREADS`) can change the last digits of `cpu` and `end`. Leave it unset.
- The notebook `cpu` that ran on 2026-12-23 carried earlier versions of ten modules. Only one difference could touch its result, the order of category levels named above; with the pandas version pinned there both versions give the same codes in all 38 tables. It was not run again, and the detector and the naming models across tables rest on its output.
- **The rebuilt file will not be the uploaded one byte for byte**, because of the GPU steps and the 14 tables above. Public scores of the uploaded files: 0.954 (`c14`), 0.955 (`c15`, `c16`), 0.956 (`c17`), 0.958 (`c19`). [TO FILL: private scores.]

## 6. The fine-tuned weights

`ft_g0.ckpt` and `ft_g1.ckpt` (110 MB each, SHA-256 in `MANIFEST.csv`) are an **input** of the route. Training stops after 90 minutes by the clock and its learning rate follows the clock, so a second run gives other weights. We never repeated this training with the same settings, so we cannot say how a file built with a second pair scores. Use the published files for the published score. [TO FILL: public address of the two files.]

They were made on 2026-12-22 and 23 by the two notebooks in `weights_as_run/`: `nn_run.py` (neural copies for the training, 85 min on two T4), then `ft_run.py` (features and training, 103 min; 4,748 and 4,774 steps). These carry the version of `src/` of those days; one module packed in `ft_run.py` (`icl_limix.py`, not used by the training) names a folder of our laptop. The text of `ft_run.py` also holds an option that would download LimiX-2; it did not run there (`ONLY` is `'ft'` in its third line), and the builder in `kernels/` no longer has it. To train new weights with the present code:

```bash
bash run/make_notebooks.sh weights
bash run/notebooks.sh push nn; bash run/notebooks.sh wait nn
bash run/notebooks.sh push ft; bash run/notebooks.sh wait ft      # -> ft_g0.ckpt (trained on tables with even numbers), ft_g1.ckpt (odd)
unset WEIGHTS; bash run/make_notebooks.sh                         # the route again, now with your own weights
```

A table is always scored with the weights that were not trained on it.

## 7. The large files

They are not in this folder; `MANIFEST.csv` lists them with size and SHA-256: the two weight files, the seven stored parts for the exact rebuild of `c14` and `c15r` (1.1 GB together), and the output of every notebook. [TO FILL: public addresses: the notebooks with their outputs, one dataset with the two weight files alone, another place for the stored parts.] The builders make private notebooks (`is_private`); to publish one, switch it to public on Kaggle. `python -P check/verify_manifest.py <folder>` tells which of them you have.

`cache_cpu.zip` holds rows of the competition tables as numbers (files `icl_in_*`): T36, draw 0, in the stored part, and all tables in the output of the notebook `cpu`. The step `rbicl` and the last notebook read them. The rules that we have do not say whether they may be passed on, so we do **not** put them into a public dataset; `cpu` makes them from the competition files (198 min, no GPU). [TO FILL: how the stored part is offered; the user decides.]

`c15` is written by the last notebook itself. Its exact inputs are therefore the outputs of the notebooks of steps 1 to 11, not the stored parts. The last step ran on them three times, each time in its own Kaggle session: `end8` as a copy with the thread settings of today (110 minutes), `end8` and `end` with older thread settings (643 and 623 minutes). All 26 csv files of the two runs of `end8`, `rb_c15.csv` among them, are equal byte for byte, and so are the 25 files that `end` writes. Its files: `rb_c14.csv` `13f7dcd11dc33bbe55f2e2197932cbe0b999e596a2a2ce5ed453324eb4fca307`, `rb_rep.csv` `8bcdde5c78da991a53db7c479fb3327690a39d0de8058e677968a63fc8cc4c46`, `rb_c15.csv` `88fab671f5c35996b385a67593a10c72219d25db0c91f9a559fd44f05c7a1b3b`.

## 8. What was checked in this folder, 2026-12-26

- **Modules.** A script followed every import from the commands of the route and of section 6, with the options that the code itself sets: 40 modules are needed, all 40 are in `src/`, none is there without need. An earlier version of this folder lacked `feats_sib.py`, and its last notebook would have stopped there. 18 modules of our working folder are not here: they belong to options and parts that no command of the route uses (ten feature modules named in `src/b2.py`, one model named in `src/icl_self.py`, five scripts named in `src/build_final.py`, two others).
- **Notebooks.** `run/make_notebooks.sh` builds 13 notebooks. Outside the packed `src/`, the text of `cpu`, `end` and `end8` is the same as that of the notebooks in our working folder; that of the ten GPU notebooks is the same but for one option that is cut out here (a download of LimiX-2, which no notebook of the route used). The packed modules are byte copies, but for the description of `repair.py` (same code) and the ten modules of `cpu` (section 5). The metadata differ in the account name only.
- **The step that needs `feats_sib.py`**, with the code packed in the notebook `end` built here: the detector features of all 38 tables load from the stored part; the sibling features of T14, computed anew, equal the stored ones in every value; the detector scores of the 652 test rows of T14 (one seed of four) have rank correlation 0.99999 with the ones behind `c14`, largest difference 0.007 on a scale of 0 to 1.
- **The whole last step** (`end`), run from a copy of this folder on the stored parts, on 2026-12-26 after the points above and again on 2026-12-27 after the change of the thread settings: `rb_c14.csv` and `rb_rep.csv` have the SHA-256 of `c14` and `c15r`; the two older files that it writes on the way, `rb_c8.csv` and `rb_c10.csv`, are equal to the ones we uploaded on 2026-12-23 and 2026-12-24. All byte for byte.
- **Earlier, with the same modules:** last step from stored scores gives `c15r` byte for byte; the five cross-table models of seed 0 against the stored csv: two equal byte for byte, three with the same ranks (our run used two threads); features and copies of T14 and T36, and the repaired inputs of T36 and T38, equal the stored arrays.
- **`run/notebooks.sh`** was tried with a stand-in for the command line tool only: finished, finished with a warning after the status, failed, no answer, a job with an error, time limit. Never against Kaggle from here.
- The seven stored parts agree with `MANIFEST.csv`.
- **Three runs of the last step on Kaggle**, 2026-12-27: `end` once and `end8` twice, on the same outputs of the steps before them; every file that two of them write has the same SHA-256.
- **`c15` from its parts**, 2026-12-27, in our working folder: a second run of the last two modules (`cross_name.py`, `gen2_post.py`) on the stored scores gives the SHA-256 of the uploaded file, and all 304 score files of the draws 4 to 7 are byte for byte the outputs of the notebooks `sdv` and `sdw`.
- **The last notebook on Kaggle**, 2026-12-27: `end8` ran there to the end as a copy from our working folder that first timed a small piece; without that piece its text is, line by line, the one that `make_end.py` gives now.
- **Not checked:** the whole of `end8` built from this folder, any GPU step from it, new weights, a second run of `cpu`.
