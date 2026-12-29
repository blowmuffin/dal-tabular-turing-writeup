# Telling real rows from synthetic ones, and naming the generator

**Dal Tabular Turing Test (Kaggle, December 2026): full write-up of our solution**

| | Public board | Private board |
|---|---|---|
| Final file (`c20`) | **0.960** | **0.955** |
| Rank | 42 of 295 | 43 |
| Best team | 0.993 | 0.991 |
| Constant prediction | 0.5 | 0.5 |

Scores in this text are the values of the Kaggle API rounded to three decimals. The site cuts the digits off instead, so it shows 0.959 for the final file.

This is not a winning solution. It is a complete account of one that went from 0.608 to 0.960 in thirteen days, with one idea that added 0.06 in a day, a private score that stays within 0.007 of the public one, and an honest list of what failed and what we still cannot explain.

**Contents:** [1 The task](#1-the-task) · [2 The data](#2-the-data) · [3 What the generators leave behind](#3-what-the-generators-leave-behind) · [4 The idea](#4-the-idea-copy-the-generators) · [5 The method](#5-the-method-step-by-step) · [6 Repaired copies](#6-repaired-copies) · [7 Validation](#7-validation) · [8 Results](#8-results) · [9 What did not work](#9-what-did-not-work) · [10 Where the remaining loss is](#10-where-the-remaining-loss-is) · [11 Lessons](#11-lessons) · [12 Limits and disclosures](#12-limits-and-disclosures) · [13 Models, compute, reproduction](#13-models-compute-reproduction) · [14 Questions raised in the discussion](#14-questions-raised-in-the-discussion)

![All uploads](figures/fig01_scores.png)

---

## 1. The task

There are 38 anonymized tables, `T01` to `T38`. Each test table mixes real rows with synthetic rows made by up to nine generators, `G1` to `G9`. A generator name means the same method in every table. For each of the 71,118 test rows we submit ten numbers: `synthetic` (is the row generated?) and one score per generator.

```mermaid
flowchart LR
    R["Real rows<br/>of one table"] --> G["Nine hidden generators<br/>G1 ... G9"]
    G --> S["Synthetic rows"]
    R --> T["Test file of the table<br/>real + synthetic, shuffled"]
    S --> T
    T --> P["Our file: for every row<br/>synthetic, G1 ... G9"]
```

**The score** is a mean over *pairs*. A pair is one generator in one table. For each pair present in the test file:

- **Detection AUC**: `synthetic` must rank that generator's rows above the real rows of the same table.
- **Naming AUC**: the generator's own column must rank its rows above the *other synthetic* rows of the same table.

The pair's score is the mean of the two, and every pair weighs the same.

```mermaid
flowchart TB
    subgraph one["One pair: generator G4 in table T22"]
        D["Detection AUC<br/>G4 rows against real rows of T22<br/>read from column synthetic"]
        N["Naming AUC<br/>G4 rows against the other synthetic rows of T22<br/>read from column G4"]
    end
    D --> M["0.5 x detection + 0.5 x naming"]
    N --> M
    M --> F["Final score = mean over all pairs in the test files"]
```

Three consequences shaped everything that followed:

1. **Only the order inside a table counts.** A score does not have to mean the same thing in two tables.
2. **A small table with a rare generator weighs as much as a large one.** Thirty rows can be worth as much as three thousand.
3. **Naming is judged among synthetic rows only.** A generator column may be wrong about real rows at no cost.

## 2. The data

![Tables, columns, labels](figures/fig04_data.png)

- **Training files:** 94,993 real rows and 2,000 labeled synthetic rows. The labeled rows are 40 pairs of 50 rows each. Six tables have no labeled synthetic row at all.
- **Test files:** 71,118 rows without labels.
- Numeric columns are standardized and rounded to six decimals. Categories are replaced by codes, and rare ones are merged.
- The tables are small and mixed: 10 to 30 columns, from under 1,000 to nearly 9,000 real rows.

The central difficulty is in the right panel. Nine generators times 38 tables gives 342 possible pairs, and labels exist for 40. By our estimate about 200 pairs occur in the test files. **Most generators must be recognised in tables where we have never seen a labeled row of them.**

Only the competition files were used. No external data, no matching of tables to public sources, no hand labels. Row ids and the order of the rows are not used as information.

## 3. What the generators leave behind

To identify the generators we measured what each one does to a table, using the 2,000 labeled rows. Each bar below compares a generator's rows with held-out real rows described in the same way.

![Fingerprints of the nine generators](figures/fig05_fingerprints.png)

| Generator | What its rows show | Family we inferred |
|---|---|---|
| G1 | real values reused cell by cell, dependence between numeric columns kept | rank swapping of near values |
| G2 | half of the dependence between columns is gone, values are real | two real rows joined at a fixed block of columns |
| G3 | tails shrink to a quarter, common categories over-used | variational autoencoder (TVAE) |
| G4 | real values reused, dependence kept, also between categories | sequential decision trees |
| G5 | new values between real ones, rows *more* predictable than real rows (from our logs, not in the figure) | SMOTE (interpolation between neighbours) |
| G6 | ten times the real mass in the tails, rows pile up at fixed limits | diffusion model with some diverged samples |
| G7 | all dependence weakened evenly | latent-class mixture |
| G8 | columns independent, spikes of the real columns smoothed away | independent histograms |
| G9 | columns independent, spikes kept | noisy pairwise marginals (a differentially private method) |

These are inferences from fit to the labeled rows. We never saw the organizers' code.

Two of these traces, seen directly:

![G6 and G3](figures/fig06_marginals.png)

And the generator that mattered most for the last third of the work, G2. It takes one real row, and overwrites a block of columns with the values of a second real row. The block is the same for the whole table and holds about 40 % of the columns:

![G2 joins two real rows](figures/fig07_g2_splice.png)

Every value in such a row is real, and every column on its own looks perfect. Only the link between the block and the rest is broken.

## 4. The idea: copy the generators

For the first six days we did what most teams do: describe each row with features and train models *across tables* on the 2,000 labeled rows. That reached 0.874 and stopped.

A measurement on 12-22 showed why. In 12 tables we let a model tell two of our own stand-in generators apart inside a table, with 10, 40, 160 and 500 labeled rows per generator. Naming AUC went 0.769, 0.824, 0.896, 0.942. **The information was in the rows. What was missing was labels.**

So we made labels. For each of the nine generators we wrote our own version of the family we had inferred, fitted it on the real rows of every table, and used its output as labeled training rows for that table.

```mermaid
flowchart LR
    subgraph before["Until 12-21: describe the rows"]
        A1["2,000 labeled rows<br/>from 40 pairs"] --> A2["Model across tables"]
        A2 --> A3["Must transfer to a pair<br/>it has never seen"]
    end
    subgraph after["From 12-22: copy the generators"]
        B1["Real rows of one table"] --> B2["Our copies of G1 ... G9<br/>for this table"]
        B2 --> B3["Thousands of labeled rows<br/>for all nine generators"]
        B3 --> B4["Classifier inside the table"]
    end
```

Without one organizer label as model input, copies of all nine generators named rows inside a table at an AUC of 0.88, on the nine labeled pairs that share a table with another labeled generator. The cross-table model stood at 0.745 on the same test. The public score went from 0.874 to 0.929 that day and to 0.934 with four random draws of the copies.

The labels still had a part: they chose which kind of copy stands for which generator, and in three tables they set one parameter of a copy (section 6).

| Generator | Our copy |
|---|---|
| G1 | near ranks swapped in the numeric columns, some categories redrawn |
| G2 | two real rows joined; a block of round(0.4 x columns) columns comes from the second row |
| G3 | TVAE, our own code |
| G4 | sequential decision trees, 20 rows per leaf |
| G5 | SMOTE with 5 neighbours |
| G6 | Gaussian diffusion on normal scores; 20 % of its rows made as diverged samples |
| G7 | latent-class mixture, 15 classes |
| G8 | independent histograms, 40 bins of equal width |
| G9 | tree of noisy pairwise marginals, 20 quantile bins |

**One rule makes this work.** A copy is fitted on real rows, so it sits close to exactly those rows. If the same rows also serve as the "real" class, every real *test* row looks different from them, and the classifier learns the wrong thing. We therefore cut the real rows into two halves:

![Disjoint halves](figures/fig10_halves.png)

## 5. The method, step by step

![The route of the final file](figures/fig08_pipeline.png)

### Step 1: row features and a detector across tables

Every row is described against the real rows of its table, always leaving out the row's own fold. The features mean the same in every table:

- **exact values**: does this value occur in the real rows, how often;
- **distances** to the nearest real rows;
- **conditional fit**: how well each value is predicted by the rest of its row;
- **digit habits** and positions on the number grid of a column;
- **normal scores** under a Gaussian copula;
- **sibling features**: a real table often holds several rows of one entity, and they share rare values exactly. A generated row seldom has such a partner;
- scores of detectors trained on **corrupted copies** of real rows;
- answers of **TabICLv2** used as an in-context model.

A LightGBM model and a logistic regression are trained on these across tables. An earlier form of this stage, without the digit habits and without TabICLv2, scored 0.874. In the final file it survives as one of the terms of `synthetic`.

### Step 2: copies inside each table

For each table and each random draw: split the real rows in two halves, fit the nine copies on one half, make 600 rows per copy, describe everything against the other half (29 row features and the raw columns, later 25 further features). Then the halves change places. The final file averages four draws, and eight for two of its three models.

Two settings of the copies are estimated by code from the unlabeled test file of the table: the column block of G2 and the number grid of a column.

### Step 3: a reader inside each table, with self-training

[TabICLv2](https://github.com/soda-inria/tabicl) is a pretrained model that reads a labeled table as *context* and predicts for new rows without being trained on them. It receives the real half and the nine copies as context and returns ten probabilities for every test row: real, G1, ..., G9.

Then it reads again, with help from the test file itself:

```mermaid
flowchart LR
    C["Context:<br/>real half + nine copies"] --> M["TabICLv2"]
    M --> P["10 probabilities<br/>per test row"]
    P --> Q{"One class<br/>above 0.5?"}
    Q -- yes --> J["Row joins the context<br/>with that class<br/>(three folds: never in the<br/>context that scores it)"]
    J --> M
    Q -- no --> K["Row stays unlabeled"]
```

This uses true generated rows, not only our imitations of them, and lifted detection from 0.91 to 0.93 on our labeled rows.

Three versions of the reader are averaged:

| Model | Inputs | Weights | Counts |
|---|---|---|---|
| V | 25 further row features | fine-tuned | once |
| N | same, and test rows judged real join the reference | original | once |
| W | inputs of N | fine-tuned | twice |

**Fine-tuning.** TabICLv2 was trained further on tasks built from real rows and our copies, across many tables. There are two sets of weights, one from the even-numbered tables and one from the odd-numbered, and a table is always read by the set that never saw it. No test row and no organizer label is a training example. The first file with these weights scored 0.943 after 0.934; it also carried a larger weight of the reader in `synthetic` and a new form of the G columns.

### Step 4: naming across tables

A linear model with nine classes on 64 features that are comparable between tables. It is trained on the 2,000 labeled rows plus about 8,800 test rows that step 3 names with a probability of at least 0.7. Every pair counts as at most 50 rows and every generator the same. The tables of the rows being scored are left out of its training. It sees what a generator looks like in *other* tables, which the in-table reader cannot. The organizers confirmed on 12-23 that rows of all 38 tables may be used together.

### Step 5: combination inside each table

- **Which generators are in this table?** An EM algorithm estimates the share of every generator among the test rows. The weight of a generator then follows the evidence for its presence, but never falls to zero: in `synthetic` a generator without any evidence keeps 0.52 of the full weight, and 0.76 (G1, G4, G5) or 0.66 (G6) where EM is known to miss true rows. "EM finds none" is no proof of absence.
- **How many real rows?** A standardized integer column reveals the number of rows N it was standardized on. We take real training plus real test rows as 0.75 N; that factor is inferred, not given. The value is used only where one N stands out with a posterior of at least 0.9, which is so in 21 tables. The other 17 keep the EM estimate.
- **G columns** = (model of step 4)^0.2 x the reader's posterior among the nine generators.
- **`synthetic`** = rank term of the detector (step 1) + 3 x rank term of the reader (step 3) + a small term for broken exact relations between columns. A rank term is -log(1.001 - rank inside the table).

### Steps 6 and 7: tree models on 432,000 copies per table

Copies are free, so a table can have as many training rows as we like.

**Step 6 (`c16`, `c17`).** A LightGBM model with nine classes is trained on copies of the table: 36,000 rows in `c16`, 432,000 in `c17` (for the two neural copies, G3 and G6, these are repeated draws from 16,000 different rows). Its features are built to tell two generators apart: for each cell, how much more likely it is given the cells before it than alone, the same for the 25 strongest column pairs, and six log densities. The log ratio of a generator against the other eight, times 0.5, is added to the log odds of its G column. `synthetic` does not change.

**Step 7 (`c19`).** A late finding: seven groups of row features from step 1, which had stopped helping the models trained on 2,000 labeled rows, helped again in a model with hundreds of thousands of rows. `c19` starts from `c15`, not from `c17`. It puts the nine-class model with these features into the G columns (weight 0.5, in place of the one of `c17`), and adds a **ten-class model** (nine generators and real rows) to `synthetic` as a rank term of weight 1. Measured on labeled rows: naming +0.0009, detection +0.0012 to +0.0025. The features were chosen on the same labeled pairs, so the true gain is probably smaller. Public score 0.959.

### The last file, `c20`

Two more terms in `synthetic`, in 14 tables. The G columns are identical to `c19`.

1. Three tables have *sibling tables*, other tables of the competition with the same kind of rows (T36 with T06 and T23, T23 with T36 and T06, T17 with T09). The sibling's real training rows, and its test rows judged real, serve as a second reference for the row features of the ten-class model.
2. G1, G2 and G4 reuse real values. We infer that they draw on the same hidden source rows, so that their rows share exact values with each other. Labeled rows of these generators are used as known partners for test rows, in 12 tables. The blind review found this shown in some tables and not in others.

A third term (set features of the test file) was taken out after a blind review, because it had missed its own mark and moved all 38 tables.

On labeled rows `c20` gains +0.0031 in detection on the 35 pairs that occur in the test (+0.0028 without T36). **`c20` was never rebuilt from scratch, and its two terms are not in the code of this repository**, which ends at `c19`.

## 6. Repaired copies

A wrong copy is silent. If our G2 for a table joins rows at the wrong block of columns, no test row looks like it. The true G2 rows are called real or given to another generator, and nothing in the output looks unusual.

```mermaid
flowchart LR
    W["Copy of G2 with<br/>the wrong block"] --> X["No test row resembles it"]
    X --> Y["EM finds 0 rows of G2"]
    Y --> Z["True G2 rows are called real<br/>or named as another generator"]
    Z --> L["Detection and naming of the<br/>pair are lost, and nothing<br/>in the file shows it"]
```

Finding these cases took the score **from 0.948 to 0.954** (0.955 with more draws), the largest gain after the fine-tuning. Eleven tables were repaired.

| Table | Repair | Found from | How sure |
|---|---|---|---|
| T22 | G2 block of 4 columns | its 50 labeled G2 rows | naming of these rows 0.90 to 0.99, detection 0.69 to 0.80 |
| T06 | G2 block of 4 columns | its 50 labeled G2 rows | naming 0.82 to 0.96 |
| T38 | G9 with 100 bins and less noise (e = 7, k = 3) | labeled G9 rows of five tables | naming 0.81 to 0.92 |
| T21, T23, T36 | G2 block | unlabeled test rows, search by likelihood | a second rule, written afterwards and without pairs of rows or labels, finds exactly the same block. T36 failed its first test and was accepted on two later ones |
| T30 | G2 block of 7 columns | unlabeled test rows | the second rule agrees on six of seven columns |
| T17 | G2 block of 6 columns | unlabeled test rows | **not proven** |
| T35 | G2 block of 10 columns | unlabeled test rows | G2 rows are there, their block is uncertain |
| T03, T13 | G9 with 100 bins and much less noise (e = 40, k = 3) | unlabeled test rows | no label proves it: used on half of the draws only |

Our G9 copy adds noise to its counts, less in larger tables: the noise budget is epsilon = e x (real rows per column / 150)^k, and a larger epsilon means less noise. Everywhere else e = 0.8 and k = 2.

The second rule is one script for all 38 tables. It was written by someone who knew the blocks in use, so it is a check and not an independent discovery. It does not find the block of T22, and it called only 16 of 23 made-up files with G2, so its silence proves little.

Two safeguards:

- **Made-up files.** A higher likelihood for "G2 with block X" means nothing alone, because right copies show gains just as large. Every search was compared with test files we built ourselves from held-out real rows and our own copies, with and without G2, where the answer is known.
- **Half of the draws.** The two newest repairs that rest on likelihood alone (T03, T13) are used on half of the random draws. A right repair then keeps most of its gain (0.67 to 0.92 of it, measured) and a wrong one costs far less (a mean loss of 0.0017 per pair against 0.0110).

## 7. Validation

```mermaid
flowchart TB
    subgraph tests["Three ways of judging a change"]
        V1["Pseudo-test per table<br/>40 % of real rows held out,<br/>mixed with the labeled synthetic rows"]
        V2["Leave-table-out<br/>cross-table models are judged<br/>on a table they never trained on"]
        V3["Made-up files<br/>held-out real rows + our own copies,<br/>the answer is known"]
    end
    tests --> G["Paired comparison per pair,<br/>bootstrap over tables"]
    G --> K{"Passes the mark<br/>written before the run?"}
    K -- yes --> A["Adopt"]
    K -- no --> B["Park, and log why"]
```

- **A mark before every run.** Each idea got a number, written down before the test, that decided whether it was taken. 277 ideas were logged. Most failed.
- **Paired comparisons.** With 50 rows per pair, a single AUC has a standard error of 0.02 to 0.04. Two runs are compared pair by pair, with a bootstrap over tables.
- **A written prediction before every upload.** After the first three uploads the prediction was never more than 0.006 from the public score.
- **Blind reviews.** Before a file was proposed as a final, a fresh reviewer saw the evidence but not our conclusion. Eleven such reviews were run; one removed a term from the last file.
- **Not every part passed alone.** The double weight of W, the presence weights and the naming model of step 4 each missed their own mark when tested alone. They entered in bundles that had a mark of their own and passed it. The factor 3 in `synthetic` was first rejected and taken after a second test. The weights of the combination and the kinds of the copies were chosen on the labeled rows.
- **The public board** was used to calibrate the local estimate and to choose between complete files. No block, setting or weight was set from it.

![Predictions and results](figures/fig12_predictions.png)

One deliberate "measurement" upload split the score of the old method into its two halves: at 0.869 the detection half was 0.904 and the naming half 0.834. That told us where to work.

## 8. Results

![What each stage added](figures/fig09_steps.png)

| Stage | File | Public | Private |
|---|---|---|---|
| Row features, models across tables | `b2_det_sib_rel_bag7` | 0.874 | 0.869 |
| Copies + TabICLv2 inside each table | `c3` | 0.934 | 0.930 |
| Fine-tuned reader, models V, N, W; presence weights; reader counts 3 x | `c8` | 0.947 | 0.943 |
| Naming across tables; real share from the population size | `c10` | 0.948 | 0.945 |
| Repaired copies in eleven tables; eight draws | `c15` | 0.955 | 0.951 |
| Tree models on 432,000 copies | `c17` | 0.956 | 0.952 |
| Old row features in those models, ten-class term (on `c15`) | `c19` | 0.959 | 0.955 |
| Two detection terms | `c20` | 0.960 | 0.955 |

**The private score follows the public one.** Over all 28 uploads the order is almost the same on both boards. The gap was never larger than 0.0073, and it was 0.003 to 0.004 on every file from 12-22 on. Thirteen days of tuning did not widen it.

![Public against private](figures/fig02_public_private.png)

**By generator**, before and after the change of method:

![By generator](figures/fig11_by_generator.png)

The largest gains came for the generators that the cross-table models could hardly see: G1, G4 and G5 in detection (they reuse or interpolate real values), G2 and G7 in naming.

**Against the field:**

![Leaderboard](figures/fig03_leaderboard.png)

## 9. What did not work

A selection, each tested against a written mark:

- **Other pretrained in-context models as extra members**: LimiX-2, Kumo and Mitra-v2. Mitra-v2 beat the original TabICLv2 weights, but beside the fine-tuned ones it lowered the mean.
- **More fine-tuning**: longer runs, more varied tasks, tables of random column subsets, a ranking loss. No gain.
- **Further G2 searches** in the remaining tables, with one blind block, five blocks or no block.
- **Other settings of the copies for all tables**: bin widths of G8, leaf sizes of G4, finer bins of G9 (better in three tables only).
- **A context of its own for each group of similar test rows**: worse by 0.009 on the weakest pairs.
- **A context that asks only "real or this one generator"** for G1, G4, G5.
- **Exact relations between numeric columns as reader inputs**: a gain of 0.006 that came entirely from one table (T22). Without it, nothing.
- **Trusting scores on held-out copies.** Once the reader was tuned on copies, a better score on held-out copies no longer meant a better score on true rows. This is why more fine-tuning failed.
- **Virtual tables** (column subsets as extra training tables for the cross-table models), fingerprints of whole sets of rows, positive-unlabeled terms on the test file: small or no gains.

Nothing that failed was deleted from the log. Each entry says why it failed, so that it can be tried again when the setting changes. Two of our best parts were ideas that had been closed too early (section 11).

## 10. Where the remaining loss is

The best teams reached 0.99. We ended at 0.96. From the model's own probabilities on the test rows we estimated the loss of `c19` at 0.037. The boards say 0.041 (public) and 0.045 (private), so this estimate is somewhat optimistic. Its split:

- **more in naming (0.022) than in detection (0.015)**;
- naming is weakest for **G7, G9 and G8**, detection for **G1 and G5** (right panel of the figure in section 8);
- detection is weakest in tables with 15 or fewer columns; **tables with 12 or fewer columns hold half of the loss**, and pairs with fewer than 30 test rows hold 43 %;
- five tables alone (T06, T17, T23, T36, T31) hold more loss than a 0.991 solution has in total.

We do not know what the leading teams did. Our last review judged that a stronger row reader alone would not close the gap, and that either some of our beliefs about a generator are wrong in a way our tests cannot see, or there is a source of information we did not find. Both are suppositions.

## 11. Lessons

1. **Identify the process, then copy it.** Describing rows gave 0.874. Imitating the generators gave 0.93 in one day. When the data come from a process you can imitate, imitate it.
2. **Ask whether you lack information or labels.** A learning curve inside one table answered that in an hour, and pointed at the answer.
3. **Never use the source rows of a copy as the real class.** Split the real rows into disjoint halves.
4. **A wrong belief is invisible in the output.** Test each belief against made-up data where the answer is known, not against a likelihood alone.
5. **Close the test, not the idea.** In-context models and generator copies were both tried in the first two days, across tables, and closed. Inside a table they became the method. That cost about five days.
6. **Validation must contain exactly what the file contains, and every gain is printed with and without the table that moves most.** An apparent gain of 0.006 was one table.
7. **A proxy across tables does not judge a per-table quantity.** A naming gain of 0.0030 across tables was 0.0009 inside tables.
8. **Features that fail with 2,000 rows can work with 432,000.** Ask again when the amount of training data changes.
9. **Small proxy gains shrink.** Before the copies, proxy gains under 0.01 did not reach the board. Later, gains of about 0.002 showed at about half their size, and steps below that could not be decided locally.
10. **A model tuned on imitations must be judged on the real thing.** Scores on held-out copies stopped predicting scores on true rows.
11. **Write the mark first, and say so when you break it.** We did break some (section 12).

## 12. Limits and disclosures

- **The generator families are inferred.** A generator that differs from our copy in one table stays invisible unless its rows show it.
- **One rule was worded after looking at single test rows.** The G2 blocks of T17 and T30 come from a rule that uses pairs of test rows sharing rare values. It is code, the same for all tables, and labels no row. But we wrote it after looking at a few such pairs of test rows. By our upper estimate both repairs together are worth at most 0.0008 of the score. We did not ask the organizers whether this is allowed.
- **Some marks were changed or not followed** for the repairs of T21, T23, T30, T35 and T36, and for the eight draws of `c15`. Each case is recorded with its reason.
- **Small gains are uncertain.** The same 40 labeled pairs were used many times; `c16` was the best of about 45 signals tried on them. The last steps (`c16`, `c17`, `c20`) are each about as large as the chance difference of two similar files (0.0004 to 0.0008).
- **Known defects left in.** The search for G2's block can stop at a worse block: in T01 this happened in four of eight draws, in T11 in two, in T34 in one.
- **`c20` had no mark written beforehand.** On all 40 labeled pairs one table (T36) carries more than half of its measured gain; on the 35 pairs that occur in the test the gain is +0.0031, and +0.0028 without T36.
- **One surprise we cannot explain:** `c14` scored 0.954 against a prediction of 0.951.
- **Reproduction is not bit-exact.** The fine-tuned weights stopped training by the clock, so a new run gives other weights; a file made with new weights was never tested. Rebuilt from the competition files with the stored weights, `c14` agrees with the uploaded file at a rank correlation of at least 0.988 in every table, `c15` at 0.992, and `c19` at 0.993 for `synthetic` (its lowest single G column: 0.960). The final file `c20` was not rebuilt.
- The method is **transductive**: it reads the unlabeled test rows of a table together. The organizers confirmed that statistics, unsupervised models and pseudo-labels on test rows are allowed (12-22), and the joint use of all 38 tables (12-23).

## 13. Models, compute, reproduction

- **One pretrained model**: TabICLv2 (`tabicl` 2.2.1, checkpoints of 2026-02-12, BSD-3-Clause), and weights we fine-tuned from it on our own copies. Everything else is LightGBM, scikit-learn and our own generator code (the TVAE and the diffusion model are written in PyTorch).
- **Hardware**: a laptop with an RTX 4050 (6 GB) and 15.6 GB of memory, and free Kaggle notebooks with T4 GPUs.
- **Cost of a full rebuild**: about 25 hours of Kaggle GPU sessions for `c15`, plus eight CPU notebooks of 1.5 to 2 hours for `c19`.
- **Size of the work**: 28 uploads in 13 days, 277 logged ideas, 57 written lessons, 11 blind reviews.
- `scripts/make_figures.py` draws the figures from the competition files, the public leaderboard and numbers copied from our logs. The competition data are not in this repository.
- **Code:** [`code/`](code/) holds the modules, notebook builders and finder scripts behind the files `c14` to `c19`, with its own `README.md` (how to run it) and `WRITEUP.md` (the longer, drier method text). Both are drafts of 12-27 with a few open places marked `TO FILL`. The two terms of `c20` are not in it. The two fine-tuned weight files (110 MB each) are not in this repository; their SHA-256 hashes stand in `code/LICENSE_NOTES.md`.

## 14. Questions raised in the discussion

**How do you know a copy is right, and not just better on the leaderboard?** No block or setting was chosen on the leaderboard. Three checks were used. Where a table had labeled rows of the generator, they were measured directly: in T22 the naming of the labeled G2 rows went from 0.90 to 0.99 with the right block. Where it had none, we built test files ourselves from held-out real rows and our own copies, with and without the generator, so the answer was known; a likelihood gain counted only if it beat those files, because right copies show gains just as large as wrong ones. Third, a second rule, written later and without labels, had to find the same block. This is not proof everywhere: T17 is not proven, and in T35 the G2 rows are there but their exact block is uncertain (section 6).

**Would fewer, better-checked copies beat a much larger set?** In our numbers validity mattered far more than volume. Repairing the copies in eleven tables was worth about 0.006. Going from 36,000 to 432,000 rows per table was worth about 0.001. More rows from a wrong copy teach the wrong thing with more confidence, and nothing in the output shows it. The large sets paid off only after the copies were repaired.

**Should a copy look real, or keep the generator's artifacts?** Keep the artifacts. The aim is a copy that makes the same mistakes as the generator, not one that looks like real data. Our G6 copy got better when 20 % of its rows were made as diverged samples on purpose, because the true G6 piles rows up at fixed limits; a cleaner diffusion model was a worse copy. (LimiX-2 is not a generator here. It was a second reader of the same copies, so its result says nothing about realism.)

**What a higher-placed team did differently.** The 22nd-placed team (0.979 private) used the same core idea and compared notes in the discussion. Their description, which we have not tested: an adversarial random forest for G7 (a classifier could hardly tell their copies from the labeled rows, AUC about 0.57), short CTGAN runs for G8, uniform draws inside about 64 quantile bins for G9, exact relations that also cover ratios and means over a hidden whole-number count, and separate "real against one generator" models added to the ten-class one. We tried none of the first four. G7, G8 and G9 are exactly our three weakest generators in naming, so the copies of these three are the first place to look for our gap. They found the same G2 blocks as we did in T21, T23 and T36.

### Timeline

```mermaid
timeline
    title Thirteen days
    12-16 : First upload 0.608 : Row features, 0.797
    12-17 to 12-19 : Conditional fit, corruption detectors, seed bagging : 0.870
    12-21 : Sibling and relation terms : 0.874
    12-22 : Copies of the generators + TabICLv2 inside each table : 0.934
    12-23 to 12-24 : Fine-tuned reader, EM shares, naming across tables : 0.948
    12-25 to 12-26 : Repaired copies in eleven tables : 0.955
    12-27 to 12-28 : Tree models on 432,000 copies, old features return : 0.960
```

### Words used

| Word | Meaning |
|---|---|
| pair | one generator in one table |
| copy | our own version of a generator, fitted on real rows of one table |
| draw | one full set of copies with its own random seed |
| block | the columns that G2 takes from its second source row |
| mark | a number written before a test that decides whether a change is taken |
| made-up file | a test file we built from held-out real rows and our copies, so the answer is known |
| detection | AUC of `synthetic` for one pair |
| naming | AUC of a generator's own column for one pair |
