# HRS data

This folder holds the two datasets of the application. **They are not part of the
repository.** They contain person-level data of the Health and Retirement Study
(HRS), which are subject to the HRS conditions of use. Git ignores everything in
this folder except this README. Do not commit, share or publish the files.

| File | Setting | Persons | Rows | How to get it |
|---|---|---|---|---|
| `HRS_long.csv` | First | 656 | 3,280 | Replication files of Ahrens et al. (2026), step 1 |
| `HRS_long_never_hosp.csv` | Second (main specification) | 2,638 | 13,190 | `prepare_data.py`, step 2 |

## Step 1: `HRS_long.csv`

Take the file unchanged from the replication files of Ahrens et al. (2026) and place
it here. It is the base sample of the first setting: persons who were first
hospitalized in waves 8–11, observed in waves 7–11.

It equals the RAND HRS panel of Dobkin et al. (2018) with this filter:

```
age_hosp < 60 & obs_prehosp == 1 & first_hosp in {8, 9, 10, 11}
& wave in [7, 11] & present in all 5 of those waves
```

## Step 2: `HRS_long_never_hosp.csv`

1. Download the replication kit of Dobkin et al. (2018) from openICPSR, project 116186
   (<https://doi.org/10.3886/E116186V1>). An openICPSR account is needed.
2. Place it in `applications/dobkin/replication/` (ignored by git), so that the raw
   panel is at `replication/Replication-Kit/HRS/Data/HRS_long.dta`. The kit's own Stata
   programs, including `HRS_D-Data-Clean.do`, which defines the variables of the filter,
   are in `replication/Replication-Kit/HRS/Programs/`.
3. Run from the repository root:

   ```bash
   uv run python applications/dobkin/prepare_data.py
   ```

The script first checks that `HRS_long.csv` contains the same persons as the filtered
panel. It then adds 1,982 persons without a hospitalization in any HRS wave who are
younger than 60 in wave 7 and present in all of waves 7–11.

## Check the files

```bash
sha256sum applications/dobkin/data/*.csv
```

```
1a3bd89fafa13f817e8c8507867cba32eff8522764dbd97d4c5e92bfbfb16cc3  HRS_long.csv
30fa1555f7ec10e70b1ba8933cfa091b3e300fa7aee807a63bf665c4c1fef917  HRS_long_never_hosp.csv
```

These are the hashes of the files with CRLF line endings. With LF line endings, which
`prepare_data.py` writes, the same files have the hashes

```
a1b73e07dcdc51b91063a69ebd0c9cfdec5e892b65b987d4d1db12a37a8f70dd  HRS_long.csv
a79455f0fd2b3b4af9698b86907ef73a5c15dbca54baedb53d7fa839b33b783d  HRS_long_never_hosp.csv
```

The line endings do not affect the results. If a file matches neither hash, compare the
numbers of persons and rows first.

## Variables used

| Variable | Meaning |
|---|---|
| `hhidpn` | Person identifier |
| `wave` | HRS survey wave (7–11) |
| `first_hosp` | Wave of the first hospitalization; missing if there is none |
| `oop_spend` | Out-of-pocket medical spending in dollars (outcome) |
| `ragey_b` | Age |
| `female`, `black`, `hispanic`, `race_other` | Sex, race and ethnicity |
| `hs_grad`, `some_college`, `collegeplus` | Education |

## Sources

- Ahrens, A., V. Chernozhukov, C. Hansen, D. Kozbur, M. Schaffer and T. Wiemann (2026).
  An Introduction to Double/Debiased Machine Learning. *Journal of Economic Literature*
  64(4), 1263–1313. <https://doi.org/10.1257/jel.20261758>
- Chien, S., N. Campbell, C. Chan, O. Hayden, M. Hurd, R. Main, J. Mallett et al. (2015).
  RAND HRS Data Documentation, Version O. Labor & Population Program, RAND Center for
  the Study of Aging.
- Dobkin, C., A. Finkelstein, R. Kluender and M. J. Notowidigdo (2018). Replication data
  for: The Economic Consequences of Hospital Admissions. American Economic Association
  [publisher], Inter-university Consortium for Political and Social Research
  [distributor], 2019-12-07. <https://doi.org/10.3886/E116186V1>

The HRS is sponsored by the National Institute on Aging (grant number NIA U01AG009740)
and conducted by the University of Michigan.
