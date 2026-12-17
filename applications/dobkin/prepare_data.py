"""Build the extended sample of the second setting (never-hospitalized controls).

    uv run python applications/dobkin/prepare_data.py

``data/HRS_long.csv`` is the base sample of the first setting: 656 persons first
hospitalized in waves 8 to 11. It equals the RAND HRS panel of Dobkin et al. (2018)
filtered to

    age_hosp < 60 & obs_prehosp == 1 & first_hosp in {8, 9, 10, 11}
    & wave in [7, 11] & present in all 5 of those waves

with ``age_hosp``, ``obs_prehosp`` and ``first_hosp`` as in the kit's
``HRS_D-Data-Clean.do``. The script checks this and stops if it does not hold.

It then adds the persons without a recorded hospitalization in any HRS wave
(``first_hosp`` missing) who are present in all of waves 7 to 11. The age limit of
the base sample refers to the hospitalization, which these persons do not have, so
they have to be younger than 60 in wave 7, the first wave of the panel.

Needs ``data/HRS_long.csv`` and the raw ``HRS_long.dta`` of the replication kit in
``replication/Replication-Kit/HRS/Data/``. Both are person-level data and not part of
this repository, see ``data/README.md``. Writes ``data/HRS_long_never_hosp.csv``
(not tracked either).
"""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
RAW_DTA = HERE / "replication/Replication-Kit/HRS/Data/HRS_long.dta"
EXISTING_CSV = HERE / "data/HRS_long.csv"
OUT_CSV = HERE / "data/HRS_long_never_hosp.csv"

X_NAMES = [
    "ragey_b",
    "female",
    "black",
    "hispanic",
    "race_other",
    "hs_grad",
    "some_college",
    "collegeplus",
]
KEEP_COLS = ["hhidpn", "wave", "first_hosp", "oop_spend", *X_NAMES, "n"]

print(f"reading raw panel {RAW_DTA} ...")
df_full = pd.read_stata(RAW_DTA, convert_categoricals=False)

# --- Sanity check: the existing treated sample is reproduced exactly by the
# filter documented above.
existing = pd.read_csv(EXISTING_CSV)
existing_ids = set(existing["hhidpn"].unique())

static = df_full.drop_duplicates("hhidpn").set_index("hhidpn")
under60_ids = set(
    static[(static["age_hosp"] < 60) & (static["obs_prehosp"] == 1)].index
)
cand = df_full[
    df_full["wave"].between(7, 11) & df_full["first_hosp"].isin([8, 9, 10, 11])
]
full5_ids = set(cand.groupby("hhidpn").size().loc[lambda s: s == 5].index)
reconstructed_ids = full5_ids & under60_ids
assert reconstructed_ids == existing_ids, (
    "treated-sample filter no longer reproduces data/HRS_long.csv"
)

# --- Never-hospitalized addition: no hospitalization in any wave, age < 60
# at wave 7, present in all of waves 7-11 (same balanced window as the
# treated sample).
no_hosp_ids = set(static[static["first_hosp"].isna()].index)
wave7_age_ok_ids = set(
    df_full.loc[df_full["wave"] == 7]
    .set_index("hhidpn")["ragey_b"]
    .loc[lambda s: s < 60]
    .index
)
full5_ids_all = set(
    df_full[df_full["wave"].between(7, 11)]
    .groupby("hhidpn")
    .size()
    .loc[lambda s: s == 5]
    .index
)
never_hosp_ids = no_hosp_ids & wave7_age_ok_ids & full5_ids_all
assert never_hosp_ids.isdisjoint(existing_ids)

never_hosp_rows = df_full[
    df_full["hhidpn"].isin(never_hosp_ids) & df_full["wave"].between(7, 11)
].copy()
never_hosp_rows["n"] = 5

combined = (
    pd.concat(
        [existing[KEEP_COLS], never_hosp_rows[KEEP_COLS]],
        ignore_index=True,
    )
    .sort_values(["hhidpn", "wave"])
    .reset_index(drop=True)
)

assert combined[["oop_spend", *X_NAMES]].notna().all().all()
assert combined.groupby("hhidpn").size().eq(5).all()

n_treated = existing["hhidpn"].nunique()
n_never = len(never_hosp_ids)
print(f"treated (first_hosp in 8-11): {n_treated} individuals")
print(f"never-hospitalized addition: {n_never} individuals")
print(f"combined: {combined['hhidpn'].nunique()} individuals, {len(combined)} rows")

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
combined.to_csv(OUT_CSV, index=False, lineterminator="\n")
print(f"wrote {OUT_CSV.resolve()}")
