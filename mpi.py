# ==================================================
# IMPORTS
# ==================================================
import pandas as pd
import numpy as np
import re
from scipy.stats import chi2_contingency


import utils.transport
import utils.session
# ==================================================
# HELPER FUNCTIONS
# ==================================================
def extract_number(x):
    if pd.isna(x):
        return np.nan
    x = str(x).lower().strip()
    match = re.search(r"(\d+\.?\d*)", x)
    return float(match.group(1)) if match else np.nan


def duration_to_days(x):
    if pd.isna(x):
        return np.nan

    s = str(x).lower().strip()
    num = extract_number(s)

    if pd.isna(num):
        return np.nan

    if "week" in s:
        return num * 7
    elif "hour" in s or "hr" in s:
        return num / 24
    else:
        return num


def map_exudate(x):
    if pd.isna(x):
        return 0

    s = str(x).lower()

    if "faec" in s or "fec" in s:
        return 12
    elif "purulent" in s or "cloud" in s:
        return 6
    elif "clear" in s:
        return 0
    else:
        return 0


def mpi_group(score):
    if score <= 21:
        return "<=21"
    elif score < 29:
        return "21-29"
    else:
        return ">=29"


# ==================================================
# STEP 1: DATA PREPARATION AND CLEANING
# ==================================================
file_path = "Transposed to Toba.xlsx"
df = pd.read_excel(file_path)

df.columns = df.columns.str.strip()

outcome_col = "PRIMARY OUTCOME IN 30DAYS(RECOVERY,MORBIDITY,MORTALITY"

df["AGE_NUM"] = df["AGE AT LAST BIRTHDAY"].apply(extract_number)

df["DURATION_DAYS"] = df[
    "DURATION OF MAIN PRESENTING COMPLAINTS"
].apply(duration_to_days)

df["CREATININE_NUM"] = df["CREATININE (micromol/L)"].apply(extract_number)
df["UREA_NUM"] = df["UREA(mmol/L)"].apply(extract_number)
df["URINE_NUM"] = df["URINE OUTPUT"].apply(extract_number)
df["MAP_NUM"] = df["MAP"].apply(extract_number)


# ==================================================
# STEP 2: MPI SCORE GENERATION
# ==================================================
df["MPI_AGE"] = np.where(df["AGE_NUM"] > 50, 5, 0)

df["MPI_SEX"] = np.where(
    df["GENDER"].astype(str).str.upper() == "F",
    5,
    0
)

df["MPI_DURATION"] = np.where(df["DURATION_DAYS"] > 1, 7, 0)

df["MPI_ORGAN_FAILURE"] = np.where(
    (df["CREATININE_NUM"] > 177) |
    (df["UREA_NUM"] > 167) |
    (df["URINE_NUM"] < 20) |
    (df["MAP_NUM"] < 60),
    7,
    0
)

df["MPI_MALIGNANCY"] = 0

df["MPI_SEPSIS_ORIGIN"] = np.where(
    ~df["SOURCE OF SEPSIS/CONTAMINATION"]
    .astype(str)
    .str.lower()
    .str.contains("colon"),
    4,
    0
)

df["MPI_DIFFUSE"] = np.where(
    df["EXTENT OF PERITONITIS"]
    .astype(str)
    .str.lower()
    .str.contains("diffuse"),
    6,
    0
)

df["MPI_EXUDATE"] = df["NATURE OF PERITONEAL EXUDATE"].apply(map_exudate)

mpi_cols = [
    "MPI_AGE",
    "MPI_SEX",
    "MPI_DURATION",
    "MPI_ORGAN_FAILURE",
    "MPI_MALIGNANCY",
    "MPI_SEPSIS_ORIGIN",
    "MPI_DIFFUSE",
    "MPI_EXUDATE"
]

df["MPI_SCORE"] = df[mpi_cols].sum(axis=1)
df["MPI_GROUP"] = df["MPI_SCORE"].apply(mpi_group)


# ==================================================
# STEP 3: OUTPUTS
# ==================================================
print("\nFIRST FEW ROWS\n")
print(df[
    [
        "AGE AT LAST BIRTHDAY",
        "GENDER",
        "MPI_SCORE",
        "MPI_GROUP",
        outcome_col
    ]
].head())

print("\nMPI GROUP VS OUTCOME\n")
print(pd.crosstab(df["MPI_GROUP"], df[outcome_col]))

df.to_excel("MPI_cleaned_output.xlsx", index=False)

print("\nCleaned file saved as MPI_cleaned_output.xlsx")


# ==================================================
# STEP 4: STATISTICS
# ==================================================
print("\n--- DESCRIPTIVE STATISTICS ---")

print(f"Mean age: {df['AGE_NUM'].mean():.2f}")
print(f"Age SD: {df['AGE_NUM'].std():.2f}")

print("\nSex distribution:")
print(df["GENDER"].value_counts())

print(f"\nMean MPI score: {df['MPI_SCORE'].mean():.2f}")
print(f"MPI SD: {df['MPI_SCORE'].std():.2f}")

table = pd.crosstab(df["MPI_GROUP"], df[outcome_col])

chi2, p, dof, expected = chi2_contingency(table)

print("\n--- CHI-SQUARE TEST ---")
print(f"Chi-square: {chi2:.3f}")
print(f"p-value: {p:.4f}")
print(f"Degrees of freedom: {dof}")


# ==================================================
# STEP 5: THESIS-READY MEDICAL TABLES
# ==================================================
n = len(df)

male_n = int((df["GENDER"] == "M").sum())
female_n = int((df["GENDER"] == "F").sum())

table1 = pd.DataFrame({
    "Variable": [
        "Mean age (years)",
        "Age SD",
        "Male",
        "Female"
    ],
    "Value": [
        round(df["AGE_NUM"].mean(), 2),
        round(df["AGE_NUM"].std(), 2),
        f"{male_n} ({male_n / n * 100:.1f}%)",
        f"{female_n} ({female_n / n * 100:.1f}%)"
    ]
})

print("\nTABLE 1: SOCIO-DEMOGRAPHIC CHARACTERISTICS\n")
print(table1.to_string(index=False))

mpi_counts = df["MPI_GROUP"].value_counts().reindex(
    ["<=21", "21-29", ">=29"],
    fill_value=0
)

table2 = pd.DataFrame({
    "MPI Category": mpi_counts.index,
    "Frequency n (%)": [
        f"{count} ({count / n * 100:.1f}%)"
        for count in mpi_counts.values
    ]
})

print("\nTABLE 2: DISTRIBUTION OF MPI CATEGORIES\n")
print(table2.to_string(index=False))

outcome_counts = df[outcome_col].value_counts()

table3 = pd.DataFrame({
    "Outcome": outcome_counts.index,
    "Frequency n (%)": [
        f"{count} ({count / n * 100:.1f}%)"
        for count in outcome_counts.values
    ]
})

print("\nTABLE 3: PRIMARY OUTCOME DISTRIBUTION\n")
print(table3.to_string(index=False))

table4 = pd.crosstab(df["MPI_GROUP"], df[outcome_col])
table4_percent = table4.div(table4.sum(axis=1), axis=0) * 100

formatted_table4 = table4.copy().astype(str)

for row in table4.index:
    for col in table4.columns:
        count = table4.loc[row, col]
        pct = table4_percent.loc[row, col]
        formatted_table4.loc[row, col] = f"{count} ({pct:.1f}%)"

print("\nTABLE 4: ASSOCIATION BETWEEN MPI GROUP AND OUTCOME\n")
print(formatted_table4)

table5 = pd.DataFrame({
    "Statistic": [
        "Chi-square",
        "Degrees of freedom",
        "p-value"
    ],
    "Value": [
        round(chi2, 3),
        dof,
        round(p, 4)
    ]
})

print("\nTABLE 5: CHI-SQUARE TEST SUMMARY\n")
print(table5.to_string(index=False))

# --------------------------------------------------
# 12. EXTRA DESCRIPTIVE ANALYSIS
# --------------------------------------------------

df["TIME_TO_INTRAOP_DAYS"] = df["TIME FROM PRESENTATION TO INTRAOOP DIAGNOSIS"].apply(duration_to_days)
df["URINE_NUM"] = df["URINE OUTPUT"].apply(extract_number)
df["HOSPITAL_STAY_NUM"] = df["LENGTH OF HOSPITAL STAY"].apply(extract_number)

print("\n" + "="*60)
print("TIME FROM PRESENTATION TO INTRAOP DIAGNOSIS VS OUTCOME")
print("="*60)
print(pd.crosstab(df["TIME FROM PRESENTATION TO INTRAOOP DIAGNOSIS"], df[outcome_col]))

print("\n" + "="*60)
print("URINE OUTPUT VS PRIMARY OUTCOME")
print("="*60)
print(pd.crosstab(df["URINE OUTPUT"], df[outcome_col]))

print("\n" + "="*60)
print("DISTRIBUTION OF MORBIDITY")
print("="*60)
morbidity_col = "MORBIDITY TYPE:WOUND INFECTION, BREAKDOWN"
print(df[morbidity_col].value_counts(dropna=False))

print("\n" + "="*60)
print("DISTRIBUTION OF SOURCES OF SEPSIS")
print("="*60)
print(df["SOURCE OF SEPSIS/CONTAMINATION"].value_counts(dropna=False))

print("\n" + "="*60)
print("DISTRIBUTION OF PROCEDURE DONE")
print("="*60)
print(df["PROCEDURE DONE"].value_counts(dropna=False))

print("\n" + "="*60)
print("LENGTH OF HOSPITAL STAY VS OUTCOME")
print("="*60)
print(pd.crosstab(df["LENGTH OF HOSPITAL STAY"], df[outcome_col]))

print("\n" + "="*60)
print("MEAN HOSPITAL STAY BY OUTCOME")
print("="*60)
print(df.groupby(outcome_col)["HOSPITAL_STAY_NUM"].mean())


# --------------------------------------------------
# 13. REGROUP KEY VARIABLES FOR CLEANER TABLES
# --------------------------------------------------

# ---------- TIME TO INTRAOP DIAGNOSIS ----------

def time_group(x):
    days = duration_to_days(x)

    if pd.isna(days):
        return np.nan
    elif days <= 1:
        return "<=1 day"
    elif days <= 3:
        return "2-3 days"
    else:
        return ">=4 days"

df["TIME_GROUP"] = df["TIME FROM PRESENTATION TO INTRAOOP DIAGNOSIS"].apply(time_group)

print("\n" + "="*60)
print("REGROUPED TIME TO INTRAOP DIAGNOSIS VS OUTCOME")
print("="*60)
print(pd.crosstab(df["TIME_GROUP"], df[outcome_col]))


# ---------- URINE OUTPUT ----------

def urine_group(x):
    val = extract_number(x)

    if pd.isna(val):
        return np.nan
    elif val < 20:
        return "<20"
    elif val < 50:
        return "20-49"
    else:
        return ">=50"

df["URINE_GROUP"] = df["URINE OUTPUT"].apply(urine_group)

print("\n" + "="*60)
print("REGROUPED URINE OUTPUT VS OUTCOME")
print("="*60)
print(pd.crosstab(df["URINE_GROUP"], df[outcome_col]))


# ---------- HOSPITAL STAY ----------

def stay_group(x):
    days = extract_number(x)

    if pd.isna(days):
        return np.nan
    elif days <= 10:
        return "<=10 days"
    elif days <= 20:
        return "11-20 days"
    else:
        return ">20 days"

df["STAY_GROUP"] = df["LENGTH OF HOSPITAL STAY"].apply(stay_group)

print("\n" + "="*60)
print("REGROUPED HOSPITAL STAY VS OUTCOME")
print("="*60)
print(pd.crosstab(df["STAY_GROUP"], df[outcome_col]))


# --------------------------------------------------
# OPTIONAL: SAVE UPDATED FILE
# --------------------------------------------------

df.to_excel("MPI_cleaned_grouped_output.xlsx", index=False)

print("\nGrouped file saved as MPI_cleaned_grouped_output.xlsx")

