import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


CSV_PATH = r"DKT\KTDataset\junyi_raw\Log_Problem.csv"
OUTPUT_DIR = Path(r"DKT\KTDataset\junyi")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

STUDENT_COL = "uuid"
QUESTION_COL = "ucid"          # recommended for DKT
CORRECT_COL = "is_correct"
ORDER_COL = "timestamp_TW"

# Start small first because Junyi is large.
# After it works, increase this or set NROWS = None.
NROWS = 500_000

print("Loading Junyi dataset...")

df = pd.read_csv(
    CSV_PATH,
    usecols=[STUDENT_COL, QUESTION_COL, CORRECT_COL, ORDER_COL, "level"],
    nrows=NROWS
)

print("Rows loaded:", len(df))
print("Columns:", df.columns.tolist())
print(df.head())

df = df.dropna(subset=[STUDENT_COL, QUESTION_COL, CORRECT_COL, ORDER_COL])

# Convert timestamp for correct chronological ordering
df[ORDER_COL] = pd.to_datetime(df[ORDER_COL], errors="coerce")
df = df.dropna(subset=[ORDER_COL])

# Convert correctness to 0/1
df[CORRECT_COL] = df[CORRECT_COL].map({
    True: 1,
    False: 0,
    "True": 1,
    "False": 0,
    "true": 1,
    "false": 0,
    1: 1,
    0: 0
})

df = df.dropna(subset=[CORRECT_COL])
df[CORRECT_COL] = df[CORRECT_COL].astype(int)

# Sort student attempts by time
df = df.sort_values([STUDENT_COL, ORDER_COL])

print("Rows after cleaning:", len(df))
print("Unique students:", df[STUDENT_COL].nunique())
print("Unique skills/exercises:", df[QUESTION_COL].nunique())

# Map Junyi ucid values to internal DKT IDs: 0, 1, 2, ...
unique_questions = sorted(df[QUESTION_COL].unique())
qid_map = {qid: i for i, qid in enumerate(unique_questions)}

df["mapped_question_id"] = df[QUESTION_COL].map(qid_map)

num_questions = len(qid_map)
print("\nNUM_OF_QUESTIONS =", num_questions)

# Save skill mapping so test output can show original Junyi ucid
reverse_qid_map = {}

for original_qid, mapped_id in qid_map.items():
    subset = df[df[QUESTION_COL] == original_qid]
    level_value = None

    if "level" in subset.columns and len(subset) > 0:
        level_value = str(subset["level"].iloc[0])

    reverse_qid_map[str(mapped_id)] = {
        "original_ucid": str(original_qid),
        "level": level_value
    }

# Save skill mapping so test output can show original Junyi ucid and possible skill name
content_meta_path = Path(r"DKT\KTDataset\junyi_raw\Info_Content.csv")

content_meta = {}

if content_meta_path.exists():
    meta_df = pd.read_csv(content_meta_path)

    print("\nInfo_Content columns:")
    print(meta_df.columns.tolist())

    # Try to find ID column
    id_col = None
    for candidate in ["ucid", "content_id", "exercise_id", "id"]:
        if candidate in meta_df.columns:
            id_col = candidate
            break

    # Try to find name/title column
    name_col = None
    for candidate in [
        "name",
        "content_name",
        "pretty_name",
        "title",
        "topic",
        "skill_name",
        "description"
    ]:
        if candidate in meta_df.columns:
            name_col = candidate
            break

    # Try to find level column
    level_col = "level" if "level" in meta_df.columns else None

    if id_col is not None:
        for _, row in meta_df.iterrows():
            key = str(row[id_col])

            content_meta[key] = {
                "skill_name": str(row[name_col]) if name_col is not None and pd.notna(row[name_col]) else None,
                "level": str(row[level_col]) if level_col is not None and pd.notna(row[level_col]) else None
            }

reverse_qid_map = {}

for original_qid, mapped_id in qid_map.items():
    original_qid_str = str(original_qid)
    meta = content_meta.get(original_qid_str, {})

    # fallback level from Log_Problem.csv
    subset = df[df[QUESTION_COL] == original_qid]
    fallback_level = None

    if "level" in subset.columns and len(subset) > 0:
        fallback_level = str(subset["level"].iloc[0])

    reverse_qid_map[str(mapped_id)] = {
        "original_ucid": original_qid_str,
        "skill_name": meta.get("skill_name"),
        "level": meta.get("level") or fallback_level
    }

with open(OUTPUT_DIR / "skill_id_map.json", "w") as f:
    json.dump(reverse_qid_map, f, indent=4)

print("Saved skill map:")
print(OUTPUT_DIR / "skill_id_map.json")

# Split by students
students = list(df.groupby(STUDENT_COL))

train_students, test_students = train_test_split(
    students,
    test_size=0.2,
    random_state=42
)


def write_dkt_file(student_groups, output_path):
    saved_count = 0

    with open(output_path, "w") as f:
        for student_id, group in student_groups:
            questions = group["mapped_question_id"].astype(int).tolist()
            answers = group[CORRECT_COL].astype(int).tolist()

            # DKT needs at least 2 interactions
            if len(questions) < 2:
                continue

            f.write(str(len(questions)) + "\n")
            f.write(",".join(map(str, questions)) + "\n")
            f.write(",".join(map(str, answers)) + "\n")

            saved_count += 1

    print(f"Saved {saved_count} student sequences to {output_path}")


write_dkt_file(train_students, OUTPUT_DIR / "junyi_train.txt")
write_dkt_file(test_students, OUTPUT_DIR / "junyi_test.txt")

print("\nDone.")
print("Train file:", OUTPUT_DIR / "junyi_train.txt")
print("Test file:", OUTPUT_DIR / "junyi_test.txt")
print("Use this number in Constants.py:")
print(f"'junyi': {num_questions}")