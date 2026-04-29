import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path
import json

# =========================
# Change these based on your Kaggle CSV
# =========================

CSV_PATH = r"DKT\KTDataset\junyi_raw\Log_Problem.csv"

STUDENT_COL = "uuid"
QUESTION_COL = "ucid"
CORRECT_COL = "is_correct"
ORDER_COL = "timestamp_TW"

OUTPUT_DIR = Path("DKT/KTDataset/kaggle")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =========================
# Load CSV
# =========================
df = pd.read_csv(CSV_PATH)

# Keep only needed columns
# If there is no timestamp/order column, create one using row order
if ORDER_COL is None:
    df["_order"] = range(len(df))
    ORDER_COL = "_order"

df = df[[STUDENT_COL, QUESTION_COL, CORRECT_COL, ORDER_COL]].dropna()

# Sort by student and time/order
df = df.sort_values([STUDENT_COL, ORDER_COL])

# Make question IDs 0-based and continuous
question_ids = sorted(df[QUESTION_COL].unique())
qid_map = {qid: i for i, qid in enumerate(question_ids)}
df["mapped_question_id"] = df[QUESTION_COL].map(qid_map)

# Save mapping from internal DKT skill ID back to original skill_id_new
reverse_qid_map = {
    str(mapped_id): str(original_id)
    for original_id, mapped_id in qid_map.items()
}

with open(OUTPUT_DIR / "skill_id_map.json", "w") as f:
    json.dump(reverse_qid_map, f, indent=4)

print("Saved skill mapping to:")
print(OUTPUT_DIR / "skill_id_map.json")

num_questions = len(qid_map)
print("NUM_OF_QUESTIONS =", num_questions)

# Make sure answers are 0 or 1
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

# Group by student
students = list(df.groupby(STUDENT_COL))

# Split by students, not by rows
train_students, test_students = train_test_split(
    students,
    test_size=0.2,
    random_state=42
)

def write_dkt_file(student_groups, output_path):
    with open(output_path, "w") as f:
        for student_id, group in student_groups:
            questions = group["mapped_question_id"].astype(int).tolist()
            answers = group[CORRECT_COL].astype(int).tolist()

            if len(questions) < 2:
                continue

            f.write(str(len(questions)) + "\n")
            f.write(",".join(map(str, questions)) + "\n")
            f.write(",".join(map(str, answers)) + "\n")

write_dkt_file(train_students, OUTPUT_DIR / "kaggle_train.txt")
write_dkt_file(test_students, OUTPUT_DIR / "kaggle_test.txt")

print("Saved:")
print(OUTPUT_DIR / "kaggle_train.txt")
print(OUTPUT_DIR / "kaggle_test.txt")