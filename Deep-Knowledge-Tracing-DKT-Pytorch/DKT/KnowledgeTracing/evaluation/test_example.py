import sys
sys.path.append("../")

import torch
import numpy as np
import json

from model.RNNModel import DKT
from Constant import Constants as C


MODEL_PATH = "dkt_kaggle.pt"
TEST_FILE = "../../KTDataset/kaggle/kaggle_test.txt"
SKILL_MAP_FILE = "../../KTDataset/kaggle/skill_id_map.json"


def answer_text(answer):
    if answer == 1:
        return "Correct"
    return "Wrong"


def read_skill_map(path):
    with open(path, "r") as f:
        return json.load(f)


def get_skill_name(skill_map, internal_skill_id):
    original_skill_id = skill_map.get(str(internal_skill_id), str(internal_skill_id))
    return f"Original skill_id_new = {original_skill_id}"


def read_one_student_sequence(path):
    with open(path, "r") as f:
        lines = [line.strip().strip(",") for line in f.readlines()]

    for i in range(0, len(lines), 3):
        seq_len = int(lines[i])
        questions = list(map(int, lines[i + 1].split(",")))
        answers = list(map(int, lines[i + 2].split(",")))

        if seq_len >= 2:
            return questions, answers

    raise ValueError("No student sequence with at least 2 interactions found.")


def build_input_tensor(questions, answers, history_len):
    x = np.zeros((1, C.MAX_STEP, 2 * C.NUM_OF_QUESTIONS), dtype=np.float32)

    for t in range(history_len):
        q = questions[t]
        a = answers[t]

        if a == 1:
            x[0, t, q] = 1
        else:
            x[0, t, q + C.NUM_OF_QUESTIONS] = 1

    return torch.FloatTensor(x)


def main():
    skill_map = read_skill_map(SKILL_MAP_FILE)

    model = DKT(C.INPUT, C.HIDDEN, C.LAYERS, C.OUTPUT)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()

    questions, answers = read_one_student_sequence(TEST_FILE)

    history_len = min(5, len(questions) - 1)

    history_questions = questions[:history_len]
    history_answers = answers[:history_len]

    next_question = questions[history_len]
    actual_answer = answers[history_len]

    x = build_input_tensor(questions, answers, history_len)

    with torch.no_grad():
        pred = model(x)

    prob_correct = pred[0, history_len - 1, next_question].item()
    predicted_answer = 1 if prob_correct >= 0.5 else 0

    print("\n===== One Student DKT Example =====")

    print("\nStudent history used by the model:")
    for i, (q, a) in enumerate(zip(history_questions, history_answers), start=1):
        print(f"\nStep {i}")
        print(f"  Internal DKT skill ID: {q}")
        print(f"  Skill: {get_skill_name(skill_map, q)}")
        print(f"  Student answer: {answer_text(a)} ({a})")

    print("\n===== Next Skill Prediction =====")
    print(f"Internal DKT skill ID: {next_question}")
    print(f"Skill: {get_skill_name(skill_map, next_question)}")

    print("\nActual student answer:")
    print(f"  {answer_text(actual_answer)} ({actual_answer})")

    print("\nModel prediction:")
    print(f"  Probability student gets it correct: {prob_correct:.4f}")
    print(f"  Predicted answer: {answer_text(predicted_answer)} ({predicted_answer})")

    print("\nFinal result:")
    if predicted_answer == actual_answer:
        print("  The model predicted correctly.")
    else:
        print("  The model predicted wrongly.")


if __name__ == "__main__":
    main()