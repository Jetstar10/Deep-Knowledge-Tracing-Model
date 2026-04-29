import sys
sys.path.append("../")

import json
import torch
import numpy as np

from model.RNNModel import DKT
from Constant import Constants as C


MODEL_PATH = "dkt_junyi.pt"
TEST_FILE = "../../KTDataset/junyi/junyi_test.txt"
SKILL_MAP_FILE = "../../KTDataset/junyi/skill_id_map.json"

NUM_EXAMPLES = 5
HISTORY_STEPS = 5


def answer_text(answer):
    return "Correct" if answer == 1 else "Wrong"


def read_skill_map(path):
    with open(path, "r") as f:
        return json.load(f)


def get_skill_info(skill_map, internal_skill_id):
    info = skill_map.get(str(internal_skill_id), {})

    original_ucid = info.get("original_ucid", "Unknown")
    skill_name = info.get("skill_name", None)
    level = info.get("level", "Unknown")

    if skill_name is None or str(skill_name).strip() == "" or str(skill_name) == "None":
        skill_name = f"Unknown skill name, ucid={original_ucid}"

    return original_ucid, skill_name, level


def read_student_sequences(path, num_examples):
    examples = []

    with open(path, "r") as f:
        lines = [line.strip().strip(",") for line in f.readlines() if line.strip()]

    for i in range(0, len(lines), 3):
        seq_len = int(lines[i])
        questions = list(map(int, lines[i + 1].split(",")))
        answers = list(map(int, lines[i + 2].split(",")))

        if seq_len >= 2:
            examples.append((questions, answers))

        if len(examples) >= num_examples:
            break

    if len(examples) == 0:
        raise ValueError("No valid student sequences found.")

    return examples


def build_input_tensor(questions, answers, history_len):
    x = np.zeros((1, C.MAX_STEP, 2 * C.NUM_OF_QUESTIONS), dtype=np.float32)

    for t in range(history_len):
        q = questions[t]
        a = answers[t]

        if q >= C.NUM_OF_QUESTIONS:
            raise ValueError(
                f"Skill ID {q} is outside NUM_OF_QUESTIONS={C.NUM_OF_QUESTIONS}. "
                f"Check Constants.py."
            )

        if a == 1:
            x[0, t, q] = 1
        else:
            x[0, t, q + C.NUM_OF_QUESTIONS] = 1

    return torch.FloatTensor(x)


def test_one_example(model, skill_map, questions, answers, example_number):
    history_len = min(HISTORY_STEPS, C.MAX_STEP, len(questions) - 1)

    history_questions = questions[:history_len]
    history_answers = answers[:history_len]

    next_question = questions[history_len]
    actual_answer = answers[history_len]

    if next_question >= C.NUM_OF_QUESTIONS:
        raise ValueError(
            f"Next skill ID {next_question} is outside NUM_OF_QUESTIONS={C.NUM_OF_QUESTIONS}. "
            f"Check Constants.py."
        )

    x = build_input_tensor(questions, answers, history_len)

    with torch.no_grad():
        pred = model(x)

    prob_correct = pred[0, history_len - 1, next_question].item()
    predicted_answer = 1 if prob_correct >= 0.5 else 0

    print("\n" + "=" * 70)
    print(f"Example {example_number}")
    print("=" * 70)

    print("\nStudent history used by the model:")

    for step, (q, a) in enumerate(zip(history_questions, history_answers), start=1):
        original_ucid, skill_name, level = get_skill_info(skill_map, q)

        print(f"\nStep {step}")
        print(f"  Skill name: {skill_name}")
        print(f"  Internal DKT skill ID: {q}")
        print(f"  Original Junyi ucid: {original_ucid}")
        print(f"  Level: {level}")
        print(f"  Student answer: {answer_text(a)} ({a})")

    print("\nNext skill/question to predict:")

    original_ucid, skill_name, level = get_skill_info(skill_map, next_question)

    print(f"  Skill name: {skill_name}")
    print(f"  Internal DKT skill ID: {next_question}")
    print(f"  Original Junyi ucid: {original_ucid}")
    print(f"  Level: {level}")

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


def main():
    skill_map = read_skill_map(SKILL_MAP_FILE)

    model = DKT(C.INPUT, C.HIDDEN, C.LAYERS, C.OUTPUT)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()

    examples = read_student_sequences(TEST_FILE, NUM_EXAMPLES)

    print("\n===== Testing 5 Junyi DKT Examples =====")
    print(f"Dataset: {C.DATASET}")
    print(f"NUM_OF_QUESTIONS: {C.NUM_OF_QUESTIONS}")
    print(f"History steps per example: {HISTORY_STEPS}")

    correct_count = 0

    for idx, (questions, answers) in enumerate(examples, start=1):
        history_len = min(HISTORY_STEPS, C.MAX_STEP, len(questions) - 1)
        next_question = questions[history_len]
        actual_answer = answers[history_len]

        x = build_input_tensor(questions, answers, history_len)

        with torch.no_grad():
            pred = model(x)

        prob_correct = pred[0, history_len - 1, next_question].item()
        predicted_answer = 1 if prob_correct >= 0.5 else 0

        if predicted_answer == actual_answer:
            correct_count += 1

        test_one_example(model, skill_map, questions, answers, idx)

    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"Correct predictions: {correct_count}/{len(examples)}")
    print(f"Accuracy on these {len(examples)} examples: {correct_count / len(examples):.2f}")


if __name__ == "__main__":
    main()