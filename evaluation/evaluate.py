
import json
from pathlib import Path
from chatbot.rag import ask_question

TEST_FILE = Path("evaluation/questions.json")

def main():
    tests = json.loads(TEST_FILE.read_text(encoding="utf-8"))

    for number, test in enumerate(tests, start=1):
        result = ask_question(test["question"])

        print("\n" + "=" * 70)
        print(f"Test {number}: {test['question']}")

        print("\nExpected answer / review reference:")
        print(test["expected_answer"])

        print("\nGenerated answer:")
        print(result["answer"])

        print("\nRetrieved sources:")
        for source in result["sources"]:
            print(source)

        print("\nHuman review: mark Correct / Partially correct / Incorrect.")

if __name__ == "__main__":
    main()
