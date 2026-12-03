
import re
import json
import string
import math


def extract_math_answer(response):
    """
    Extract the final numerical answer from an LLM response.
    """

    response = response.replace(",", "")

    # Look for LaTeX boxed answers
    boxed = re.findall(
        r"\\boxed\{([^{}]+)\}", response
    )

    if boxed:
        response = boxed[-1]

    # Look for GSM8K-style final answers
    elif "####" in response:
        response = response.split("####")[-1]

    # Extract the last number
    numbers = re.findall(
        r"-?\d+(?:\.\d+)?", response
    )

    if not numbers:
        return None

    return float(numbers[-1])


def math_reward(response, reference):
    """
    Return 1 if the numerical answer is correct.
    Otherwise return 0.
    """

    predicted = extract_math_answer(response)
    expected = float(reference["answer"])

    if predicted is None:
        return 0

    return int(
        math.isclose(
            predicted,
            expected,
            rel_tol=0,
            abs_tol=1e-6
        )
    )


def normalize_answer(text):
    """
    Normalize factual answers before comparison.
    """

    text = text.lower()

    text = "".join(
        c for c in text
        if c not in string.punctuation
    )

    text = re.sub(r"\b(a|an|the)\b", " ", text)

    return " ".join(text.split())


def qa_reward(response, reference):
    """
    Return 1 if the response matches an accepted answer.
    """

    predicted = normalize_answer(response)

    accepted_answers = (
        [reference["value"]]
        + reference["aliases"]
        + reference["normalized_aliases"]
    )

    accepted_answers = {
        normalize_answer(answer)
        for answer in accepted_answers
    }

    return int(predicted in accepted_answers)


def coding_reward(response, reference):
    """
    Coding reward requires isolated unit-test execution.
    Not implemented yet.
    """

    return None


def compute_reward(domain, response, reference):
    """
    Main reward function for all three domains.
    """

    if isinstance(reference, str):
        reference = json.loads(reference)

    if domain == "math":
        return math_reward(response, reference)

    elif domain == "qa":
        return qa_reward(response, reference)

    elif domain == "coding":
        return coding_reward(response, reference)

    else:
        raise ValueError(f"Unknown domain: {domain}")







if __name__ == "__main__":

    # Correct math answer
    print(compute_reward(
        "math",
        r"The final answer is \boxed{96}",
        {"answer": "96"}
    ))

    # Incorrect math answer
    print(compute_reward(
        "math",
        "The answer is 100.",
        {"answer": "96"}
    ))

    # Correct factual answer
    print(compute_reward(
        "qa",
        "Canberra.",
        {
            "value": "Canberra",
            "aliases": ["Canberra"],
            "normalized_aliases": ["canberra"]
        }
    ))

    # Incorrect factual answer
    print(compute_reward(
        "qa",
        "Sydney.",
        {
            "value": "Canberra",
            "aliases": ["Canberra"],
            "normalized_aliases": ["canberra"]
        }
    ))
