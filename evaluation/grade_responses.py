
from pathlib import Path

import pandas as pd

from reward import compute_reward


MODELS = ["math", "coding", "general"]


def load_responses():
    frames = []

    for model in MODELS:
        path = Path(f"data/responses_v2/responses_{model}.jsonl")

        df = pd.read_json(path, lines=True)

        print(f"Loaded {len(df)} responses from {model}")

        if not df["model"].eq(model).all():
            raise ValueError(f"Incorrect model labels in {path}")

        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def grade_responses(responses, prompts):

    if responses.duplicated(["id", "model"]).any():
        raise ValueError("Duplicate model responses")

    # Match each response with its reference answer
    df = responses.merge(
        prompts[["id", "domain", "prompt", "reference"]],
        on=["id", "domain"],
        how="left",
        validate="many_to_one",
        indicator=True
    )

    if not df["_merge"].eq("both").all():
        raise ValueError("Some responses have no matching prompt")

    df = df.drop(columns="_merge")

    # Calculate reward for each response
    df["reward"] = df.apply(
        lambda row: compute_reward(
            row["domain"],
            row["response"],
            row["reference"],
            row["prompt"]
        ),
        axis=1
    )

    return df


def summarize(df):
    print("\nAccuracy by model:")
    print(df.groupby("model")["reward"].mean())

    print("\nAccuracy by model and domain:")
    print(
        df.groupby(["model", "domain"])["reward"]
        .mean()
        .unstack()
    )

    print("\nNumber of graded responses:")
    print(df["reward"].count())

    print("\nNumber of ungraded responses:")
    print(df["reward"].isna().sum())


def main():
    prompts = pd.read_parquet("data/prompts.parquet")
    responses = load_responses()

    graded = grade_responses(responses, prompts)

    summarize(graded)

    output = Path("data/graded_responses.parquet")
    graded.to_parquet(output, index=False)

    print(f"\nSaved graded responses to {output}")


if __name__ == "__main__":
    main()
