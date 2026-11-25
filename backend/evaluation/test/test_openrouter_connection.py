from evaluation.evaluators.evaluator import (
    client,
    MODEL_NAME
)

def test_openrouter_connection():

    print("Testing OpenRouter connection")

    print(f"Model: {MODEL_NAME}")

    response = client.chat.completions.create(

        model=MODEL_NAME,

        messages=[
            {
                "role": "user",
                "content": "What is RAG evaluation?"
            }
        ],

        temperature=0
    )

    print(
        "Response:",
        response.choices[0].message.content
    )

    print(
        "Usage:",
        response.usage
    )


if __name__ == "__main__":

    test_openrouter_connection()