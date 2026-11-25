def validate_evaluation(
    metrics: dict,
    expected_samples: int,
    successful_counts: dict
):

    required_scorers = [
        "correctness",
        "professional_response"
    ]

    validation_results = {}

    for scorer in required_scorers:

        successful = successful_counts.get(
            scorer, 0
        )

        complete = (
            successful == expected_samples
        )

        score = metrics.get(
            f"{scorer}/mean"
        )

        validation_results[scorer] = {
            "score": score,
            "successful_samples": successful,
            "expected_samples": expected_samples,
            "complete": complete
        }

    overall_pass = all(
        item["complete"]
        and item["score"] is not None
        and item["score"] >= 0.85
        for item in validation_results.values()
    )

    return {
        "evaluation_status": (
            "PASS" if overall_pass else "INCOMPLETE_OR_FAIL"
        ),
        "scorers": validation_results
    }