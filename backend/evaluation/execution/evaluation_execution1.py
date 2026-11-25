
import mlflow

from loguru import logger
from mlflow.genai.datasets import get_dataset

from evaluation.evaluators.evaluator import predict_fn
from evaluation.scorers.scorers import scorers


TRACKING_URI = "http://127.0.0.1:5000"

EXPERIMENT_NAME = "Healthcare_FAQ_GenAI_Evaluation"

DATASET_NAME = "Healthcare_FAQ_Golden_Dataset"


def execute_evaluation():

    try:

        mlflow.set_tracking_uri(TRACKING_URI)

        mlflow.set_experiment(EXPERIMENT_NAME)

        logger.info(
            "Loading evaluation dataset | name={}",
            DATASET_NAME
        )

        dataset = get_dataset(
            name=DATASET_NAME
        )

        logger.info(
            "Dataset loaded | dataset_id={}",
            dataset.dataset_id
        )

        logger.info(
            "Starting Healthcare FAQ evaluation"
        )

        results = mlflow.genai.evaluate(
            data=dataset,
            predict_fn=predict_fn,
            scorers=scorers
        )

        logger.success(
            "Healthcare FAQ evaluation completed"
        )

        for metric_name, metric_value in (
            results.metrics.items()
        ):

            logger.info(
                "Evaluation metric | {} = {}",
                metric_name,
                metric_value
            )

        return results

    except Exception:

        logger.exception(
            "Healthcare FAQ evaluation failed"
        )

        raise


if __name__ == "__main__":
    execute_evaluation()
