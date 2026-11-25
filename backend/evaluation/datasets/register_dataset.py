
import mlflow

from loguru import logger
from mlflow.genai.datasets import create_dataset

from evaluation.datasets.healthcare_faq_dataset import (
    evaluation_dataset
)


TRACKING_URI = "http://127.0.0.1:5000"

EXPERIMENT_NAME = "Healthcare_FAQ_ChatBot_Interface"

DATASET_NAME = "Healthcare_FAQ_Golden_Dataset"


def register_evaluation_dataset():

    try:

        # Configure MLflow
        mlflow.set_tracking_uri(TRACKING_URI)

        mlflow.set_experiment(EXPERIMENT_NAME)

        # Retrieve experiment
        experiment = mlflow.get_experiment_by_name(
            EXPERIMENT_NAME
        )

        if experiment is None:
            raise RuntimeError(
                f"Experiment not found: {EXPERIMENT_NAME}"
            )

        # Create managed evaluation dataset
        dataset = create_dataset(
            name=DATASET_NAME,
            experiment_id=[experiment.experiment_id],
            tags={
                "domain": "healthcare",
                "dataset_type": "golden",
                "version": "1.0",
                "status": "development"
            }
        )

        # Add test cases
        dataset.merge_records(evaluation_dataset)

        logger.success(
            "Evaluation dataset registered | "
            "name={} | dataset_id={} | records={}",
            DATASET_NAME,
            dataset.dataset_id,
            len(evaluation_dataset)
        )

        # Preview dataset
        dataset_df = dataset.to_df()

        logger.info(
            "Dataset preview:\n{}",
            dataset_df.head()
        )

        return dataset

    except Exception:

        logger.exception(
            "Evaluation dataset registration failed"
        )

        raise


if __name__ == "__main__":
    register_evaluation_dataset()
