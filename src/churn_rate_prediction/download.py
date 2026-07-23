import requests

import os
import logging

from .logging import get_root_logger

WORKSPACE_DIRECTORY_PATH = os.path.join(os.path.dirname(__file__), "..", "..")

DATA_DIRECTORY_PATH = os.path.join(WORKSPACE_DIRECTORY_PATH, ".data")

DATA_FILE_PATH = os.path.join(DATA_DIRECTORY_PATH, "churn_prediction.csv")


def download_data():

    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)

    url = "https://huggingface.co/datasets/scikit-learn/churn-prediction/resolve/main/dataset.csv?download=true"

    if not os.path.exists(DATA_DIRECTORY_PATH):
        os.makedirs(DATA_DIRECTORY_PATH, exist_ok=True)
        logger.info(f"Created directory '{DATA_DIRECTORY_PATH}.'")

    response = requests.get(url)

    if response.status_code == 200:
        with open(DATA_FILE_PATH, "wb") as file:
            file.write(response.content)
        logger.info(f"File successfully downloaded and saved as {DATA_FILE_PATH}.")
    else:
        logger.info(f"Failed to download file. Status code: {response.status_code}.")


if __name__ == "__main__":
    get_root_logger()
    download_data()
