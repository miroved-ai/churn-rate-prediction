import pandas
import matplotlib.pyplot as plt
from pydantic import BaseModel, Field
from sklearn.impute import SimpleImputer, MissingIndicator
from sklearn.metrics import classification_report, RocCurveDisplay
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

import os
import logging


from .download import DATA_FILE_PATH, WORKSPACE_DIRECTORY_PATH

ENV_PATH = os.path.join(WORKSPACE_DIRECTORY_PATH, ".env")
EXAMPLE_ENV_PATH = os.path.join(WORKSPACE_DIRECTORY_PATH, ".example.env")
OUTPUT_DIRECTORY_PATH = os.path.join(WORKSPACE_DIRECTORY_PATH, ".output")


class Config(BaseModel):
    random_value: int | None = Field(
        default=None,
        description="Seed for randomly generated parts of script. Set empty for random seed.",
    )
    test_size: float = Field(
        default=0.2, description="Percent size of test set out of entire dataset."
    )


def config_from_env(env_path: str = ENV_PATH) -> Config:

    import dotenv

    dotenv.load_dotenv(env_path)

    default_config = Config().model_dump()

    env_config = Config.model_validate(
        {key: os.getenv(key.upper(), value) for key, value in default_config.items()}
    )

    logger = logging.getLogger(__name__)

    logger.info(env_config.model_dump_json(indent=4, ensure_ascii=False))

    return env_config


def create_example_env():

    with open(EXAMPLE_ENV_PATH, "w") as file:
        file.writelines(
            (
                f'{key.upper()}="{str(value.default)}"'
                if value.default is not None
                else f"# {key.upper()}="
            )
            + f" # {value.description}\n"
            for key, value in Config.model_fields.items()
        )


def get_root_logger():

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.StreamHandler()) if not logger.hasHandlers() else None
    return logger


def unique_analysis(df: pandas.DataFrame, verbose: bool = False) -> list[str]:

    logger = logging.getLogger(__name__)

    MAX_UNIQUE_COUNTS = 5

    categorical_columns: list[str] = []

    for column in df.columns:

        unique_values = df[column].unique()

        number_of_unique_values = len(unique_values)

        if verbose:
            logger.info(
                f"# unique values of column '{column}': {number_of_unique_values}"
                + (
                    f" || Values: {unique_values.tolist()}"
                    if number_of_unique_values <= MAX_UNIQUE_COUNTS
                    else ""
                )
            )

        if number_of_unique_values <= MAX_UNIQUE_COUNTS:
            categorical_columns.append(column)

    if verbose:
        logger.info("The following are categorical features.")
        for feature in categorical_columns:
            logger.info(f"- {feature}")

    return categorical_columns


def main():
    logger = logging.getLogger(__name__)
    config = config_from_env()

    df = pandas.read_csv(DATA_FILE_PATH, index_col="customerID")

    # Can't cast to float due to entires parsed as empty strings
    df["TotalCharges"] = pandas.to_numeric(df["TotalCharges"], errors="coerce").astype(
        "float64"
    )

    # Categorical feature converted to string representation for clearer one-hot encoding
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    y = df["Churn"].map({"No": 0, "Yes": 1})
    X = df.drop(columns=["Churn"])

    numeric_features_with_null = ["TotalCharges"]
    categorical_features = [
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
    ]

    # categorical_features = unique_analysis(X, verbose=True)

    preprocessor = ColumnTransformer(
        transformers=[
            ("indicator", MissingIndicator(features="all"), numeric_features_with_null),
            (
                "imputed_vals",
                SimpleImputer(strategy="constant", fill_value=0),
                numeric_features_with_null,
            ),
            (
                "categorical_vals",
                OneHotEncoder(
                    sparse_output=False,
                    handle_unknown="ignore",
                    drop="if_binary",
                    dtype=int,
                ),
                categorical_features,
            ),
        ],
        remainder="passthrough",
    )

    pipeline = Pipeline(
        [("preprocessor", preprocessor), ("standard_scaler", StandardScaler())]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.test_size, random_state=config.random_value, stratify=y
    )

    X_train = pipeline.fit_transform(X_train)
    X_test = pipeline.transform(X_test)

    model = LogisticRegression(
        random_state=config.random_value, verbose=True, class_weight="balanced"
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    fig, ax = plt.subplots(figsize=(7, 6))

    RocCurveDisplay.from_predictions(y_test, y_prob, name=f"Logistic Regression", ax=ax)

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Guess")

    ax.set_title("ROC Curve - Customer Churn Model")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle=":", alpha=0.6)

    fig.tight_layout()

    if not os.path.exists(OUTPUT_DIRECTORY_PATH):
        os.makedirs(OUTPUT_DIRECTORY_PATH, exist_ok=True)

    fig.savefig(
        os.path.join(OUTPUT_DIRECTORY_PATH, "roc_curve.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    logger.info("\n--- Logistic Regression Classification Report ---")
    logger.info(classification_report(y_test, y_pred))


if __name__ == "__main__":
    get_root_logger()
    create_example_env()
    config_from_env(EXAMPLE_ENV_PATH)
