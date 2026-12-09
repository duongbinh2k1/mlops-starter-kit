"""Training entry point, configured with Hydra and tracked with MLflow.

python -m mlproject.train                                  # configs/default.yaml
python -m mlproject.train model.max_depth=12               # override one value
python -m mlproject.train -m model.max_depth=4,8,12        # one run per value
"""

import hydra
import mlflow
from mlflow.models import infer_signature
from omegaconf import DictConfig, OmegaConf

from mlproject.tracking import data_hash, flatten, git_sha
from mlproject.training import fit_and_evaluate

# Types that MLflow's skops serializer must be allowed to load for our pipeline.
# The model is trained by us, so these are safe to trust.
SKOPS_TRUSTED_TYPES = [
    "mlproject.features.add_features",
    "numpy.dtype",
    "sklearn.tree._tree.Tree",
]


@hydra.main(version_base=None, config_path="../../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    config = OmegaConf.to_container(cfg, resolve=True)

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)

    with mlflow.start_run():
        mlflow.log_params(flatten(config))
        mlflow.set_tags({"git_sha": git_sha(), "data_hash": data_hash(cfg.data.raw_path)})

        result = fit_and_evaluate(config)
        mlflow.log_metrics(result.metrics)

        mlflow.sklearn.log_model(
            result.model,
            name="model",
            signature=infer_signature(result.X_train, result.model.predict(result.X_train)),
            input_example=result.X_train.head(3),
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
            registered_model_name=(
                cfg.mlflow.registered_model_name if cfg.mlflow.register else None
            ),
        )

    print({k: round(v, 4) for k, v in result.metrics.items()})


if __name__ == "__main__":
    main()
