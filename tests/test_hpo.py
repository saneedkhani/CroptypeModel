"""HPO search spaces: every sampled configuration builds a valid model; batch-size limit is applied."""
import optuna
import pytest

from src.code.common import load_train_config, load_yaml, resolve_model_config
from src.code.hpo import sample, search_space
from src.code.models import MODELS, build_model


@pytest.mark.parametrize("model", sorted(MODELS))
def test_sampled_configs_build(paths, model):
    hcfg = load_yaml(paths.configs / "HPO_config.yaml")
    cfg = load_train_config(paths, paths.configs / "train_config.yaml")
    space = search_space(hcfg, model, None)
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0), direction="maximize")
    for _ in range(15):
        trial = study.ask()
        rc = resolve_model_config(cfg, model, sample(trial, space))
        build_model(model, 34, rc["model"])
        study.tell(trial, 0.0)


def test_batch_limit(paths):
    hcfg = load_yaml(paths.configs / "HPO_config.yaml")
    assert max(search_space(hcfg, "tempcnn", 256)["train.batch_size"]["choices"]) == 256
    for f in ("train_10gb.yaml", "train_20gb.yaml"):
        assert load_yaml(paths.configs / f)["hpo_limits"]["max_batch_size"] >= 1024
