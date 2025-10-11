import hydra
from omegaconf import DictConfig
import neobert.pretraining
import neobert.contrastive

config_name = "pretraining"

@hydra.main(version_base=None, config_path="./conf", config_name=config_name)
def pipeline(cfg: DictConfig):
    if config_name == "pretraining":
        neobert.pretraining.trainer(cfg)
    if config_name == "finetuning":
        neobert.contrastive.trainer(cfg)

if __name__ == "__main__":
    pipeline()
