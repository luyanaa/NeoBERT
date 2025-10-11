import os
import json
import shutil
import hydra
from omegaconf import DictConfig

from abc import ABC, abstractmethod
from datasets import DatasetDict, load_from_disk, Dataset, load_dataset, concatenate_datasets
from typing import Optional

from neobert.tokenizer import get_tokenizer, tokenize
from neobert.contrastive.datasets import AbsDataset

class BOOKCORPUS(AbsDataset):
    name = "BOOKCORPUS"

    def __init__(self, dataset: Optional[Dataset] = None):
        super().__init__(dataset=dataset)

    def from_hub(self):
        dataset = load_dataset("bookcorpus/bookcorpus", split="train")
        # dataset = dataset.to_pandas()
        # dataset = dataset[["text"]]
        # dataset = Dataset.from_pandas(dataset, preserve_index=False)
        return dataset

class WIKIPEDIA(AbsDataset):
    name = "WIKIPEDIA"

    def __init__(self, dataset: Optional[Dataset] = None):
        super().__init__(dataset=dataset)

    def from_hub(self):
        dataset = load_dataset("legacy-datasets/wikipedia", "20220301.en", trust_remote_code=True)
        dataset = dataset.to_pandas()
        dataset = dataset[["text"]]
        dataset = Dataset.from_pandas(dataset, preserve_index=False)
        return dataset

DATASETS = {
    "BOOKCORPUS": BOOKCORPUS,
    # "WIKIPEDIA": WIKIPEDIA,
}

@hydra.main(version_base=None, config_path="conf", config_name="pretraining")
def pipeline(cfg: DictConfig):
    # Tokenizer
    tokenizer = get_tokenizer(**cfg.tokenizer)

    # Load and tokenize subdatasets if necessary
    dataset_dict = {}
    for name in DATASETS.keys():
        if os.path.isdir(os.path.join(cfg.dataset.path, "all", name)):
            shutil.rmtree(os.path.join(cfg.dataset.path, "all", name))
        print(f"Loading {name} from huggingface and preprocessing...")
        subdataset = DATASETS[name]().dataset
        print(f"Tokenizing {name}...")
        # subdataset = tokenize(subdataset, tokenizer, column_name=subdataset.column_names, **cfg.tokenizer)
        subdataset = tokenize(subdataset, tokenizer, column_name=subdataset.column_names, **cfg.tokenizer)
        subdataset.save_to_disk(os.path.join(cfg.dataset.path, "all", name))
        dataset_dict[name] = subdataset

    # Aggregate datasets
    dataset = DatasetDict(dataset_dict)
    print(f"Global dataset is ready ! It contains subdatasets {list(DATASETS.keys())}.")

    with open(os.path.join(cfg.dataset.path, "all", "dataset_dict.json"), mode="w") as f:
        json.dump({"splits": list(dataset.keys())}, f)

    return dataset


if __name__ == "__main__":
    pipeline()
