import os

import requests

from benchmark.dataset import Dataset
from engine.base_client.configure import BaseConfigurator
from engine.base_client.distances import Distance
from engine.clients.zeppelin.config import (
    ZEPPELIN_NAMESPACE_FILE,
    base_url,
    load_namespace,
    save_namespace,
)


class ZeppelinConfigurator(BaseConfigurator):
    DISTANCE_MAPPING = {
        Distance.L2: "euclidean",
        Distance.COSINE: "cosine",
        Distance.DOT: "dot_product",
    }

    def __init__(self, host, collection_params: dict, connection_params: dict):
        super().__init__(host, collection_params, connection_params)
        self.url = base_url(host, connection_params)

    def clean(self):
        # Namespace names are server-generated UUIDs; delete the previous one
        # if we recorded it.
        if os.path.exists(ZEPPELIN_NAMESPACE_FILE):
            ns = load_namespace()
            resp = requests.delete(f"{self.url}/v1/namespaces/{ns}", timeout=60)
            if resp.status_code not in (204, 404):
                raise RuntimeError(
                    f"Failed to delete namespace {ns}: "
                    f"{resp.status_code} {resp.text}"
                )
            os.remove(ZEPPELIN_NAMESPACE_FILE)

    def recreate(self, dataset: Dataset, collection_params):
        body = {
            "dimensions": dataset.config.vector_size,
            "distance_metric": self.DISTANCE_MAPPING[
                Distance.from_name(dataset.config.distance)
            ],
            **collection_params.get("namespace_params", {}),
        }
        resp = requests.post(f"{self.url}/v1/namespaces", json=body, timeout=60)
        if resp.status_code != 201:
            raise RuntimeError(
                f"Failed to create namespace: {resp.status_code} {resp.text}"
            )
        name = resp.json()["name"]
        save_namespace(name)
        print(f"Zeppelin namespace created: {name}")
