from typing import List, Tuple

import requests

from dataset_reader.base_reader import Query
from engine.base_client.search import BaseSearcher
from engine.clients.zeppelin.config import base_url, load_namespace


class ZeppelinSearcher(BaseSearcher):
    url = None
    namespace = None
    session = None
    search_params = {}

    @classmethod
    def init_client(cls, host, distance, connection_params: dict, search_params: dict):
        cls.url = base_url(host, connection_params)
        cls.namespace = load_namespace()
        cls.search_params = search_params
        cls.session = requests.Session()

    @classmethod
    def search_one(cls, query: Query, top: int) -> List[Tuple[int, float]]:
        config = cls.search_params.get("config", {})
        body = {
            "vector": query.vector,
            "top_k": top,
            "consistency": config.get("consistency", "eventual"),
        }
        nprobe = config.get("nprobe")
        if nprobe is not None:
            body["nprobe"] = nprobe
        resp = cls.session.post(
            f"{cls.url}/v1/namespaces/{cls.namespace}/query",
            json=body,
            timeout=60,
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"Query failed: {resp.status_code} {resp.text[:500]}"
            )
        return [(int(hit["id"]), hit["score"]) for hit in resp.json()["results"]]

    @classmethod
    def delete_client(cls):
        if cls.session is not None:
            cls.session.close()
            cls.session = None
