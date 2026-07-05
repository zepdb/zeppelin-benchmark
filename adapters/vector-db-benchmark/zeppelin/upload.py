import time
from typing import List

import requests

from dataset_reader.base_reader import Record
from engine.base_client.upload import BaseUploader
from engine.clients.zeppelin.config import base_url, load_namespace

COMPACTION_POLL_INTERVAL_S = 5
COMPACTION_TIMEOUT_S = 3600


class ZeppelinUploader(BaseUploader):
    url = None
    namespace = None
    session = None
    upload_params = {}
    dimensions = None

    @classmethod
    def init_client(cls, host, distance, connection_params, upload_params):
        cls.url = base_url(host, connection_params)
        cls.namespace = load_namespace()
        cls.upload_params = upload_params
        cls.session = requests.Session()

    @classmethod
    def upload_batch(cls, batch: List[Record]):
        vectors = []
        for record in batch:
            entry = {"id": str(record.id), "values": record.vector}
            if record.metadata:
                entry["attributes"] = record.metadata
            vectors.append(entry)
        if cls.dimensions is None and vectors:
            cls.dimensions = len(vectors[0]["values"])
        resp = cls.session.post(
            f"{cls.url}/v1/namespaces/{cls.namespace}/vectors",
            json={"vectors": vectors},
            timeout=300,
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"Upsert failed: {resp.status_code} {resp.text[:500]}"
            )

    @classmethod
    def post_upload(cls, distance):
        # Zeppelin has no on-demand compaction endpoint; the background
        # compactor folds WAL fragments into IVF segments based on
        # count/age/size triggers. Poll a strong-consistency probe query until
        # the manifest shows zero uncompacted WAL fragments and at least one
        # segment, so the search phase hits the IVF index instead of a WAL
        # scan.
        meta = cls.session.get(
            f"{cls.url}/v1/namespaces/{cls.namespace}", timeout=60
        )
        meta.raise_for_status()
        dims = meta.json()["dimensions"]
        probe = {
            "vector": [0.0] * dims,
            "top_k": 1,
            "consistency": "strong",
        }
        deadline = time.time() + COMPACTION_TIMEOUT_S
        start = time.time()
        while True:
            resp = cls.session.post(
                f"{cls.url}/v1/namespaces/{cls.namespace}/query",
                json=probe,
                timeout=300,
            )
            if resp.status_code == 200:
                body = resp.json()
                fragments = body.get("scanned_fragments", 0)
                segments = body.get("scanned_segments", 0)
                if fragments == 0 and segments >= 1:
                    wait = time.time() - start
                    print(f"Compaction complete after {wait:.1f}s "
                          f"(segments={segments})")
                    return {"compaction_wait_s": wait, "segments": segments}
                print(
                    f"Waiting for compaction: fragments={fragments} "
                    f"segments={segments}"
                )
            else:
                print(f"Compaction probe error: {resp.status_code} {resp.text[:200]}")
            if time.time() > deadline:
                raise RuntimeError("Timed out waiting for Zeppelin compaction")
            time.sleep(COMPACTION_POLL_INTERVAL_S)

    @classmethod
    def delete_client(cls):
        if cls.session is not None:
            cls.session.close()
            cls.session = None
