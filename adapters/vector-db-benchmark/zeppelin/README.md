# Zeppelin adapter for qdrant/vector-db-benchmark

These are preserved adapter/config files for the external
`qdrant/vector-db-benchmark` framework. They are not a first-class Zeppelin
benchmark binary; the primary benchmark harnesses live under `benchmarks/`.

Setup in an upstream clone:

1. Copy `*.py` to `vector-db-benchmark/engine/clients/zeppelin/`.
2. Copy `zeppelin-single-node.json` to
   `vector-db-benchmark/experiments/configurations/`.
3. Register the `zeppelin` engine in `engine/clients/__init__.py` using the
   upstream convention.
