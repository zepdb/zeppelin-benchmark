import os

ZEPPELIN_DEFAULT_PORT = 8080

# Zeppelin generates namespace names server-side (UUID v4), so we persist the
# active namespace name to a file shared across the configure/upload/search
# phases (which run in separate processes).
ZEPPELIN_NAMESPACE_FILE = os.environ.get(
    "ZEPPELIN_NAMESPACE_FILE", "/tmp/zeppelin-bench-namespace.txt"
)


def base_url(host: str, connection_params: dict) -> str:
    port = connection_params.get("port", ZEPPELIN_DEFAULT_PORT)
    return f"http://{host}:{port}"


def save_namespace(name: str):
    with open(ZEPPELIN_NAMESPACE_FILE, "w") as f:
        f.write(name)


def load_namespace() -> str:
    with open(ZEPPELIN_NAMESPACE_FILE) as f:
        return f.read().strip()
