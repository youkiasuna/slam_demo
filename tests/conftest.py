import pytest

# test_distill.py 需要 PyTorch（只在 depth 環境）；default 環境不收集。
# 用 collect_ignore 沒效：環境裡的 ament pytest 外掛先回答了 pytest_ignore_collect，所以自己加 tryfirst 的 hook。
try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@pytest.hookimpl(tryfirst=True)
def pytest_ignore_collect(collection_path, config):
    if not HAS_TORCH and collection_path.name == "test_distill.py":
        return True
    return None
