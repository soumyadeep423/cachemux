"""Phase 0 smoke test: the package imports and reports a version.

Trivial on purpose. Its job is to prove the project layout and the editable
install are wired correctly, so that later failures are real failures and not
import-path problems.
"""
import cachemux


def test_package_imports():
    assert cachemux.__version__ == "0.0.1"
