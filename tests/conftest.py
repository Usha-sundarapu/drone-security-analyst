import pytest

from src.database import Database
from src.frame_indexer import FrameIndexer


@pytest.fixture
def db(tmp_path):
    """Fresh temporary database per test - never touches data/drone_security.db."""
    return Database(tmp_path / "test.db")


@pytest.fixture
def indexer(db):
    idx = FrameIndexer(db)
    idx.initialize()
    return idx


@pytest.fixture
def loaded(indexer):
    indexer.load_sample_data()
    return indexer
