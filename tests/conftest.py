import pytest

from greenlight import demo


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("data")
    demo.write(folder)
    return folder
