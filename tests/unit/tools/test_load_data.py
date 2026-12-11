import os
from urllib.error import URLError
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from fedot_ind.tools import loader as dataset_loader
from fedot_ind.tools.loader import DataLoader, resolve_dataset_parent_path
from fedot_ind.tools.serialisation.path_lib import EXAMPLES_DATA_PATH

MOCK_LOADER = DataLoader(dataset_name='mock')


def test_init_loader():
    ds_name = 'name'
    path = '.'
    loader = DataLoader(dataset_name=ds_name, folder=path)
    assert loader.dataset_name == ds_name
    assert loader.folder == path


@pytest.fixture
def local_archive(tmp_path, monkeypatch):
    source_url = 'https://datasets.invalid'
    monkeypatch.setattr(dataset_loader, 'PROJECT_PATH', str(tmp_path))

    def create(dataset_name, suffix, train, test):
        def retrieve(url, filename):
            assert url == f'{source_url}/{dataset_name}.zip'
            with ZipFile(filename, 'w') as archive:
                archive.writestr(f'{dataset_name}_TRAIN.{suffix}', train)
                archive.writestr(f'{dataset_name}_TEST.{suffix}', test)
            return filename, None

        monkeypatch.setattr(dataset_loader.request, 'urlretrieve', retrieve)
        return DataLoader(dataset_name, folder=str(tmp_path / 'datasets'), source_url=source_url)

    return create


def test_load_multivariate_data(local_archive):
    header = '@problemName tiny_multi\n@timestamps false\n@univariate false\n@classLabel true 0 1\n@data\n'
    loader = local_archive('tiny_multi', 'ts',
                           header + '1,2,3:4,5,6:0\n7,8,9:10,11,12:1\n',
                           header + '13,14,15:16,17,18:1\n')
    train_data, test_data = loader.load_data()
    x_train, y_train = train_data
    x_test, y_test = test_data
    order = np.argsort(y_train)
    np.testing.assert_array_equal(x_train[order], [[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]])
    np.testing.assert_array_equal(y_train[order], [0, 1])
    np.testing.assert_array_equal(x_test, [[[13, 14, 15], [16, 17, 18]]])
    np.testing.assert_array_equal(y_test, [1])


def test_load_univariate_data(local_archive, monkeypatch):
    loader = local_archive('tiny_uni', 'tsv', '0\t1\t2\t3\n1\t4\t5\t6\n', '1\t7\t8\t9\n')
    train_data, test_data = loader.load_data()
    x_train, y_train = train_data
    x_test, y_test = test_data
    order = np.argsort(y_train)
    np.testing.assert_array_equal(x_train.iloc[order], [[1, 2, 3], [4, 5, 6]])
    np.testing.assert_array_equal(y_train[order], [0, 1])
    np.testing.assert_array_equal(x_test, [[7, 8, 9]])
    np.testing.assert_array_equal(y_test, [1])

    def unexpected_download(*args):
        pytest.fail('A cached dataset must not be downloaded again')

    monkeypatch.setattr(dataset_loader.request, 'urlretrieve', unexpected_download)
    _, (cached_x_test, cached_y_test) = loader.load_data()
    np.testing.assert_array_equal(cached_x_test, x_test)
    np.testing.assert_array_equal(cached_y_test, y_test)


def test_load_fake_data(tmp_path, monkeypatch):
    def unavailable_archive(url, filename):
        raise URLError('dataset not available')

    monkeypatch.setattr(dataset_loader, 'PROJECT_PATH', str(tmp_path))
    monkeypatch.setattr(dataset_loader.request, 'urlretrieve', unavailable_archive)
    with pytest.raises(URLError, match='dataset not available'):
        DataLoader('missing_dataset', folder=str(tmp_path)).load_data()


def test__load_from_tsfile_to_dataframe():
    DataLoader('AppliancesEnergy', folder=EXAMPLES_DATA_PATH).load_data()
    path = os.path.join(EXAMPLES_DATA_PATH, 'AppliancesEnergy/AppliancesEnergy_TEST.ts')
    x, y = MOCK_LOADER._load_from_tsfile_to_dataframe(full_file_path_and_name=path,
                                                      return_separate_X_and_y=True)
    assert isinstance(x, pd.DataFrame)
    assert isinstance(y, np.ndarray)
    assert x.shape[0] == y.shape[0]


def test_predict_encoding():
    DataLoader('AppliancesEnergy', folder=EXAMPLES_DATA_PATH).load_data()
    path = os.path.join(EXAMPLES_DATA_PATH, 'AppliancesEnergy/AppliancesEnergy_TEST.ts')
    encoding = MOCK_LOADER.predict_encoding(file_path=path)
    assert encoding is not None


@pytest.mark.parametrize('func, dataset_name', [
    (MOCK_LOADER.read_txt_files, 'ItalyPowerDemand_fake'),
    (MOCK_LOADER.read_ts_files, 'ItalyPowerDemand_fake'),
    (MOCK_LOADER.read_arff_files, 'ItalyPowerDemand_fake'),
    (MOCK_LOADER.read_train_test_files, 'ItalyPowerDemand_fake'),
    (MOCK_LOADER.read_tsv_or_csv, 'ItalyPowerDemand_fake'),
])
def test_read_train_test_files(func, dataset_name):
    data_path = EXAMPLES_DATA_PATH
    resolved_data_path = resolve_dataset_parent_path(data_path, dataset_name)

    assert resolved_data_path.endswith(os.path.join('examples', 'utils', 'data', 'ts_classification'))
    assert np.all(
        [attr is not None for attr in func(dataset_name=dataset_name, data_path=data_path)]
    )
