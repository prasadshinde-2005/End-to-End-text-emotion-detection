import numpy as np

data = np.load("Artifacts_colab/processed_data.npz")

x_train = data["x_train"]
y_train = data["y_train"]


def test_data_not_empty():
    assert len(x_train) > 0


def test_missing_values():
    assert not np.isnan(x_train).any()


def test_data_length():
    assert len(x_train) == len(y_train)


def test_input_shape():
    assert x_train.shape[1] == 66


def test_number_of_classes():
    assert len(np.unique(y_train)) == 6


def test_valid_labels():
    assert np.isin(y_train, [0, 1, 2, 3, 4, 5]).all()