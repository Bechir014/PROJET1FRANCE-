import numpy as np
import pytest

from predictive_maintenance.data import split_features_target
from predictive_maintenance.preprocessing import build_preprocessor, stratified_splits


def test_preprocessor_transforms_only_selected_features(sample_data):
    features, target = split_features_target(sample_data)
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(features, target)

    assert transformed.shape[0] == len(sample_data)
    assert len(preprocessor.get_feature_names_out()) == transformed.shape[1]


def test_stratified_splits_are_disjoint_and_reproducible(sample_data):
    features, target = split_features_target(sample_data)
    first = stratified_splits(features, target, random_state=7)
    second = stratified_splits(features, target, random_state=7)

    assert len(first.X_train) + len(first.X_validation) + len(first.X_test) == len(sample_data)
    assert set(first.X_train.index).isdisjoint(first.X_validation.index)
    assert set(first.X_train.index).isdisjoint(first.X_test.index)
    assert np.array_equal(first.y_test.to_numpy(), second.y_test.to_numpy())
    assert first.y_train.mean() == pytest.approx(target.mean(), abs=0.02)


def test_invalid_split_fraction_is_rejected(sample_data):
    features, target = split_features_target(sample_data)
    with pytest.raises(ValueError, match="between 0 and 1"):
        stratified_splits(features, target, test_size=1)

