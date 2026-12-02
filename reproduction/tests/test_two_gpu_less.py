import numpy as np
import pytest

from date_lm_project.two_gpu_less import (
    merge_candidate_score_shards,
    split_candidate_rows,
)


def test_candidate_shards_are_consecutive_and_rejoin_in_original_order():
    rows = [{"data_id": f"candidate-{i}"} for i in range(7)]
    first, second = split_candidate_rows(rows)
    assert [row["data_id"] for row in first] == [f"candidate-{i}" for i in range(4)]
    assert [row["data_id"] for row in second] == [f"candidate-{i}" for i in range(4, 7)]

    left = np.arange(12, dtype=np.float32).reshape(4, 3)
    right = np.arange(9, dtype=np.float32).reshape(3, 3) + 12
    merged = merge_candidate_score_shards([left, right], [4, 3], 3)
    np.testing.assert_array_equal(merged, np.arange(21, dtype=np.float32).reshape(7, 3))


def test_candidate_split_handles_one_row_without_reordering():
    row = {"data_id": "only"}
    first, second = split_candidate_rows([row])
    assert first == [row]
    assert second == []


@pytest.mark.parametrize(
    "shards,counts,n_references",
    [
        ([np.zeros((2, 3), dtype=np.float32)], [1], 3),
        ([np.zeros((2, 3), dtype=np.float32)], [2], 4),
        ([np.zeros((2, 3), dtype=np.float32), np.zeros((1, 3), dtype=np.float64)], [2, 1], 3),
        ([np.asarray([[np.nan]], dtype=np.float32)], [1], 1),
    ],
)
def test_merge_rejects_invalid_worker_outputs(shards, counts, n_references):
    with pytest.raises(ValueError):
        merge_candidate_score_shards(shards, counts, n_references)
