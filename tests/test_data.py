import pytest

from blp27.data import LANGS, load_split

FIELDS = {"id", "lang", "region", "category", "question", "answer"}


@pytest.mark.parametrize("split", ["train", "dev", "dev_test"])
def test_split_schema(split):
    rows = load_split(split)
    assert all(FIELDS <= row.keys() for row in rows)
    assert {row["lang"] for row in rows} == set(LANGS)
    assert len({row["id"] for row in rows}) == len(rows)


def test_dev_test_is_disjoint_from_training_data():
    train_ids = {row["id"] for split in ("train", "dev") for row in load_split(split)}
    assert not train_ids & {row["id"] for row in load_split("dev_test")}


def test_load_split_filters_languages():
    assert {row["lang"] for row in load_split("dev", langs=("as",))} == {"as"}
