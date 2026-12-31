"""Translation through the public Segment, Segmentation and DVector APIs."""

# Third Party
import pandas as pd
import pytest

# Local Imports
from caf.base.data_structures import DVector
from caf.base.segmentation import Segmentation, SegmentationInput
from caf.base.segments import Exclusion, Segment, SegmentsSuper


@pytest.mark.parametrize(
    "source,target",
    [
        ("age_9", "age_ntem"),
        ("age_11", "age_ntem"),
        ("car_availability", "norcom_0v1+"),
        ("economic_status", "status_aps"),
        ("hh_type", "ca"),
        ("p", "userclass"),
        ("sic_2_digit", "sic_1_digit"),
        ("sic_4_digit", "sic_1_digit"),
        ("sic_4_digit", "sic_2_digit"),
    ],
)
def test_builtin_aggregations(source: str, target: str) -> None:
    """Each detailed value has one group and can be recovered in reverse."""
    detail = SegmentsSuper(source).get_segment()
    group, lookup = detail.translate_segment(target)
    assert lookup.index.name == source
    assert lookup.name == target
    assert lookup.index.is_unique
    assert set(lookup.index) == set(detail.values)
    assert set(lookup) == set(group.values)
    _, reverse = group.translate_segment(detail, reverse=True)
    pd.testing.assert_series_equal(reverse, pd.Series(lookup.index, index=pd.Index(lookup)))


def test_translate_custom_segment() -> None:
    """A single match must still produce a named Series, even for custom segments."""
    detail = Segment(
        name="detail",
        values={101: "Walk"},
        lookups=[Exclusion(other_name="group", exclusions={101: {5}})],
    )
    group = Segment(name="group", values={5: "Active"})
    original = Segmentation(
        SegmentationInput(naming_order=["detail"], custom_segments=[detail])
    )
    converted, lookup = original.translate_segment("detail", group)
    assert converted.names == ["group"]
    assert original.names == ["detail"]
    pd.testing.assert_series_equal(
        lookup, pd.Series([5], index=pd.Index([101], name="detail"), name="group")
    )


def test_purpose_to_direction() -> None:
    """A lookup on the aggregate segment can replace a separate CSV."""
    purpose = SegmentsSuper.PURPOSE.get_segment()
    direction, lookup = purpose.translate_segment("direction")
    assert lookup.loc[1] == 1
    assert lookup.loc[11] == 0
    _, reverse = direction.translate_segment(purpose, reverse=True)
    assert reverse.loc[0].tolist() == list(range(11, 19))


def test_direction_requires_explicit_reverse() -> None:
    """Expanding an aggregate without factors would duplicate demand."""
    with pytest.raises(ValueError, match="multiple"):
        SegmentsSuper.DIRECTION.get_segment().translate_segment("p")


def test_partial_lookup() -> None:
    """A partial compatibility relation cannot safely aggregate a whole segment."""
    detail = Segment(name="detail", values={1: "Walk", 2: "Bus"})
    group = Segment(
        name="group",
        values={5: "Active"},
        lookups=[Exclusion(other_name="detail", exclusions={5: {1}})],
    )
    with pytest.raises(ValueError, match="missing"):
        detail.translate_segment(group)


def test_subset_translation() -> None:
    """A new segmentation should neither retain obsolete subsets nor alter the input."""
    original = Segmentation(
        SegmentationInput(
            naming_order=["age_9"],
            enum_segments=[SegmentsSuper.AGE],
            subsets={"age_9": [3, 4]},
        )
    )
    converted, lookup = original.translate_segment("age_9", "age_ntem")
    assert original.input.subsets == {"age_9": [3, 4]}
    assert converted.input.subsets == {}
    assert lookup.to_dict() == {3: 1, 4: 2}
    retained, _ = original.translate_segment("age_9", "age_ntem", drop_from=False)
    assert retained.ind().tolist() == [(3, 1), (4, 2)]


def test_missing_translation() -> None:
    """Keep the established exception for a pair with no mapping."""
    with pytest.raises(FileNotFoundError):
        SegmentsSuper.AGE_11.get_segment().translate_segment("ca")


@pytest.mark.parametrize("drop", [True, False])
def test_expand_subset(drop: bool) -> None:
    """A subset on the aggregate axis limits the detailed rows too."""
    original = Segmentation(
        SegmentationInput(
            naming_order=["age_ntem"],
            enum_segments=[SegmentsSuper.AGE_NTEM],
            subsets={"age_ntem": [1, 3]},
        )
    )
    data = pd.Series([2.5, 4.5], index=original.ind())
    result = DVector(segmentation=original, import_data=data).translate_segment(
        "age_ntem", "age_9", reverse=True, drop_from=drop
    )
    assert result.segmentation.get_segment_values("age_9") == [1, 2, 3, 9]
    assert result.data.tolist() == [2.5, 2.5, 2.5, 4.5]
    assert original.input.subsets == {"age_ntem": [1, 3]}


@pytest.mark.parametrize("drop", [True, False])
def test_single_detail_value(drop: bool) -> None:
    """A single rate can map to exactly one row and must keep its labelled index."""
    original = Segmentation(
        SegmentationInput(
            naming_order=["age_ntem"],
            enum_segments=[SegmentsSuper.AGE_NTEM],
            subsets={"age_ntem": [3]},
        )
    )
    data = pd.Series([3.5], index=original.ind(), name="val")
    result = DVector(segmentation=original, import_data=data).translate_segment(
        "age_ntem", "age_9", reverse=True, drop_from=drop
    )
    assert isinstance(result.data, pd.Series)
    assert result.data.to_dict() == ({9: 3.5} if drop else {(3, 9): 3.5})


def test_factored_translation() -> None:
    """The CSV with factors still supplies its full set of pairs in both directions."""
    age = SegmentsSuper.AGE.get_segment()
    edge, lookup = age.translate_segment("age_edge")
    assert len(lookup) == 12
    assert lookup.loc[3].tolist() == [1, 2]
    _, reverse = edge.translate_segment(age, reverse=True)
    assert reverse.loc[2].tolist() == [3, 4, 5]


def test_age_aggregation() -> None:
    """Check the age band boundaries and demand totals through DVector."""
    original = Segmentation(
        SegmentationInput(naming_order=["age_9"], enum_segments=[SegmentsSuper.AGE])
    )
    data = pd.Series(range(1, 10), index=original.ind(), name="demand")
    result = DVector(segmentation=original, import_data=data).translate_segment(
        "age_9", "age_ntem"
    )
    assert result.data.squeeze().tolist() == [6, 30, 9]
    assert result.data.sum() == data.sum()


@pytest.mark.parametrize("drop", [True, False])
def test_expand_rates(drop: bool) -> None:
    """Expansion repeats each rate within its own group, keeping other dimensions."""
    original = Segmentation(
        SegmentationInput(
            naming_order=["ca", "age_ntem"],
            enum_segments=[SegmentsSuper.CA, SegmentsSuper.AGE_NTEM],
        )
    )
    data = pd.Series(
        [10 * ca + age for ca, age in original.ind()], index=original.ind(), name="val"
    )
    result = DVector(segmentation=original, import_data=data).translate_segment(
        original.get_segment("age_ntem"), "age_9", reverse=True, drop_from=drop
    )
    expected_names = ["ca", "age_9"] if drop else ["ca", "age_ntem", "age_9"]
    assert result.data.index.names == expected_names
    assert len(result.data) == 18
    for (ca, *group, age), rate in result.data.items():
        band = 1 if age <= 3 else 2 if age <= 8 else 3
        assert rate == 10 * ca + band
        if not drop:
            assert group == [band]
