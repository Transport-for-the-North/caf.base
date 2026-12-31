# -*- coding: utf-8 -*-
"""Module defining Segments class and enumeration."""

# Built-Ins
import enum
import re
from pathlib import Path
from typing import Optional, Self

# Third Party
import pandas as pd
import pydantic
from caf.toolkit import BaseConfig
from pydantic import ConfigDict, dataclasses


# # # CLASSES # # #
@dataclasses.dataclass
class Exclusion:
    """
    Class to define exclusions between segments.

    Parameters
    ----------
    other_name: str
        Name of the other segment this exclusion applies to
    exclusions: int
        The value for self segmentation which has exclusions in other
    """

    other_name: str
    exclusions: dict[int, set[int]]

    def build_index(self):
        """Return an index formed of the exclusions."""
        frame = pd.Series(self.exclusions).explode().reset_index()
        return pd.MultiIndex.from_frame(frame, names=["dummy", self.other_name])


class Segment(BaseConfig):
    """
    Class containing info on a Segment, which combined with other Segments form a segmentation.

    Parameters
    ----------
    name: str
        The name of the segmentation. Generally this is short form (e.g. 'p'
        instead of 'purpose')
    values: dict[int, str]
        The values forming the segment. Keys are the values, and values are
        descriptions, e.g. for 'p', 1: 'HB work'. Descriptions don't tend to
        get used in DVectors so can be as verbose as desired for clarity.
    description: str | None
        Optional description of the segment, with explanation of the source
        or usecases.
    alias: str | None
        Optional alias to use when producing filenames (or other names)
        from segmentation slices, if not given then name will be used.
    values_aliases: dict[int, str]
        Optional separate aliases for each value, can be used instead of
        name and value, e.g. "nhb" for direction 0.
    exclusions: list[Exclusion]
        Define incompatibilities between segments. See Correspondence class
    lookups: list[Exclusion]
        Define lookups between segments, essentially the reverse of exclusions.
        More efficient for segments with mappings, e.g. different defintions of age.
    """

    name: str
    values: dict[int, str]
    alias: Optional[str] = None
    description: Optional[str] = None
    values_aliases: dict[int, str] = pydantic.Field(default_factory=dict)
    exclusions: list[Exclusion] = pydantic.Field(default_factory=list)
    lookups: list[Exclusion] = pydantic.Field(default_factory=list)
    model_config = ConfigDict(arbitrary_types_allowed=True)

    # pylint: disable=too-few-public-methods
    # pylint: disable=not-an-iterable
    # Pylint doesn't seem to understand pydantic.Field
    @property
    def exclusion_segs(self):
        """List the names of segs excluded by this one."""
        return [seg.other_name for seg in self.exclusions]

    @property
    def lookup_segs(self):
        """List names of segs with lookups from self."""
        return [seg.other_name for seg in self.lookups]

    # Worth reviewing but I think this is fine
    # pylint: disable=inconsistent-return-statements
    def drop_indices(self, other_seg: str):
        """Return indices to drop based on exclusions."""
        if other_seg not in self.exclusion_segs:
            return None
        for excl in self.exclusions:
            if excl.other_name == other_seg:
                return excl.build_index()

    def lookup_indices(self, other_seg: str):
        """Return indices to include based on lookups."""
        if other_seg not in self.lookup_segs:
            return None
        for lookup in self.lookups:
            if lookup.other_name == other_seg:
                return lookup.build_index()

    # pylint: enable=inconsistent-return-statements

    @property
    def int_values(self) -> list:
        """Return integer values of segment."""
        return list(self.values.keys())

    @property
    def val_to_int(self) -> dict[str, int]:
        """Return a dict of string to integer values of segment."""
        return {val: int_val for int_val, val in self.values.items()}

    def __len__(self):
        """Return length of segment."""
        return len(self.values)

    def get_alias(self) -> str:
        """Get segment alias for use in filenames, if available.

        If Segment alias is None, return the Segment name.

        See Also
        --------
        get_value_alias: to get the alias for a single segment value.
        """
        if self.alias is None:
            return self.name
        return self.alias

    def get_value_alias(self, value: int) -> str:
        """Get value alias if exists, otherwise return name and value int.

        If value doesn't have an alias then returns the segment name alias
        (if exists) and the value in the format "{name}{value}" e.g. "p1".

        See Also
        --------
        get_alias: to get the alias for the segment name.
        """
        if value not in self.values:
            raise ValueError(f"invalid value ({value}) for {self.name} segment")

        # Pylint hasn't picked up the type correctly pylint: disable=no-member
        return self.values_aliases.get(value, f"{self.get_alias()}{value}")

    def value_regex(self) -> str:
        """Generate a regular expression to extract segment values.

        Regular expression will match if name / alias and integers
        are used or if values aliases are used.

        Returns
        -------
        str
            Regular expression where group 1 contains the segment value
            and group 2 contains the segment alias. One, and only one,
            group will have a value for any given match.
        """
        # Using lookahead to make sure second boundary isn't included in
        # the match, so multiple matches can share the same boundary
        # Cannot use look behind because that requires a fixed-width pattern
        boundary = (r"(?:\b|_)", r"(?=\b|_)")

        if self.alias is None:
            name_value = rf"{self.name}(\d+)"
        else:
            name_value = rf"(?:{self.name}|{self.get_alias()})(\d+)"

        # Pylint hasn't picked up the type correctly
        aliases = "|".join(
            i for i in self.values_aliases.values()  # pylint: disable=no-member
        )

        if len(aliases) > 0:
            pattern = f"{boundary[0]}(?:{name_value}|({aliases})){boundary[1]}"
        else:
            pattern = f"{boundary[0]}{name_value}{boundary[1]}"

        return pattern

    def extract_values(self, text: str) -> list[int]:
        """Extract segment values from string.

        Will extract all segment values found in `text` and convert
        to their integer representation. The text can contain multiple
        values for this segment, or other text (including segments) as
        long as a boundary (_ or ' ') separates the segment information.

        Parameters
        ----------
        text : str
            Text to parse, acceptable formats are:
                - "{name|alias}{value}_{name|alias}{value}..."
                - "{value alias}_{value alias}..."
                - "{value alias}_{name|alias}{value}..."

        Returns
        -------
        list[int]
            Segment values found in text.
        """
        pattern = re.compile(self.value_regex(), re.IGNORECASE)
        # Pylint hasn't picked up the type correctly
        values_lookup = {
            j: i for i, j in self.values_aliases.items()  # pylint: disable=no-member
        }

        values = []
        for match_ in pattern.finditer(text):
            # Group 1 contains the integer value
            if match_.group(1) is not None:
                values.append(int(match_.group(1)))
                continue

            # Group 2 contains the value alias
            alias = match_.group(2)
            values.append(values_lookup[alias])

        return values

    @staticmethod
    def _aggregation_lookup(detail: "Segment", target: "Segment") -> pd.Series:
        """Read a translation table or derive a many-to-one mapping from a lookup."""
        folder = Path(__file__).parent / "seg_translations"
        path = folder / f"{detail.name}_to_{target.name}.csv"
        try:
            # Keep explicit tables (including those with factors) authoritative.
            return pd.read_csv(path, index_col=0, usecols=[0, 1]).squeeze("columns")
        except FileNotFoundError:
            pairs = detail.lookup_indices(target.name)
            if pairs is None:
                pairs = target.lookup_indices(detail.name)
                if pairs is None:
                    raise
                pairs = pairs.swaplevel()

        # Lookups also describe compatible combinations. Only a complete,
        # single-valued mapping can aggregate demand without losing or duplicating it.
        pairs = pairs.set_names([detail.name, target.name])
        source, groups = pairs.get_level_values(0), pairs.get_level_values(1)
        lookup = pd.Series(groups, index=source).dropna()
        lookup = lookup[lookup.index.isin(detail.values)]
        if not lookup.index.is_unique:
            raise ValueError(
                f"Cannot translate {detail.name} to {target.name}: multiple targets "
                "for a source value. Use reverse=True to expand an aggregation."
            )
        if len(lookup) != len(detail.values) or not lookup.isin(target.values.keys()).all():
            raise ValueError(
                f"Cannot translate {detail.name} to {target.name}: missing or unknown values."
            )
        return lookup.reindex(detail.int_values)

    def translate_segment(
        self, new_seg: "str | Segment | SegmentsSuper", reverse: bool = False
    ) -> tuple["Segment", pd.Series]:
        """
        Translate self to new_seg.

        Parameters
        ----------
        new_seg: Segment | SegmentsSuper
            The segment to translate to
        reverse: bool = False
            Expand a many-to-one translation in the opposite direction. This
            repeats values and is only appropriate for intensive quantities.

        Returns
        -------
        new_seg: Segment
            The segment being converted to
        lookup: pd.Series
            A lookup describing how to convert from self to new_seg
        """
        if not isinstance(new_seg, (str, Segment, SegmentsSuper)):
            raise TypeError(
                "translate_method expects either an instance of the Segment "
                "class, or a str contained within the SegmentsSuper enum class. "
                f"{type(new_seg)} cannot be handled."
            )
        if isinstance(new_seg, str):
            new_seg = SegmentsSuper(new_seg).get_segment()
        if isinstance(new_seg, SegmentsSuper):
            new_seg = new_seg.get_segment()
        if not isinstance(new_seg, Segment):
            raise TypeError(f"invalid type for new_seg: {type(new_seg)}")

        if reverse:
            # Validate against the complete grouping before selecting the
            # requested groups. A subset still carries the full YAML lookup.
            group = self
            if self.name in SegmentsSuper.values():
                group = SegmentsSuper(self.name).get_segment()
            forward = self._aggregation_lookup(new_seg, group)
            forward = forward[forward.isin(self.int_values)]
            lookup = pd.Series(forward.index, index=pd.Index(forward))
        else:
            lookup = self._aggregation_lookup(self, new_seg)
        return new_seg, lookup

    def translate_exclusion(self, new_seg: str):
        """
        Translate an exclusion from one segment to another.

        Parameters
        ----------
        new_seg: str
            The segment to translate exclusions to. A lookup must exist.
        """
        segs_dir = Path(__file__).parent / "segments"
        new_seg, lookup = self.translate_segment(new_seg)
        update_seg = new_seg.copy()
        exclusions = []
        for exc in self.exclusions:
            from_exc = (
                pd.DataFrame(index=exc.build_index())
                .reset_index()
                .rename(columns={"dummy": self.name})
                .set_index(self.name)
            )
            joined = (
                from_exc.join(lookup)
                .groupby([new_seg.name, exc.other_name])
                .sum()
                .reset_index(level=exc.other_name)
            )
            new_exc = {}
            for ind in joined.index.unique():
                new_exc[ind] = joined.loc[ind].squeeze().to_list()
            exclusions.append(Exclusion(other_name=exc.other_name, exclusions=new_exc))
        if len(update_seg.exclusions) == 0:
            update_seg.exclusions = exclusions
        else:
            update_seg.exclusions += exclusions
        update_seg.save_yaml(segs_dir / f"{new_seg.name}.yml")

    def add_corr_from_df(self, to_seg, exclusion: bool = False):
        """
        Add either a lookup or exclusion to a segment from a lookup file.

        Parameters
        ----------
        to_seg: Segment
            The segment the correlation relates to
        exclusions: bool = False
            Whether to translate as an exclusion or a lookup
        """
        to_seg, lookup = self.translate_segment(to_seg)
        lookup = lookup.squeeze()
        grouped = lookup.groupby(lookup.index)
        corr_dic = {i: group.to_list() for i, group in grouped}
        corr = Exclusion(other_name=to_seg.name, exclusions=corr_dic)
        if exclusion:
            if len(self.exclusions) == 0:
                self.exclusions = [corr]
            else:
                self.exclusions.append(corr)
        else:
            if len(self.lookups) == 0:
                self.lookups = [corr]
            else:
                self.lookups.append(corr)

    # pylint: enable=not-an-iterable


class SegmentsSuper(enum.Enum):
    """
    Getter for predefined segments.

    This should be where segments forming segmentations come from. In most
    cases if a segment is not defined here it should be added, rather than
    defined as a custom segment in a Segmentation.

    See Also
    --------
    :ref:`def-segments`
        for the full list of segment definitions.
    """

    PURPOSE = "p"
    "See :ref:`def-p` in :ref:`data definitions` for details."
    TIMEPERIOD = "tp"
    "See :ref:`def-tp` in :ref:`data definitions` for details."
    MODE = "m"
    "See :ref:`def-m` in :ref:`data definitions` for details."
    GENDER = "g"
    "See :ref:`def-g` in :ref:`data definitions` for details."
    SOC = "soc"
    "See :ref:`def-soc` in :ref:`data definitions` for details."
    CA = "ca"
    "See :ref:`def-ca` in :ref:`data definitions` for details."
    USERCLASS = "userclass"
    "See :ref:`def-userclass` in :ref:`data definitions` for details."
    ACCOMODATION_TYPE_H = "accom_h"
    "See :ref:`def-accom_h` in :ref:`data definitions` for details."
    ACCOMODATION_TYPE_HR = "accom_hr"
    "See :ref:`def-accom_hr` in :ref:`data definitions` for details."
    ADULTS = "adults"
    "See :ref:`def-adults` in :ref:`data definitions` for details."
    CHILDREN = "children"
    "See :ref:`def-children` in :ref:`data definitions` for details."
    CAR_AVAILABILITY = "car_availability"
    "See :ref:`def-car_availability` in :ref:`data definitions` for details."
    AGE = "age_9"
    "See :ref:`def-age_9` in :ref:`data definitions` for details."
    AGE_11 = "age_11"
    "See :ref:`def-age_11` in :ref:`data definitions` for details."
    AGE_AGG = "age_5"
    "See :ref:`def-age_5` in :ref:`data definitions` for details."
    AGE_NTEM = "age_ntem"
    "See :ref:`def-age_ntem` in :ref:`data definitions` for details."
    AGE_EDGE = "age_edge"
    "See :ref:`def-age_edge` in :ref:`data definitions` for details."
    GENDER_3 = "gender_3"
    "See :ref:`def-gender_3` in :ref:`data definitions` for details."
    ECONOMIC_STATUS = "economic_status"
    "See :ref:`def-economic_status` in :ref:`data definitions` for details."
    POP_EMP = "pop_emp"
    "See :ref:`def-pop_emp` in :ref:`data definitions` for details."
    POP_ECON = "pop_econ"
    "See :ref:`def-pop_econ` in :ref:`data definitions` for details."
    NS_SEC = "ns_sec"
    "See :ref:`def-ns_sec` in :ref:`data definitions` for details."
    AWS = "aws"
    "See :ref:`def-aws` in :ref:`data definitions` for details."
    HH_TYPE = "hh_type"
    "See :ref:`def-hh_type` in :ref:`data definitions` for details."
    ADULT_NSSEC = "adult_nssec"
    "See :ref:`def-adult_nssec` in :ref:`data definitions` for details."
    SIC_1 = "sic_1_digit"
    "See :ref:`def-sic_1_digit` in :ref:`data definitions` for details."
    SIC_2 = "sic_2_digit"
    "See :ref:`def-sic_2_digit` in :ref:`data definitions` for details."
    SIC_4 = "sic_4_digit"
    "See :ref:`def-sic_4_digit` in :ref:`data definitions` for details."
    STATUS_APS = "status_aps"
    "See :ref:`def-status_aps` in :ref:`data definitions` for details."
    NORCOM_0V1 = "norcom_0v1+"
    "See :ref:`def-norcom_0v1+` in :ref:`data definitions` for details."
    TOTAL = "total"
    "See :ref:`def-total` in :ref:`data definitions` for details."
    DIRECTION = "direction"
    "See :ref:`def-direction` in :ref:`data definitions` for details."
    DIRECTION_OD = "direction_od"
    "See :ref:`def-direction_od` in :ref:`data definitions` for details."
    NORMS_UC_OD = "norms_uc_od"
    "See :ref:`def-norms_uc_od` in :ref:`data definitions` for details."
    NORMS_UC_PA = "norms_uc_pa"
    "See :ref:`def-norms_uc_pa` in :ref:`data definitions` for details."

    @classmethod
    def values(cls):
        """Return values from class."""
        return [e.value for e in cls]

    def get_segment(self, subset: Optional[list[int]] = None):
        """
        Get a segment.

        Parameters
        ----------
        subset: Define a subset of the segment being got. The integers in subset
        must appear in the asked for segment.
        """
        segs_dir = Path(__file__).parent / "segments"
        try:
            seg = Segment.load_yaml(segs_dir / f"{self.value}.yml")
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Could not find a segment saved at {segs_dir / self.value}.yml."
                f"This means an enum has been defined, but a segment has not, so this "
                f"is probably a placeholder."
            ) from exc

        if subset:
            if seg is not None:
                seg.values = {i: j for i, j in seg.values.items() if i in subset}
        return seg

    @classmethod
    def _missing_(cls, value) -> Self:
        """Normalise value and compare to segments."""
        original = value
        value = str(value).strip().lower()
        value = re.sub(r"\s+", "_", value)

        for i in cls:
            if i.value == value:
                return i

        raise ValueError(f"invalid SegmentsSuper: {original!r}")


class SegConverter(enum.Enum):
    """Enum class for converting segment combos."""

    AG_G = "ag_g"
    APOPEMP_AWS = "apopemp_aws"
    CARADULT_HHTYPE = "caradult_hhtype"
    NSSEC_ADULT = "nssec_adult"

    def get_conversion(self):
        """Get a conversion for the enum."""
        if self == SegConverter.AG_G:
            from_ind = pd.MultiIndex.from_tuples(
                [
                    (1, 1),
                    (2, 1),
                    (3, 1),
                    (1, 2),
                    (2, 2),
                    (3, 2),
                    (4, 1),
                    (5, 1),
                    (6, 1),
                    (7, 1),
                    (8, 1),
                    (9, 1),
                    (4, 2),
                    (5, 2),
                    (6, 2),
                    (7, 2),
                    (8, 2),
                    (9, 2),
                ],
                names=["age_9", "g"],
            )
            to_vals = [
                1,
                1,
                1,
                1,
                1,
                1,
                2,
                2,
                2,
                2,
                2,
                2,
                3,
                3,
                3,
                3,
                3,
                3,
            ]
            return pd.DataFrame(index=from_ind, data={"gender_3": to_vals})
        if self == SegConverter.APOPEMP_AWS:
            from_ind = pd.MultiIndex.from_tuples(
                [
                    (9, 1),
                    (9, 2),
                    (9, 3),
                    (9, 4),
                    (9, 5),
                    (1, 1),
                    (1, 2),
                    (1, 3),
                    (1, 4),
                    (1, 5),
                    (2, 1),
                    (2, 2),
                    (2, 3),
                    (2, 4),
                    (2, 5),
                    (3, 1),
                    (3, 2),
                    (3, 3),
                    (3, 4),
                    (3, 5),
                    (4, 1),
                    (5, 1),
                    (6, 1),
                    (7, 1),
                    (8, 1),
                    (4, 2),
                    (5, 2),
                    (6, 2),
                    (7, 2),
                    (8, 2),
                    (4, 3),
                    (5, 3),
                    (6, 3),
                    (7, 3),
                    (8, 3),
                    (4, 4),
                    (5, 4),
                    (6, 4),
                    (7, 4),
                    (8, 4),
                ],
                names=["age_9", "pop_emp"],
            )

            to_vals = [
                6,
                6,
                6,
                6,
                6,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                2,
                2,
                2,
                2,
                2,
                3,
                3,
                3,
                3,
                3,
                5,
                5,
                5,
                5,
                5,
                4,
                4,
                4,
                4,
                4,
            ]

            return pd.DataFrame(index=from_ind, data={"aws": to_vals})

        if self == SegConverter.CARADULT_HHTYPE:
            from_ind = pd.MultiIndex.from_tuples(
                [
                    (1, 1),
                    (1, 2),
                    (1, 3),
                    (2, 1),
                    (2, 2),
                    (2, 3),
                    (3, 1),
                    (3, 2),
                    (3, 3),
                ],
                names=["adults", "car_availability"],
            )
            to_vals = [1, 2, 2, 3, 4, 5, 6, 7, 8]

            return pd.DataFrame(index=from_ind, data={"hh_type": to_vals})

        if self == SegConverter.NSSEC_ADULT:
            from_ind = pd.MultiIndex.from_product(
                [range(1, 6), range(1, 4)], names=["ns_sec", "adults"]
            )
            to_vals = range(1, 16)
            return pd.DataFrame(index=from_ind, data={"adult_nssec": to_vals})
        raise ValueError("Invalid input segment.")


# if __name__ == "__main__":
# import os
# from pathlib import Path
#
# cwd = Path(os.getcwd())
# for seg in SegmentsSuper:
#     try:
#         segment = seg.get_segment()
#     except AttributeError:
#         continue
#
#     if segment is not None:
#         segment.save_yaml(cwd / "segments" / f"{seg.value}.yml")
# # # FUNCTIONS # # #
