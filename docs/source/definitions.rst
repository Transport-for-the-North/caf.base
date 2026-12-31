Data Definitions
================

Overview of the different definitions used within :mod:`caf.base`.

.. toctree::
    :maxdepth: 1

    _generated/segments

Translating between segments
----------------------------

To group detailed values, define a lookup on either segment. For example,
the ``direction`` definition lists the purposes belonging to each direction.
You can use that definition to group trips by direction without maintaining
a separate purpose-to-direction CSV.

.. code-block:: python

    from caf.base.segments import SegmentsSuper

    purpose = SegmentsSuper.PURPOSE.get_segment()
    direction, lookup = purpose.translate_segment("direction")
    assert lookup.loc[1] == 1    # home-based
    assert lookup.loc[11] == 0   # non-home-based

Each detailed value must have exactly one group. A lookup that only describes
some compatible pairs, or allows several groups for the same value, cannot
safely aggregate totals. The series follows the detailed segment's value order.
Use ``direction.translate_segment(purpose, reverse=True)`` to repeat a value
such as a growth rate for every matching purpose. Doing this with trip counts
would duplicate trips.

Explicit tables in ``seg_translations`` take precedence. Keep a CSV for
translations with factors. As before, ``translate_segment`` returns the two
columns of codes and does not apply the factors.
