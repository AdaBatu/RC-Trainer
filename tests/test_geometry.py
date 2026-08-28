from __future__ import annotations

import pytest
import trimesh

from rc_trainer.geometry import derive_wing_reference


def test_wing_reference_is_derived_from_planform_projection():
    wing = trimesh.creation.box(extents=(0.30, 1.60, 0.05))
    reference = derive_wing_reference(wing)
    assert reference["area_m2"] == pytest.approx(0.48)
    assert reference["span_m"] == pytest.approx(1.60)
    assert reference["chord_m"] == pytest.approx(0.30)
