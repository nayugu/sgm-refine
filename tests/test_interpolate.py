import pytest
import torch

from eval.interpolate import interpolate_background


def make(rows):
    """Build (disp, mask) from nested lists, with None marking invalid pixels."""
    disp = torch.tensor([[0.0 if v is None else float(v) for v in r] for r in rows])
    mask = torch.tensor([[v is not None for v in r] for r in rows])
    return disp, mask


def test_interior_hole_uses_smaller_neighbor():
    # A hole between 10 and 20 takes the background (smaller) value.
    disp, mask = make([[10, None, None, 20]])
    out, _ = interpolate_background(disp, mask)
    assert torch.equal(out, torch.tensor([[10.0, 10.0, 10.0, 20.0]]))


def test_interior_hole_smaller_on_right():
    # The minimum is taken regardless of which side it's on.
    disp, mask = make([[7, None, 3]])
    out, _ = interpolate_background(disp, mask)
    assert torch.equal(out, torch.tensor([[7.0, 3.0, 3.0]]))


def test_left_edge_hole_extrapolates():
    # No valid pixel on the left, so copy the first valid value leftward.
    disp, mask = make([[None, None, 15, 30]])
    out, _ = interpolate_background(disp, mask)
    assert torch.equal(out, torch.tensor([[15.0, 15.0, 15.0, 30.0]]))


def test_right_edge_hole_extrapolates():
    # No valid pixel on the right, so copy the last valid value rightward.
    disp, mask = make([[30, 15, None, None]])
    out, _ = interpolate_background(disp, mask)
    assert torch.equal(out, torch.tensor([[30.0, 15.0, 15.0, 15.0]]))


def test_several_values_in_one_row():
    # Several holes and several distinct valid values: catches overwriting
    # bugs (e.g. a missing break in the extrapolation loops).
    disp, mask = make([[5, None, 8, None, None, 12, 20, None]])
    out, _ = interpolate_background(disp, mask)
    expected = torch.tensor([[5.0, 5.0, 8.0, 8.0, 8.0, 12.0, 20.0, 20.0]])
    assert torch.equal(out, expected)


def test_empty_top_row_filled_from_below():
    disp, mask = make([[None, None, None], [1, 2, 3]])
    out, _ = interpolate_background(disp, mask)
    assert torch.equal(out, torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]))


def test_empty_bottom_row_filled_from_above():
    disp, mask = make([[1, 2, 3], [None, None, None]])
    out, _ = interpolate_background(disp, mask)
    assert torch.equal(out, torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]))


def test_fully_valid_input_unchanged():
    disp, mask = make([[1, 2], [3, 4]])
    out, _ = interpolate_background(disp, mask)
    assert torch.equal(out, disp)


def test_valid_pixels_never_change():
    disp, mask = make([[5, None, 8, None], [None, 3, None, 9]])
    out, _ = interpolate_background(disp, mask)
    assert torch.equal(out[mask], disp[mask])


def test_output_mask_all_true():
    disp, mask = make([[None, 4, None], [6, None, None]])
    _, out_mask = interpolate_background(disp, mask)
    assert out_mask.all()


def test_inputs_not_modified():
    disp, mask = make([[10, None, 20], [None, None, 5]])
    disp_before, mask_before = disp.clone(), mask.clone()
    interpolate_background(disp, mask)
    assert torch.equal(disp, disp_before)
    assert torch.equal(mask, mask_before)


def test_empty_middle_row_raises():
    # KITTI's procedure can't fill an empty row between valid rows.
    disp, mask = make([[1, 2], [None, None], [3, 4]])
    with pytest.raises(ValueError):
        interpolate_background(disp, mask)
