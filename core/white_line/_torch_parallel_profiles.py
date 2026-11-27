"""Projection-guided stripe evidence implemented with PyTorch tensor operators."""
from functools import lru_cache

import torch
import torch.nn.functional as F


@lru_cache(maxsize=8)
def _lattices(device):
    options = dict(device=device, dtype=torch.float32)
    return (torch.arange(160, **options), torch.arange(-64, 65, **options),
            torch.arange(-32, 33, **options) / 32., torch.tensor([.8, 1., 1.22], **options),
            torch.tensor([.9, 1., .9], **options))


def _bilinear_luma(frame, mask, x, y, image_size):
    if image_size is not None and image_size.ndim == 2:
        height, width, xmin, ymin, first = image_size[:, :, None, None].unbind(1)
        xmax, ymax = xmin + width - 1, ymin + height - 1
        clipped_x = torch.maximum(torch.minimum(x, xmax), xmin)
        clipped_y = torch.maximum(torch.minimum(y, ymax), ymin)
    else:
        height, width = frame.shape[:2] if image_size is None else image_size.unbind()
        xmin = ymin = 0
        xmax, ymax = width-1, height-1
        clipped_x = x.clamp(0, xmax) if image_size is None else torch.minimum(x.clamp_min(0.), xmax)
        clipped_y = y.clamp(0, ymax) if image_size is None else torch.minimum(y.clamp_min(0.), ymax)
    valid = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
    x0, y0 = clipped_x.long(), clipped_y.long()
    tx, ty = clipped_x - x0, clipped_y - y0
    right, bottom = x0 < xmax, y0 < ymax
    # Gather only the four BGR neighbours of each requested position. A float
    # conversion of the full input image would make work depend on ROI area.
    if image_size is not None and image_size.ndim == 2:
        base = (y0-ymin)*width + (x0-xmin) + first
    else:
        base = y0*width+x0
    next_row = base+bottom*width
    corners = torch.stack((base, base+right, next_row, next_row+right), -1)
    if frame.ndim == 1:
        luminance = frame.index_select(0, corners.flatten()).view_as(corners)
    else:
        colors = frame.reshape(-1, 3)[corners]
        luminance = _luma(colors)
    a, b, c, d = luminance.unbind(-1)
    if mask is not None:
        ma, mb, mc, md = mask.reshape(-1)[corners].bool().unbind(-1)
        occluded = ma | ((tx > .001) & mb) | ((ty > .001) & (mc | ((tx > .001) & md)))
        valid = valid & ~occluded
    signal = torch.lerp(torch.lerp(a, b, tx), torch.lerp(c, d, tx), ty)
    return signal.masked_fill(~valid, -1.)


def _luma(colors):
    blue, green, red = colors.unbind(-1)
    luminance = blue.to(torch.float32).mul_(.114)
    return luminance.add_(green, alpha=.587).add_(red, alpha=.299)


def _stripe_scores(signal, centres, width, step, min_contrast, scales, scale_weights, unit_stride=False):
    # One 1-D bilinear grid sample computes all seven probes at all three
    # width scales. A NaN neighbour invalidates the interval, including when
    # its interpolation weight is zero, as required by normal_sample().
    widths = width[..., None] * scales
    inner = .24 * widths
    outer = (.68*widths+.25).clamp_min(1.25)
    beyond = outer + (.25*widths+.5).clamp_max(2.5)
    # The central probe is identical at all widths. Preserve the order of
    # coordinate arithmetic so an occlusion at an interpolation knot agrees.
    sides = torch.stack((-inner, inner, -outer, outer, -beyond, beyond), dim=-2).flatten(-2)
    probes = F.pad(sides, (1, 0))
    # The profile extent is at least radius + width + 4 pixels, so every
    # probe (including the widest outer probe) lies inside the 129 samples.
    source = signal.masked_fill(signal < 0., float('nan'))
    if unit_stride:
        # With radius 16 and half-pixel steps, successive centres advance by
        # exactly one sample. All 65 centres of a probe share its fraction.
        first = 32. + 2.*probes
        lower = first.floor()
        window = lower.long().clamp_(0,63)[...,None].expand(-1,-1,-1,66)
        neighbours = source.unfold(-1,66,1).gather(2,window)
        samples = torch.lerp(neighbours[..., :-1], neighbours[..., 1:], (first-lower)[...,None])
    else:
        inv_extent = (64.*step).reciprocal()[..., None, None]
        coordinates = (centres[:, None, None, :] + probes[..., None]) * inv_extent
        normalized = coordinates.flatten(0, 1)
        # The height-one source allows X to be reused for Y.
        grid = normalized.unsqueeze(-1).expand(-1, -1, -1, 2)
        samples = F.grid_sample(source.reshape(-1,1,1,129), grid, mode='bilinear', align_corners=True).view_as(coordinates)
    middle = samples[..., :1, :]
    inside_a, inside_b, near_a, near_b, far_a, far_b = samples[..., 1:, :].unflatten(-2, (6, 3)).unbind(-3)
    strength = torch.minimum(torch.lerp(inside_a, middle, .3)-torch.lerp(near_a, far_a, .25),
                             torch.lerp(inside_b, middle, .3)-torch.lerp(near_b, far_b, .25))
    floor = torch.add(min_contrast[:, None, None, None], (near_a-far_a).abs()+(near_b-far_b).abs(), alpha=.1)
    contrast = (strength - floor).clamp_min_(0.)
    quality = (contrast/(contrast+45.)).nan_to_num_(nan=0.)
    return (quality * scale_weights[:, None]).amax(dim=2)


_LOCAL_ROWS = 48


def sample_profiles(frame, mask, plans, counts, num_profiles, image_size=None, unit_stride=False,
                    paired_pixels=False):
    """Return 65 offset scores per profile. A device image_size gives the valid
    H,W of packed pixels when a CUDA graph reuses larger flat input buffers.
    """
    rows, normals, offsets, scales, scale_weights = _lattices(plans.device)
    row = rows[:num_profiles]
    t = row[None, :] / (counts[:, None]-1)
    x, y, dx, dy, length, width0, width1, radius = plans[:, :8].unbind(1)
    along = t * length[:, None]
    base_x = x[:, None] + dx[:, None] * along
    base_y = y[:, None] + dy[:, None] * along
    width = (width0[:, None]+t*(width1-width0)[:, None]).clamp_min_(1.4)
    step = ((radius[:, None]+width+4.)/63.).clamp_min_(.5)
    normal = normals * .5 if unit_stride else normals * step[..., None]
    if paired_pixels:
        # Nominal and blur reviews share a sampling grid and the exact same
        # packed crop. Only their width-dependent stripe probes differ.
        base_x, base_y = base_x[::2], base_y[::2]
        dx, dy, image_size = dx[::2], dy[::2], image_size[::2]
    signal = _bilinear_luma(frame, mask, base_x[..., None]-dy[:, None, None]*normal,
                            base_y[..., None]+dx[:, None, None]*normal, image_size)
    if paired_pixels:
        signal = signal.repeat_interleave(2, dim=0)
    response = _stripe_scores(signal, radius[:, None]*offsets, width, step, plans[:, 9], scales, scale_weights, unit_stride)
    return response.masked_fill_((row[None, :] >= counts[:, None])[..., None], 0.)
