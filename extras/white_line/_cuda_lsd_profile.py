"""Instrumentation for the diagnostic STD-LSD kernel build."""

import re


def instrument(source):
    """Keep both production kernels free of profiling code and stores."""
    preamble = b'''\
__device__ __forceinline__ unsigned long long lsd_timestamp()
{
    unsigned long long ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
    return ns;
}
'''
    replacements = (
        (b'    __device__ int grow(',
         b'    unsigned long long grow_ns = 0, grow_calls = 0, grow_pixels = 0;\n\n'
         b'    __device__ int grow('),
        (b'        angle = angles[seed];',
         b'        const auto grow_start = lsd_timestamp();\n        angle = angles[seed];'),
        (b'        return length;',
         b'        grow_ns += lsd_timestamp() - grow_start;\n'
         b'        ++grow_calls;\n        grow_pixels += length;\n        return length;'),
        (b'    const int pixels = w*h;',
         b'    timing += blockIdx.x * 7;\n'
         b'    if (threadIdx.x == 0) timing[0] = lsd_timestamp();\n'
         b'    const int pixels = w*h;'),
        (b'    const double bin_coef',
         b'    if (threadIdx.x == 0) timing[1] = lsd_timestamp();\n    const double bin_coef'),
        (b'    Tile tile{w, h, angles, grad, used, region',
         b'    timing[2] = lsd_timestamp();\n    Tile tile{w, h, angles, grad, used, region'),
        (b'    out[0] = double(lines);',
         b'    out[0] = double(lines);\n    timing[3] = lsd_timestamp();\n'
         b'    timing[4] = tile.grow_ns;\n    timing[5] = tile.grow_calls;\n    timing[6] = tile.grow_pixels;'),
    )
    source = source.replace(b'\r\n', b'\n')
    for old, new in replacements:
        if source.count(old) != 1:
            raise RuntimeError(f'STD-LSD profiling source marker mismatch: {old!r}')
        source = source.replace(old, new)
    source, signatures = re.subn(rb'(double \*out)\)\n\{',
                                rb'\1, unsigned long long *timing)\n{', source)
    source = source.replace(b'region, sorted, orientations, out);',
                            b'region, sorted, orientations, out, timing);')
    if not signatures:
        raise RuntimeError('STD-LSD profiling kernel signature mismatch')
    return preamble + source


def summarize(timings):
    """Use the slowest tile for the batch's kernel breakdown, since tiles overlap."""
    tile = max(timings, key=lambda row: int(row[3]) - int(row[0]))
    start, gradients_done, sort_done, end, grow, _, _ = map(int, tile)
    return {
        'gradient': (gradients_done - start) / 1e6,
        'bucket': (sort_done - gradients_done) / 1e6,
        'region_grow': grow / 1e6,
        'rectangle_refine': (end - sort_done - grow) / 1e6,
    }
