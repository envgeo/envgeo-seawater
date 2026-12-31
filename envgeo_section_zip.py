"""Archive a fixed vertical section, its numerical grid and its observation decisions."""
import csv
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image

from envgeo_contour_package_guide import contour_package_readmes


def build_section_package(figure, png, *, raw, bottom, bottom_source, inputs, observations,
                          settings, chart_kind, x_column, variable, unit):
    prepared_at = datetime.now(timezone.utc)
    render_id = uuid4().hex
    timestamp = prepared_at.strftime('%Y%m%dT%H%M%S_%fZ')
    filename = f'vertical_section_{chart_kind.lower()}_{timestamp}_{render_id}.zip'
    trace = next(trace for trace in figure.data if trace.type == 'contour')
    x, y, z = (np.asarray(values, dtype=float) for values in (trace.x, trace.y, trace.z))
    outside = ~np.isfinite(raw)
    if bottom is None:
        bottom = np.full(x.shape, np.nan)
    missing_bottom = ~np.isfinite(bottom)
    unavailable = missing_bottom if bottom_source != 'not_applied' else np.zeros(x.shape, dtype=bool)
    below = y[:, None] > bottom
    finite = np.isfinite(z)
    if not np.array_equal(finite, ~(outside | below)) or trace.connectgaps:
        raise ValueError("Final contour mask differs from the calculation flags.")
    bottom_code = (
        'below_observed_bottom_proxy' if bottom_source == 'observed_proxy' else 'below_seafloor'
    )
    grid = io.StringIO(newline='')
    writer = csv.writer(grid)
    writer.writerow(['row', 'col', x_column, 'depth_m', 'value', 'is_finite',
                     'blank_reason', 'outside_support', 'below_bottom', 'bottom_unavailable'])
    for row, depth in enumerate(y):
        for col, distance in enumerate(x):
            reason = bottom_code if below[row, col] else 'outside_support' if outside[row, col] else ''
            writer.writerow([
                row, col, distance, depth, z[row, col] if finite[row, col] else '',
                str(bool(finite[row, col])).lower(), reason, str(bool(outside[row, col])).lower(),
                str(bool(below[row, col])).lower(), str(bool(unavailable[col])).lower(),
            ])
    section_axis = io.StringIO(newline='')
    writer = csv.writer(section_axis)
    writer.writerow(['col', x_column, 'bottom_depth_m', 'bottom_status'])
    writer.writerows(
        (col, distance, '' if missing_bottom[col] else bottom[col],
         'not_applied' if bottom_source == 'not_applied' else 'unavailable' if unavailable[col] else 'available')
        for col, distance in enumerate(x)
    )
    entries = {
        'grid.csv': grid.getvalue().encode(),
        'section_axis.csv': section_axis.getvalue().encode(),
        'observations.csv': observations.to_csv(index=False).encode(),
        'interpolation_inputs.csv': inputs.to_csv(index=False).encode(),
        'settings.json': settings,
        'figure.png': png,
        **contour_package_readmes(),
    }
    with Image.open(io.BytesIO(png)) as img:
        size = list(img.size)
    manifest = {
        'format': 'envgeo-vertical-section-zip-v1',
        'render_id': render_id,
        'prepared_at_utc': prepared_at.isoformat(timespec='microseconds'),
        'observation_scope': 'Rows passing the applied data filters before section eligibility checks',
        'figure_kind': chart_kind,
        'plot_state': 'fixed server figure; no interactive zoom or restyling',
        'image_size_px': size,
        'shape_depth_distance': list(z.shape),
        'variable': variable,
        'unit': unit,
        'horizontal_axis': x_column,
        'bathymetry_used': bottom_source,
        'axis_range': {'x': figure.layout.xaxis.range, 'y': figure.layout.yaxis.range},
        'connectgaps': trace.connectgaps,
        'counts': {
            'finite': int(finite.sum()),
            'outside_support_only': int((outside & ~below).sum()),
            'below_bottom_only': int((below & ~outside).sum()),
            'both': int((below & outside).sum()),
            'bottom_unavailable_columns': int(unavailable.sum()),
            'finite_at_unavailable_bottom': int(finite[:, unavailable].sum()),
            'interpolation_inputs': len(inputs),
        },
        'sha256': {name: sha256(data).hexdigest() for name, data in entries.items()},
    }
    entries['manifest.json'] = json.dumps(manifest, indent=2, allow_nan=False).encode()
    archive = io.BytesIO()
    with ZipFile(archive, 'w', ZIP_DEFLATED) as bundle:
        for name, data in entries.items():
            bundle.writestr(name, data)
    return archive.getvalue(), filename
