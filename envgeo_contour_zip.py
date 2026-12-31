"""Serialize a rendered horizontal contour and its observation decisions."""
import csv
import hashlib
import io
import json
from collections import Counter
from datetime import datetime, timezone
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from envgeo_contour_package_guide import contour_package_readmes

FINITE, OUTSIDE_SUPPORT, LAND_MASKED, SIMPLEX_UNRESOLVED, LAND_CROSSING, UNCLASSIFIED_BLANK = range(6)
REASONS = (
    '', 'outside_support', 'land_masked', 'simplex_unresolved',
    'land_crossing', 'unclassified_blank',
)


def build_contour_package(x, y, grid, codes, observations, inputs, settings, png, metadata):
    """Write the existing grid and saved PNG without recalculating the contour."""
    prepared_at = datetime.now(timezone.utc)
    render_id = uuid4().hex
    timestamp = prepared_at.strftime('%Y%m%dT%H%M%S_%fZ')
    filename = f'mapping_contour_{timestamp}_{render_id}.zip'
    archive = io.BytesIO()
    with ZipFile(archive, 'w', compression=ZIP_DEFLATED) as bundle:
        with bundle.open('grid.csv', 'w') as target:
            with io.TextIOWrapper(target, encoding='utf-8', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['row', 'col', 'longitude_deg_e', 'latitude_deg_n',
                                 'value', 'is_finite', 'blank_reason'])
                for row, lat in enumerate(y):
                    writer.writerows(
                        (row, col, float(lon), float(lat),
                         float(value) if reason == FINITE else '',
                         'true' if reason == FINITE else 'false', REASONS[reason])
                        for col, (lon, value, reason) in enumerate(zip(x, grid[row], codes[row]))
                    )
        for name, table in (('observations.csv', observations), ('interpolation_inputs.csv', inputs)):
            with bundle.open(name, 'w') as target:
                with io.TextIOWrapper(target, encoding='utf-8', newline='') as stream:
                    table.to_csv(stream, index=False)
        bundle.writestr('settings.json', settings)
        bundle.writestr('figure.png', png)
        for name, content in contour_package_readmes().items():
            bundle.writestr(name, content)
        hashes = {}
        for name in bundle.namelist():
            digest = hashlib.sha256()
            with bundle.open(name) as member:
                for block in iter(lambda: member.read(65536), b''):
                    digest.update(block)
            hashes[name] = digest.hexdigest()
        with Image.open(io.BytesIO(png)) as figure:
            size = list(figure.size)
        counts = Counter(REASONS[reason] or 'finite' for reason in codes.flat)
        manifest = {
            'format': 'envgeo-horizontal-contour-zip-v1',
            'render_id': render_id,
            'prepared_at_utc': prepared_at.isoformat(timespec='microseconds'),
            'shape_lat_lon': list(grid.shape),
            'actual_extent': [float(x[0]), float(x[-1]), float(y[0]), float(y[-1])],
            'observation_scope': 'Rows passing the applied data filters',
            'observation_count': len(observations),
            'unique_interpolation_locations': len(inputs),
            'grid_counts': dict(counts),
            'figure_size_px': size,
            'figure_save_dpi': 300,
            **metadata,
            'sha256': hashes,
        }
        bundle.writestr('manifest.json', json.dumps(manifest, indent=2, allow_nan=False))
    return archive.getvalue(), filename
