"""Keep captured rows, separate support and instrument receipts in their original coordinates."""

from dataclasses import dataclass
from io import BytesIO
from zipfile import BadZipFile, ZipFile
import warnings

import numpy as np
from PIL import Image, UnidentifiedImageError

from .contracts import (Error, MAX_BYTES, MAX_EXPANSION, MAX_FRAMES, MAX_MEMBER, MAX_PIXELS_TOTAL,
                        MaterialRegion, Read, SCHEMA, Sensor, boolean, digest, ident, list_, member_path,
                        number, object_, parse, text, timestamp, unique, vector)


def zip_reader(raw, limit=MAX_BYTES):
    if not raw or len(raw) > limit:
        raise Error('The native archive is empty or exceeds the upload limit.', 413)
    try:
        return ZipFile(BytesIO(raw))
    except BadZipFile as failure:
        raise Error('The input does not open as a native ZIP archive.') from failure


def archive_index(archive, expansion=MAX_EXPANSION, per_file=MAX_MEMBER, max_members=MAX_FRAMES * 2 + 32):
    files = {}
    total = 0
    for entry in archive.infolist():
        if entry.is_dir():
            continue
        path = member_path(entry.filename, 'ZIP member name')
        if path in files:
            raise Error(f'Repeated archive member {path}.')
        if entry.flag_bits & 1:
            raise Error('Original image archives must open without a password.')
        if not 0 < entry.file_size <= per_file:
            raise Error(f'Original member {path} exceeds its size limit.', 413)
        total += entry.file_size
        if total > expansion or len(files) >= max_members:
            raise Error('The expanded image archive exceeds its supported capacity.', 413)
        files[path] = entry
    return files


def member(archive, index, name, max_bytes=MAX_MEMBER):
    entry = index.get(name)
    if entry is None:
        raise Error(f'The original bundle is missing {name}.')
    if entry.file_size > max_bytes:
        raise Error(f'Original member {name} exceeds its size limit.', 413)
    try:
        with archive.open(entry) as file:
            value = file.read(max_bytes + 1)
    except (BadZipFile, OSError, RuntimeError, NotImplementedError) as failure:
        raise Error(f'The original member {name} cannot be read.') from failure
    if len(value) != entry.file_size:
        raise Error(f'The actual length of {name} differs from the archive record.')
    return value


def png(values):
    result = BytesIO()
    Image.fromarray(np.asarray(values)).save(result, format='PNG')
    return result.getvalue()


def _native_depth(data, image):
    if image.format == 'PNG':
        if len(data) >= 33 and data[:8] == b'\x89PNG\r\n\x1a\n' and data[12:16] == b'IHDR' and data[25] == 0:
            return data[24]
        raise Error('A native detector PNG needs one unsigned grayscale channel.')
    if image.format == 'TIFF':
        raw = image.tag_v2.get(258, ())
        signed = image.tag_v2.get(339, (1,))
        if isinstance(raw, tuple) and len(raw) == 1:
            raw = raw[0]
        if isinstance(signed, tuple) and len(signed) == 1:
            signed = signed[0]
        if signed == 1 and raw in (8, 16):
            return raw
    raise Error('Use a native unsigned 8-bit or 16-bit grayscale PNG or TIFF.')


def decode(data, expected, *, support=False):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as image:
                if image.size != expected or getattr(image, 'n_frames', 1) != 1:
                    raise Error('Detector dimensions must match the recorded region and contain a single exposure.')
                if support:
                    if image.format != 'PNG' or image.mode not in ('1', 'L'):
                        raise Error('A recorded validity raster must be binary PNG.')
                    observed = np.asarray(image.convert('L'))
                    if not np.all((observed == 0) | (observed == 255)):
                        raise Error('Validity rasters can only contain original covered or absent pixel codes.')
                    return observed == 255, 'image/png', 1
                if image.mode not in ('L', 'I', 'I;16', 'I;16L', 'I;16B'):
                    raise Error('A native scattering detector image must be grayscale.')
                depth = _native_depth(data, image)
                pixels = np.asarray(image, dtype=np.uint8 if depth == 8 else np.uint16)
                return pixels, ('image/png' if image.format == 'PNG' else 'image/tiff'), depth
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombWarning, Image.DecompressionBombError) as failure:
        if isinstance(failure, Error):
            raise
        raise Error('The recorded grayscale sensor frame is invalid.') from failure


@dataclass(frozen=True)
class Frame:
    capture: Read
    values: np.ndarray
    supported: np.ndarray
    image_sha: str
    mask_sha: str | None
    content_type: str
    bits: int

    @property
    def key(self):
        return self.capture.key

    @property
    def roi(self):
        return self.capture.roi

    @property
    def saturation(self):
        return (1 << self.bits) - 1

    def ref(self):
        return {**self.capture.public(), 'image_sha256': self.image_sha, 'validity_sha256': self.mask_sha,
                'grayscale_bits': self.bits, 'content_type': self.content_type}

    def info(self):
        present = self.values[self.supported]
        column = self.roi.x0
        row = self.roi.y0
        y_ind, x_ind = np.where(self.supported)
        bbox = None if not len(x_ind) else [int(x_ind.min() + column), int(y_ind.min() + row),
                                            int(x_ind.max() + column + 1), int(y_ind.max() + row + 1)]
        read_percentiles = vector(np.percentile(present, [2, 25, 50, 75, 98])) if present.size else [None] * 5
        return {**self.ref(), 'captured_native_pixels': self.roi.area, 'supported_native_pixels': int(present.size),
                'clipping_low': int(np.count_nonzero(present == 0)), 'clipping_high': int(np.count_nonzero(present == self.saturation)),
                'support_bounds': bbox, 'native_ADU_percentiles_2_25_50_75_98': read_percentiles}

    def at(self, x, y):
        if not self.roi.contains(x, y):
            return None, 'outside recorded camera window'
        local_x, local_y = x - self.roi.x0, y - self.roi.y0
        if not self.supported[local_y, local_x]:
            return None, 'masked detector point'
        return int(self.values[local_y, local_x]), 'original detector code'

    def sensor_arrays(self, sensor, *, ignored_saturation=False):
        camera = np.zeros((sensor.height, sensor.width), dtype=np.float32)
        supported = np.zeros(camera.shape, dtype=bool)
        camera[self.roi.slices] = self.values / self.saturation
        actual = self.supported
        if ignored_saturation:
            actual = actual & (self.values > 0) & (self.values < self.saturation)
        supported[self.roi.slices] = actual
        return camera, supported

    def cropped_view(self, requested=None):
        overlap = self.roi if requested is None else self.roi.intersect(requested)
        if overlap is None:
            raise Error('This window is completely outside the recorded frame.')
        off_x, off_y = self.roi.x0, self.roi.y0
        local_y = slice(overlap.y0 - off_y, overlap.y1 - off_y)
        local_x = slice(overlap.x0 - off_x, overlap.x1 - off_x)
        return overlap, self.values[local_y, local_x], self.supported[local_y, local_x]

    def display(self):
        if not self.supported.any():
            return png(np.zeros((*self.values.shape, 4), dtype=np.uint8))
        lo, hi = np.percentile(self.values[self.supported], [1, 99])
        grey = np.uint8(np.clip((self.values.astype(float) - lo) / max(1., hi - lo) * 255, 0, 255))
        rgba = np.stack((grey, grey, grey, self.supported.astype(np.uint8) * 255), axis=-1)
        return png(rgba)


@dataclass(frozen=True)
class Bench:
    key: str
    label: str
    specimen: str
    sensor: Sensor
    start: int
    simulated: bool
    source: bytes
    dictionary: dict
    frames: dict
    regions: list
    support_files: dict
    file_bytes: dict

    @property
    def version(self):
        return digest(self.source)

    @property
    def timeline(self):
        return sorted(self.frames.values(), key=lambda current: current.capture.clock_ns)

    @property
    def reference(self):
        possible = self.sequence_frames
        return next((f for f in possible if f.capture.reference), possible[0] if possible else self.timeline[0])

    @property
    def sequence_frames(self):
        return [frame for frame in self.timeline if frame.capture.role == 'trajectory']

    @property
    def most_recent_tracking_observation(self):
        return self.sequence_frames[-1] if self.sequence_frames else self.timeline[-1]

    def frame(self, key):
        if key is None:
            return self.reference
        value = self.frames.get(ident(key, 'Frame identifier'))
        if value is None:
            raise Error('This native frame is absent from the acquisition.', 404)
        return value

    def frame_ids(self, ids, least=1, greatest=MAX_FRAMES):
        requested = unique(list_(ids, 'Native frame list', least, greatest), 'Native frame references')
        return [self.frame(key) for key in requested]

    def intervals(self, ids=None, reference=None):
        images = self.sequence_frames if ids is None else self.frame_ids(ids)
        if reference is not None:
            images = [frame for frame in images if frame.key != reference.key]
        return sorted(images, key=lambda current: current.capture.clock_ns)

    def asset(self, role, required=False):
        found = self.support_files.get(role)
        if found is None:
            if required:
                raise Error(f'This observation has no original {role} instrument file.')
            return None
        return self.file_bytes[found]

    def public(self, *, full=True):
        record = {'id': self.key, 'title': self.label, 'specimen': self.specimen, 'sensor': self.sensor.public(),
                  'sensor_start_ns': str(self.start), 'is_program_original': self.simulated,
                  'source_sha256': self.version, 'frame_count': len(self.frames), 'reference': self.reference.key,
                  'regions': [region.public() for region in self.regions], 'instrument_files': dict(self.support_files)}
        if full:
            record['frames'] = [current.info() for current in self.timeline]
        return record


def _legacy(raw):
    key = ident(raw.get('acquisition_id'), 'Original acquisition name')
    if raw.get('evidence_kind') is None or raw.get('instrument') is None:
        raise Error('This is neither a DrawPath capture document nor a supported original camera acquisition manifest.')
    return {**raw, 'schema': SCHEMA, 'label': raw.get('label', key), 'specimen': raw.get('parent_experiment', key),
            'sensor': {'width': raw.get('sensor_w'), 'height': raw.get('sensor_h'), 'pitch_mm': raw.get('pitch_mm', [.1, .1])},
            'instrument_files': raw.get('instrument_files') or {'readout': 'camera-readout-native.csv'}}


def _load_manifest(archive, index):
    path = 'drawpath.json' if 'drawpath.json' in index else 'acquisition.json'
    doc = object_(parse(member(archive, index, path, 480_000), 'Native case manifest'), 'Native case manifest')
    if doc.get('schema') != SCHEMA:
        if path != 'acquisition.json':
            raise Error('Unknown DrawPath capture document version.')
        return _legacy(doc)
    return doc


def _frames(native, sensor, start, archive, index):
    raw = list_(native.get('frames'), 'Camera exposure list', 1, MAX_FRAMES)
    items = [Read.parse(value, sensor, start) for value in raw]
    unique([f.key for f in items], 'Frame identities')
    unique([f.clock_ns for f in items], 'Frame start times within this sensor')
    unique([f.image for f in items], 'Original detector member assignments')
    used_references = [f for f in items if f.reference]
    if len(used_references) > 1:
        raise Error('An acquisition can name one unstrained original reference.')
    if sum(f.roi.area for f in items) > MAX_PIXELS_TOTAL or len(items) * sensor.bounds.area > MAX_PIXELS_TOTAL:
        raise Error('The combined sensor and image areas exceed the original sequence budget.', 413)
    records, files = {}, {}
    for observation in items:
        data = member(archive, index, observation.image)
        native_dimensions = (observation.roi.width, observation.roi.height)
        image, content, depth = decode(data, native_dimensions)
        files[observation.image] = data
        if observation.support is None:
            cover, cover_hash = np.ones(observation.roi.shape, bool), None
        else:
            mask_bytes = files.get(observation.support)
            if mask_bytes is None:
                mask_bytes = member(archive, index, observation.support)
                files[observation.support] = mask_bytes
            cover, _, _ = decode(mask_bytes, native_dimensions, support=True)
            cover_hash = digest(mask_bytes)
        image.flags.writeable = False
        cover.flags.writeable = False
        records[observation.key] = Frame(observation, image, cover, digest(data), cover_hash, content, depth)
    return records, files


def admit(raw):
    with zip_reader(raw) as archive:
        index = archive_index(archive, per_file=MAX_BYTES)
        metadata = _load_manifest(archive, index)
        name = text(metadata.get('label'), 'Native acquisition label')
        specimen = ident(metadata.get('specimen'), 'Physical specimen identity')
        simulated = boolean(metadata.get('synthetic', False), 'Program original indicator')
        sensor = Sensor.read(metadata.get('sensor'))
        first = timestamp(metadata.get('start_clock_ns'), 'Visit clock reference')
        frames, files = _frames(metadata, sensor, first, archive, index)
        regions = [MaterialRegion.read(value, sensor) for value in list_(metadata.get('regions', []), 'Material regions', 0, 48)]
        unique([region.key for region in regions], 'Material region identities')
        files_index = object_(metadata.get('instrument_files', {}), 'Independent instrument file roles')
        if len(files_index) > 12:
            raise Error('An acquisition can hold up to twelve instrument files.')
        assets = {}
        for role, path in files_index.items():
            tag = ident(role, 'Independent instrument role')
            path = member_path(path, 'Independent instrument source path')
            files[path] = member(archive, index, path, 1_200_000)
            assets[tag] = path
        raw_archive = metadata.get('original_typed_member')
        if raw_archive is not None:
            source_path = member_path(raw_archive, 'Untouched typed detector archive')
            files[source_path] = member(archive, index, source_path, MAX_BYTES)
            assets['typed_source'] = source_path
        return Bench('dp-' + digest(raw)[:24], name, specimen, sensor, first, simulated, raw,
                     metadata, frames, regions, assets, files)
