"""Native sensor coordinates, measured camera clocks and validation."""

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import PurePosixPath
import re

import numpy as np

SCHEMA = 'drawpath-native/1'
MAX_BYTES = 80 * 1024 * 1024
MAX_EXPANSION = 132 * 1024 * 1024
MAX_MEMBER = 10 * 1024 * 1024
MAX_FRAMES = 160
MAX_PIXELS = 600_000
MAX_PIXELS_TOTAL = 19_200_000
IDENTIFIER = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,71}\Z')


class Error(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def digest(raw):
    return sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def parse(raw, what='Document'):
    def nonfinite(value):
        raise ValueError(value)
    try:
        return json.loads(raw, parse_constant=nonfinite)
    except (UnicodeDecodeError, ValueError, RecursionError) as failure:
        raise Error(f'{what} must be finite JSON in UTF-8.') from failure


def object_(value, field):
    if not isinstance(value, dict):
        raise Error(f'{field} must be an object.')
    return value


def list_(value, field, low, high=None):
    if high is None:
        high = low
    if not isinstance(value, (list, tuple)) or not low <= len(value) <= high:
        raise Error(f'{field} requires {low}–{high} entries.')
    return value


def text(value, field, limit=120, blank=False):
    if not isinstance(value, str):
        raise Error(f'{field} must be text.')
    value = value.strip()
    if not (0 if blank else 1) <= len(value) <= limit or any(ord(c) < 32 for c in value):
        raise Error(f'{field} has an invalid length or invalid characters.')
    return value


def ident(value, field):
    value = text(value, field, 72)
    if not IDENTIFIER.fullmatch(value):
        raise Error(f'{field} must use letters, digits, dashes, underscores or dots.')
    return value


def number(value, field, lowest=-math.inf, highest=math.inf):
    if type(value) not in (float, int):
        raise Error(f'{field} must be numeric.')
    try:
        value = float(value)
    except OverflowError as failure:
        raise Error(f'{field} is outside its numeric capacity.') from failure
    if not math.isfinite(value) or not lowest <= value <= highest:
        raise Error(f'{field} must fall between {lowest:g} and {highest:g}.')
    return value


def integer(value, field, lowest, highest):
    if type(value) is not int or not lowest <= value <= highest:
        raise Error(f'{field} must be an integer between {lowest} and {highest}.')
    return value


def boolean(value, field):
    if type(value) is not bool:
        raise Error(f'{field} must be true or false.')
    return value


def choice(value, field, options):
    if value not in options:
        raise Error(f'{field} must be one of {", ".join(options)}.')
    return value


def finite(value, places=8):
    return None if value is None or not np.isfinite(value) else round(float(value), places)


def vector(values, places=8):
    return [finite(value, places) for value in values]


def matrix(values, places=8):
    return [vector(row, places) for row in values]


def point(value, name='Point'):
    x, y = list_(value, name, 2)
    return number(x, f'{name} column', -10**6, 10**6), number(y, f'{name} row', -10**6, 10**6)


def member_path(value, name):
    value = text(value, name, 190)
    node = PurePosixPath(value)
    if node.is_absolute() or '..' in node.parts or '\\' in value or str(node) != value or value == '.':
        raise Error(f'{name} must be a regular member path inside the archive.')
    return value


def timestamp(value, field):
    if isinstance(value, str) and re.fullmatch(r'-?[0-9]{1,19}', value):
        value = int(value)
    return integer(value, field, -(2**63), 2**63 - 1)


def unique(values, field):
    if len(set(values)) != len(values):
        raise Error(f'{field} must be unique.')
    return values


def finite_json(value):
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return finite_json(value.item())
        return [finite_json(child) for child in value]
    if isinstance(value, np.generic):
        return finite_json(value.item())
    if isinstance(value, float):
        return finite(value)
    if isinstance(value, dict):
        return {key: finite_json(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(child) for child in value]
    return value


@dataclass(frozen=True)
class Box:
    x0: int
    y0: int
    x1: int
    y1: int

    @classmethod
    def read(cls, raw, width, height, name='Sensor window', minimum=1):
        if raw is None:
            if min(width, height) < minimum:
                raise Error(f'{name} does not fit inside the native sensor.')
            return cls(0, 0, width, height)
        x0, y0, x1, y1 = list_(raw, name, 4)
        x0 = integer(x0, f'{name} left', 0, width - minimum)
        y0 = integer(y0, f'{name} top', 0, height - minimum)
        x1 = integer(x1, f'{name} right', x0 + minimum, width)
        y1 = integer(y1, f'{name} bottom', y0 + minimum, height)
        return cls(x0, y0, x1, y1)

    @property
    def shape(self):
        return self.height, self.width

    @property
    def height(self):
        return self.y1 - self.y0

    @property
    def width(self):
        return self.x1 - self.x0

    @property
    def area(self):
        return self.width * self.height

    @property
    def slices(self):
        return np.s_[self.y0:self.y1, self.x0:self.x1]

    def read_values(self, values):
        return values[self.slices]

    def contains(self, x, y, margin=0):
        return (self.x0 + margin <= x < self.x1 - margin) and (self.y0 + margin <= y < self.y1 - margin)

    def intersect(self, other):
        x0, y0 = max(self.x0, other.x0), max(self.y0, other.y0)
        x1, y1 = min(self.x1, other.x1), min(self.y1, other.y1)
        return None if x1 <= x0 or y1 <= y0 else Box(x0, y0, x1, y1)

    def public(self):
        return [self.x0, self.y0, self.x1, self.y1]


@dataclass(frozen=True)
class Sensor:
    width: int
    height: int
    pitch_x: float
    pitch_y: float
    origin_x: float
    origin_y: float

    @classmethod
    def read(cls, raw):
        metadata = object_(raw, 'Sensor')
        width = integer(metadata.get('width'), 'Sensor width', 16, 1600)
        height = integer(metadata.get('height'), 'Sensor height', 16, 1400)
        if width * height > MAX_PIXELS:
            raise Error('The sensor area exceeds 600,000 native pixels.', 413)
        pitch_x, pitch_y = list_(metadata.get('pitch_mm', [.1, .1]), 'Physical pixel pitch', 2)
        ox, oy = point(metadata.get('origin_mm', [0, 0]), 'Physical origin')
        return cls(width, height, number(pitch_x, 'Column pitch', .0001, 100),
                   number(pitch_y, 'Row pitch', .0001, 100), ox, oy)

    @property
    def bounds(self):
        return Box(0, 0, self.width, self.height)

    @property
    def pitch(self):
        return np.array([self.pitch_x, self.pitch_y])

    @property
    def origin(self):
        return np.array([self.origin_x, self.origin_y])

    def mm(self, native):
        return np.asarray(native) * self.pitch + self.origin

    def pixels(self, measured):
        return (np.asarray(measured) - self.origin) / self.pitch

    def window(self, raw, description='Sensor window', minimum=1):
        return Box.read(raw, self.width, self.height, description, minimum)

    def public(self):
        return {'width': self.width, 'height': self.height, 'pitch_mm': self.pitch.tolist(),
                'origin_mm': self.origin.tolist(), 'axes': 'x right from the first pixel; y down'}


@dataclass(frozen=True)
class MaterialRegion:
    key: str
    name: str
    native: Box
    axis: tuple

    @classmethod
    def read(cls, value, sensor):
        raw = object_(value, 'Material region')
        key = ident(raw.get('id'), 'Material region identifier')
        name = text(raw.get('name', key), 'Material region name')
        native = sensor.window(raw.get('box'), 'Material region', 5)
        axis = np.array(point(raw.get('axis', [1, 0]), 'Physical material axis'))
        if np.linalg.norm(axis) < 1e-5:
            raise Error('A declared material axis needs a direction.')
        return cls(key, name, native, tuple(float(value) for value in axis / np.linalg.norm(axis)))

    def public(self):
        return {'id': self.key, 'name': self.name, 'box': self.native.public(), 'axis': list(self.axis)}


@dataclass(frozen=True)
class Read:
    key: str
    clock_ns: int
    relative_ms: float
    exposure_ns: int | None
    roi: Box
    image: str
    support: str | None
    note: str
    reference: bool
    role: str

    @classmethod
    def parse(cls, value, sensor, start):
        raw = object_(value, 'Frame acquisition')
        roi = raw.get('roi')
        if roi is None and 'first_sensor_row' in raw:
            roi = [0, raw.get('first_sensor_row'), sensor.width, raw.get('exclusive_last_sensor_row')]
        sensor_region = sensor.window(roi, 'Frame sensor rows and columns')
        clock = timestamp(raw.get('time_ns'), 'Frame original clock')
        declared_exposure = raw.get('exposure_ns')
        exposure = None if declared_exposure is None else integer(declared_exposure, 'Sensor exposure duration (ns)', 1, 10**12)
        cover = raw.get('support')
        reference = boolean(raw.get('reference_before_load', False), 'Reference before load')
        role = choice(raw.get('role', 'trajectory'), 'Physical detector role', ('trajectory','independent pull','calibration'))
        if reference and role != 'trajectory':
            raise Error('An original material reference must belong to the trajectory acquisition role.')
        return cls(ident(raw.get('id'), 'Frame identity'), clock, (clock - start) / 1e6, exposure, sensor_region,
                   member_path(raw.get('image'), 'Original picture member'), None if cover is None else member_path(cover, 'Support member'),
                   text(raw.get('note', ''), 'Frame note', 180, blank=True), reference, role)

    def public(self):
        return {'id': self.key, 'clock_ns': str(self.clock_ns), 'elapsed_ms': finite(self.relative_ms),
                'exposure_ns': self.exposure_ns, 'roi': self.roi.public(), 'image': self.image,
                'support': self.support, 'note': self.note, 'reference_before_load': self.reference, 'role': self.role}
