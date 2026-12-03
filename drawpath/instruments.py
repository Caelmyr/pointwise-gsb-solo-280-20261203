"""Raw instrument receipts and measured connections to the optical time base."""

from csv import DictReader
from io import StringIO
import re

import numpy as np

from .contracts import Error, finite, ident, number, timestamp


def table(data, expected, maximum=2400):
    try:
        text = data.decode('utf-8-sig')
        if '\x00' in text:
            raise ValueError('null bytes')
        reader = DictReader(StringIO(text), strict=True)
        header = reader.fieldnames
        if not header or len(set(header)) != len(header) or not set(expected).issubset(header):
            raise Error('Native instrument CSV has missing or duplicate observed field labels.')
        found = []
        for row in reader:
            if len(found) >= maximum:
                raise Error('The native instrument time series exceeds its supported size.', 413)
            if None in row or any(value is None for value in row.values()):
                raise Error('An original instrument record has the wrong number of observed fields.')
            found.append(row)
    except (UnicodeDecodeError, ValueError) as failure:
        if isinstance(failure, Error):
            raise
        raise Error('The original instrument record must be a valid UTF-8 CSV table.') from failure
    if not found:
        raise Error('The independent instrument did not deliver any records.')
    return found


def scalar(raw, identity, lo=-np.inf, hi=np.inf):
    if isinstance(raw, str):
        try:
            raw = float(raw)
        except ValueError as failure:
            raise Error(f'The instrument record for {identity} has a nonnumeric field.') from failure
    return number(raw, identity, lo, hi)


def whole(raw, identity, lo, hi):
    if isinstance(raw, str):
        if not re.fullmatch(r'-?[0-9]{1,19}', raw.strip()):
            raise Error(f'The instrument clock or detector count {identity} must be an exact integer.')
        raw = int(raw)
    if type(raw) is not int or not lo <= raw <= hi:
        raise Error(f'The instrument record for {identity} lies outside the valid integer range.')
    return raw


def source_clock(raw, label='Absolute instrument time'):
    value = raw.strip() if isinstance(raw, str) else raw
    return timestamp(value, label)


def optional_scalar(raw, identity, lo=-np.inf, hi=np.inf):
    return None if raw in (None, '') else scalar(raw, identity, lo, hi)


def channel_interpolation(times, data, seek, gap_max_ns):
    if not len(times):
        return None, None, 'no instrument acquisition'
    index = int(np.searchsorted(times, seek))
    if index < len(times) and times[index] == seek:
        return data[index], (int(times[index]), int(times[index])), 'measured at the same recorded time'
    if index == 0 or index >= len(times):
        return None, None, 'camera time extends beyond original instrument support'
    left, right = int(times[index - 1]), int(times[index])
    if right - left > gap_max_ns:
        return None, (left, right), 'native measuring bracket is too wide'
    a, b = data[index - 1], data[index]
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        return None, (left, right), 'instrument bracket has an absent measurement'
    fraction = (seek - left) / (right - left)
    return a * (1 - fraction) + b * fraction, (left, right), 'interpolated inside observed instrument bracket'


def trigger_conversion(camera_ns, controls):
    correction = whole(controls.get('clock_offset_ns', 0), 'Instrument-minus-camera timing correction', -(10**12), 10**12)
    ppm = number(controls.get('clock_rate_offset_ppm', 0), 'Measured instrument clock-rate correction', -10000, 10000)
    chosen_origin = source_clock(controls.get('clock_correction_origin_ns', int(camera_ns[0])), 'External corrected clock origin')
    return [int(t) + correction + int(round((int(t) - chosen_origin) * ppm / 10**6)) for t in camera_ns], correction, ppm
