"""Preserve original optical sequences and reproducible material findings."""

from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import RLock
import fcntl
import os
from secrets import token_hex
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .contracts import Error, MAX_BYTES, canonical, digest, ident, integer, object_, parse, text
from .originals import admit, archive_index, member, zip_reader

CASE_STAMP = 'drawpath-case/1'
RECORD_STAMP = 'drawpath-finding/1'
EXCHANGE_STAMP = 'drawpath-exchange/1'
BOARD_STAMP = 'drawpath-workspace/1'
REPORT_LIMIT = 20 * 1024 * 1024
ARRAY_LIMIT = 40 * 1024 * 1024
ARCHIVE_LIMIT = 196 * 1024 * 1024
WORK_LIMIT = 350_000


def now():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def _id(raw, prefix):
    key = ident(raw, 'Stored DrawPath identity')
    if len(key) != len(prefix) + 24 or not key.startswith(prefix) or any(c not in '0123456789abcdef' for c in key[len(prefix):]):
        raise Error('The stored material record identifier is invalid.')
    return key


def _write(path, data):
    part = path.with_name('.' + path.name + '.' + token_hex(6))
    try:
        with part.open('xb') as target:
            target.write(data)
            target.flush()
            os.fsync(target.fileno())
        os.replace(part, path)
        fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        part.unlink(missing_ok=True)


def _read(path, maximum, what):
    try:
        with path.open('rb') as handle:
            response = handle.read(maximum + 1)
    except FileNotFoundError as failure:
        raise Error(f'{what} is absent from the current DrawPath volume.', 404) from failure
    if len(response) > maximum:
        raise Error(f'The saved {what.lower()} exceeds its storage limit.', 413)
    return response


def _read_document(path, maximum, what):
    return object_(parse(_read(path, maximum, what), what), what)


def _write_document(path, record, maximum):
    packed = canonical(record)
    if len(packed) > maximum:
        raise Error('The measurement record exceeds its storage limit.', 413)
    _write(path, packed)


def encode_arrays(arrays):
    raw = BytesIO()
    data = {ident(key, 'Numerical result name'): np.asarray(value) for key, value in arrays.items()}
    if any(value.dtype.kind not in 'uibf' for value in data.values()):
        raise Error('Numerical result arrays must contain native integer, Boolean or floating data.')
    if sum(value.nbytes for value in data.values()) > ARRAY_LIMIT:
        raise Error('The native numerical findings exceed their typed array size limit.', 413)
    np.savez_compressed(raw, **data)
    return raw.getvalue()


def load_arrays(blob):
    with zip_reader(blob, ARRAY_LIMIT) as zipped:
        archive_index(zipped, expansion=ARRAY_LIMIT + 1_000_000, per_file=ARRAY_LIMIT, max_members=520)
    try:
        with np.load(BytesIO(blob), allow_pickle=False) as loaded:
            parsed = {key: loaded[key] for key in loaded.files}
    except (OSError, ValueError, AttributeError) as failure:
        raise Error('The original numerical findings are unreadable.') from failure
    if any(array.dtype.kind not in 'uibf' for array in parsed.values()):
        raise Error('The original numerical findings have an unsupported typed array.')
    return parsed


def _record_digest(body):
    return digest(canonical({key: value for key, value in body.items() if key not in ('id', 'saved_at', 'receipt_sha256')}))


def _verify_record(body, public_id):
    signature = _record_digest(body)
    if body.get('schema') != RECORD_STAMP or body.get('id') != public_id or 'df-' + signature[:24] != public_id or body.get('receipt_sha256') != signature:
        raise Error('The finding differs from its original recorded identity.', 409)
    return body


class Ledger:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.originals = self.root / 'originals'
        self.index = self.root / 'index'
        self.findings_dir = self.root / 'findings'
        self.quantities = self.root / 'quantities'
        self.board = self.root / 'board'
        self.parents = (self.originals, self.index, self.findings_dir, self.quantities, self.board)
        for path in self.parents:
            path.mkdir(parents=True, exist_ok=True)
        self.gate = self.root / '.write-lock'
        self.local_lock = RLock()

    @contextmanager
    def writing(self):
        with self.local_lock, self.gate.open('ab') as flag:
            fcntl.flock(flag, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(flag, fcntl.LOCK_UN)

    def health(self):
        return {'writable_persistent_volume': os.access(self.root, os.R_OK | os.W_OK),
                'recorded_original_experiments': len(list(self.index.glob('dp-*.json'))),
                'qualified_material_reports': len(list(self.findings_dir.glob('df-*.json'))),
                'data_store_ready': all(path.is_dir() for path in self.parents)}

    def _archive(self, public_id):
        return self.originals / f'{_id(public_id, "dp-")}.zip'

    def _document(self, public_id):
        return self.index / f'{_id(public_id, "dp-")}.json'

    def _finding(self, public_id):
        return self.findings_dir / f'{_id(public_id, "df-")}.json'

    def _measurements(self, public_id):
        return self.quantities / f'{_id(public_id, "df-")}.npz'

    def native_bytes(self, public_id):
        return _read(self._archive(public_id), MAX_BYTES, 'Original camera archive')

    def metadata(self, public_id):
        record = _read_document(self._document(public_id), REPORT_LIMIT, 'Original acquisition index')
        if record.get('schema') != CASE_STAMP or record.get('id') != public_id or not self._archive(public_id).is_file():
            raise Error('The original camera archive is no longer attached to the acquisition index.', 409)
        return record

    def _read_original(self, public_id, archive_version):
        packet = admit(self.native_bytes(public_id))
        if packet.key != public_id or packet.version != archive_version:
            raise Error('The original detector archive differs from its recorded receipt.', 409)
        return packet

    def case(self, public_id):
        record = self.metadata(public_id)
        source = self._archive(public_id)
        stat = source.stat()
        return self._read_cached(public_id, record['source_sha256'], stat.st_mtime_ns)

    @lru_cache(maxsize=4)
    def _read_cached(self, public_id, archive_version, modified_ns):
        return self._read_original(public_id, archive_version)

    def add(self, raw, filename, notes=''):
        acquired = admit(raw)
        return self._commit_case(acquired, raw, filename, notes)

    def _commit_case(self, acquired, raw, filename, notes):
        original = self._archive(acquired.key)
        index = self._document(acquired.key)
        label = text(filename, 'Original archive filename', 160)
        message = text(notes, 'Original case notes', 1200, blank=True)
        with self.writing():
            if original.exists() and digest(_read(original, MAX_BYTES, 'Original case archive')) != acquired.version:
                raise Error('This acquisition digest conflicts with another stored case version.', 409)
            if not original.is_file():
                _write(original, raw)
            if index.exists():
                record = self.metadata(acquired.key)
                if record['source_sha256'] != acquired.version:
                    raise Error('The immutable camera index conflicts with this original archive.', 409)
            else:
                record = {**acquired.public(full=False), 'schema': CASE_STAMP, 'added_at': now(), 'source_file': label, 'notes': message}
                _write_document(index, record, REPORT_LIMIT)
        return acquired, record

    def library(self):
        cases = [self.metadata(item.stem) for item in self.index.glob('dp-*.json')]
        return sorted(cases, key=lambda row: (row['added_at'], row['id']), reverse=True)

    def workspace(self, public_id):
        self.metadata(public_id)
        path = self.board / f'{public_id}.json'
        if not path.is_file():
            return {'schema': BOARD_STAMP, 'case': public_id, 'revision': 0, 'settings': {}, 'updated': None}
        data = _read_document(path, WORK_LIMIT, 'Saved operator workspace')
        if data.get('schema') != BOARD_STAMP or data.get('case') != public_id:
            raise Error('Saved edit settings belong to an unrelated original sequence.', 409)
        return data

    def save_workspace(self, public_id, previous, controls):
        revision = integer(previous, 'Workspace revision', 0, 2**40)
        settings = object_(controls, 'Operator workspace settings')
        with self.writing():
            before = self.workspace(public_id)
            if before['revision'] != revision:
                raise Error('The material workspace has been changed. Reload its current revision.', 409)
            new = {**before, 'revision': revision + 1, 'settings': settings, 'updated': now()}
            _write_document(self.board / f'{public_id}.json', new, WORK_LIMIT)
        return new

    def prepare(self, case_id, source_id, method, label, settings, result, arrays):
        self.metadata(case_id)
        if source_id is not None:
            self.metadata(source_id)
        native = encode_arrays(arrays)
        body = {'schema': RECORD_STAMP, 'case_id': case_id, 'independent_case_id': source_id,
                'name': text(label, 'Saved result name', 130), 'operation': ident(method, 'Measurement operation'),
                'settings': settings, 'result': result, 'numerical_sha256': digest(native)}
        hash_value = _record_digest(body)
        public_id = 'df-' + hash_value[:24]
        record = {**body, 'id': public_id, 'receipt_sha256': hash_value, 'saved_at': now()}
        return record, native

    def save_finding(self, record, native):
        public_id = record.get('id')
        _verify_record(record, public_id)
        if record['numerical_sha256'] != digest(native):
            raise Error('Numerical result does not match the original finding receipt.')
        path = self._finding(public_id)
        side = self._measurements(public_id)
        with self.writing():
            if path.is_file():
                current = self.finding(public_id)
                if current['receipt_sha256'] != record['receipt_sha256']:
                    raise Error('The stored original finding differs from the active run.', 409)
                if self.native_quantities(public_id) != native:
                    raise Error('The original numerical result has changed since the finding was saved.', 409)
                return current
            if side.is_file() and digest(_read(side, ARRAY_LIMIT, 'Original numerical result')) != record['numerical_sha256']:
                raise Error('A different numerical result already uses this original identity.', 409)
            if not side.is_file():
                _write(side, native)
            _write_document(path, record, REPORT_LIMIT)
        return record

    def finding(self, public_id):
        data = _read_document(self._finding(public_id), REPORT_LIMIT, 'Actual saved material finding')
        return _verify_record(data, public_id)

    def list_findings(self, case=None):
        if case is not None:
            self.metadata(case)
        selected = []
        for path in self.findings_dir.glob('df-*.json'):
            read = self.finding(path.stem)
            if case is not None and case not in (read['case_id'], read['independent_case_id']):
                continue
            selected.append({key: read[key] for key in ('id', 'name', 'operation', 'case_id', 'independent_case_id', 'saved_at', 'receipt_sha256')})
        return sorted(selected, key=lambda row: (row['saved_at'], row['id']), reverse=True)

    def native_quantities(self, public_id):
        record = self.finding(public_id)
        result = _read(self._measurements(public_id), ARRAY_LIMIT, 'Saved optical numerical quantities')
        if record['numerical_sha256'] != digest(result):
            raise Error('Saved numerical quantities no longer match their receipt.', 409)
        return result

    def original_exchange(self, public_id, extras=None):
        record = self.finding(public_id)
        numerical = self.native_quantities(public_id)
        fields = {'source/primary.zip': self.native_bytes(record['case_id']), 'measurement.json': canonical(record),
                  'native-quantities.npz': numerical}
        if record['independent_case_id'] and record['independent_case_id'] != record['case_id']:
            fields['source/independent.zip'] = self.native_bytes(record['independent_case_id'])
        for name, value in (extras or {}).items():
            fields[f'report/{name}'] = value
        if sum(len(raw) for raw in fields.values()) > ARCHIVE_LIMIT:
            raise Error('The original evidence exchange exceeds its transport limit.', 413)
        metadata = {'schema': EXCHANGE_STAMP, 'finding_id': public_id,
                    'files': {name: digest(raw) for name, raw in fields.items()}, 'receipt_sha256': record['receipt_sha256']}
        archive = BytesIO()
        with ZipFile(archive, 'w', compression=ZIP_DEFLATED, compresslevel=4) as packed:
            packed.writestr('exchange.json', canonical(metadata))
            for path, payload in fields.items():
                packed.writestr(path, payload)
        return archive.getvalue()

    def accept_exchange(self, raw):
        with zip_reader(raw, ARCHIVE_LIMIT) as archive:
            index = archive_index(archive, ARCHIVE_LIMIT, MAX_BYTES, max_members=40)
            agreement = object_(parse(member(archive, index, 'exchange.json', WORK_LIMIT), 'Evidence exchange'), 'Evidence exchange')
            if agreement.get('schema') != EXCHANGE_STAMP:
                raise Error('This archive is not a supported DrawPath evidence exchange.')
            declarations = object_(agreement.get('files'), 'Evidence member digests')
            required = {'source/primary.zip', 'measurement.json', 'native-quantities.npz'}
            if set(declarations) != set(index) - {'exchange.json'} or not required.issubset(declarations):
                raise Error('The original exchange members do not match the signed inventory.', 409)
            imported = {name: member(archive, index, name, MAX_BYTES) for name in declarations}
            if any(digest(payload) != declarations[name] for name, payload in imported.items()):
                raise Error('An exchange member differs from its originally recorded digest.', 409)
        datum = object_(parse(imported['measurement.json'], 'Exchange material finding'), 'Exchange material finding')
        _verify_record(datum, agreement['finding_id'])
        if datum['receipt_sha256'] != agreement.get('receipt_sha256'):
            raise Error('The exchange receipt id does not match the retained finding.', 409)
        numerical = imported['native-quantities.npz']
        load_arrays(numerical)
        if digest(numerical) != datum['numerical_sha256']:
            raise Error('The imported numerical evidence does not match the retained finding.', 409)
        original_case = admit(imported['source/primary.zip'])
        if original_case.key != datum['case_id']:
            raise Error('The supplied original image archive belongs to a different case.', 409)
        comparison = datum.get('independent_case_id')
        second = None
        if comparison and comparison != original_case.key:
            if 'source/independent.zip' not in imported:
                raise Error('The separate witness case is absent from the evidence exchange.', 409)
            second = admit(imported['source/independent.zip'])
            if second.key != comparison:
                raise Error('The independent witness image archive belongs to a different case.', 409)
        self._commit_case(original_case, imported['source/primary.zip'], 'Exchange original.zip', '')
        if second is not None:
            self._commit_case(second, imported['source/independent.zip'], 'Exchange independent.zip', '')
        return self.save_finding(datum, numerical)
