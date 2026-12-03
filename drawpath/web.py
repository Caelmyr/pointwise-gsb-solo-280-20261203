"""Local DrawPath measurement service and immutable evidence exchange routes."""

from base64 import b64encode
from io import BytesIO
import os
from pathlib import Path
from threading import BoundedSemaphore

from flask import Flask, jsonify, request, send_file
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from .contracts import Error, MAX_BYTES, ident, integer, object_, parse
from .ingestion import typed_stack
from .ledger import ARCHIVE_LIMIT, Ledger, load_arrays
from .reporting import csv_report, render
from .workbench import calculate, operation_schema, start_settings


APP = Path(__file__).resolve().parents[1]
UI = APP / 'static'
TEACHING = APP / 'drawpath' / 'fixtures' / 'drawpath-teaching-d17.zip'
MAX_RECIPE = 450_000


def download(data, media_type, filename=None):
    return send_file(BytesIO(data), mimetype=media_type, download_name=filename, as_attachment=filename is not None,
                     max_age=0, conditional=False)


def payload(maximum=MAX_RECIPE):
    if request.content_length is not None and request.content_length > maximum:
        raise Error('The original request payload exceeds the operation limit.', 413)
    blob = request.stream.read(maximum + 1)
    if len(blob) > maximum:
        raise Error('The original request payload exceeds the operation limit.', 413)
    return object_(parse(blob, 'Measurement request'), 'Measurement request')


def uploaded(field, maximum):
    source = request.files.get(field)
    if source is None:
        raise Error('Choose an original ZIP file to upload.')
    raw = source.stream.read(maximum + 1)
    if len(raw) > maximum:
        raise Error('The archived upload is too large for the selected import.', 413)
    return raw, (source.filename or 'archive.zip')


def coordinate(name, minimum, maximum):
    raw = request.args.get(name)
    if raw is None or len(raw) > 9 or not raw.isdecimal():
        raise Error(f'Provide an integer original sensor coordinate for {name}.')
    return integer(int(raw), name, minimum, maximum)


def headers(response):
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Referrer-Policy'] = 'no-referrer'
    response.headers['Cache-Control'] = 'no-store'
    response.headers['Content-Security-Policy'] = ("default-src 'self'; img-src 'self' data: blob:; "
                                                  "style-src 'self'; script-src 'self'; connect-src 'self'; "
                                                  "base-uri 'none'; frame-ancestors 'none'; object-src 'none'")
    return response


def errors(error):
    return jsonify({'error': str(error)}), error.status


def too_big(error):
    return jsonify({'error': 'This upload exceeds the supported local archive size.'}), 413


def http_error(error):
    if request.path.startswith('/api/'):
        return jsonify({'error': error.description}), error.code
    return error


class Service:
    def __init__(self, folder, sample):
        self.ledger = Ledger(folder)
        self.demo = Path(sample)
        self.calculation_lock = BoundedSemaphore(2)

    def session_result(self, public_id, recipe):
        method = ident(recipe.get('operation'), 'Measurement operation')
        settings = object_(recipe.get('settings', {}), 'Measurement controls')
        secondary = recipe.get('independent_case')
        case = self.ledger.case(public_id)
        related = None if secondary is None else self.ledger.case(secondary)
        acquired = self.calculation_lock.acquire(timeout=9)
        if not acquired:
            raise Error('DrawPath is working on this original case. Try again after the current measurement completes.', 503)
        try:
            result, arrays = calculate(method, case, settings, related)
            return case, related, method, settings, result, arrays
        finally:
            self.calculation_lock.release()


def _case_routes(app, service):
    bank = service.ledger

    @app.get('/')
    def home():
        return send_file(UI / 'index.html', max_age=0)

    @app.get('/health')
    def health():
        return jsonify({'app': 'DrawPath', **bank.health()})

    @app.get('/api/operations')
    def catalog():
        return jsonify(operation_schema())

    @app.get('/api/cases')
    def cases():
        return jsonify(bank.library())

    @app.post('/api/cases')
    def submit_case():
        data, name = uploaded('archive', MAX_BYTES)
        incoming, record = bank.add(data, name, request.form.get('notes', ''))
        return jsonify({'case': incoming.public(), 'index': record}), 201

    @app.post('/api/cases/typed')
    def submit_typed_case():
        raw, name = uploaded('archive', MAX_BYTES)
        metadata = request.form.get('metadata', '')
        if len(metadata.encode('utf-8')) > 350_000:
            raise Error('The typed detector coordinate sidecard is too large.', 413)
        controls = object_(parse(metadata, 'Typed detector sidecard'), 'Typed detector sidecard')
        native = typed_stack(raw, controls)
        incoming, record = bank.add(native, name, request.form.get('notes', ''))
        return jsonify({'case': incoming.public(), 'index': record}), 201

    @app.get('/api/cases/<case_id>/typed-original.npz')
    def typed_original(case_id):
        acquired = bank.case(case_id)
        native = acquired.asset('typed_source', required=True)
        return download(native, 'application/octet-stream', f'{acquired.key}-typed-original.npz')

    @app.post('/api/cases/demo')
    def demo():
        if not service.demo.is_file():
            raise Error('The local teaching archive is not installed.', 404)
        incoming, record = bank.add(service.demo.read_bytes(), service.demo.name, 'Procedural synthetic teaching observations')
        additional = service.demo.with_name('drawpath-teaching-d17-repeat.zip')
        if additional.is_file():
            bank.add(additional.read_bytes(), additional.name, 'Independently clocked procedural teaching repeat')
        return jsonify({'case': incoming.public(), 'index': record}), 201

    @app.get('/api/cases/<case_id>')
    def details(case_id):
        case = bank.case(case_id)
        return jsonify({'case': case.public(), 'index': bank.metadata(case_id), 'defaults': start_settings(case),
                        'workspace': bank.workspace(case_id), 'saved_findings': bank.list_findings(case_id)})

    @app.get('/api/cases/<case_id>/original.zip')
    def original_archive(case_id):
        bank.metadata(case_id)
        return download(bank.native_bytes(case_id), 'application/zip', f'{case_id}-original.zip')

    @app.put('/api/cases/<case_id>/workspace')
    def workspace(case_id):
        request_body = payload()
        return jsonify(bank.save_workspace(case_id, request_body.get('revision'), request_body.get('settings')))

    @app.get('/api/cases/<case_id>/frames/<frame_id>')
    def raw_frame(case_id, frame_id):
        packet = bank.case(case_id)
        frame = packet.frame(frame_id)
        return jsonify(frame.info())

    @app.get('/api/cases/<case_id>/frames/<frame_id>/preview.png')
    def preview_frame(case_id, frame_id):
        frame = bank.case(case_id).frame(frame_id)
        return download(frame.display(), 'image/png')

    @app.get('/api/cases/<case_id>/frames/<frame_id>/original')
    def captured_frame(case_id, frame_id):
        case = bank.case(case_id)
        frame = case.frame(frame_id)
        extension = 'png' if frame.content_type == 'image/png' else 'tiff'
        return download(case.file_bytes[frame.capture.image], frame.content_type, f'{frame.key}-sensor.{extension}')

    @app.get('/api/cases/<case_id>/frames/<frame_id>/coverage.png')
    def original_support(case_id, frame_id):
        case = bank.case(case_id)
        frame = case.frame(frame_id)
        if frame.capture.support is None:
            raise Error('This acquisition did not include a separate original support raster.', 404)
        return download(case.file_bytes[frame.capture.support], 'image/png', f'{frame.key}-support.png')

    @app.get('/api/cases/<case_id>/frames/<frame_id>/point')
    def at(case_id, frame_id):
        case = bank.case(case_id)
        frame = case.frame(frame_id)
        x = coordinate('x', 0, case.sensor.width - 1)
        y = coordinate('y', 0, case.sensor.height - 1)
        value, state = frame.at(x, y)
        return jsonify({'roi': frame.roi.public(), 'source_xy': [x, y], 'source_time_ns': str(frame.capture.clock_ns),
                        'original_physical_mm': case.sensor.mm([x, y]).tolist(), 'adc': value, 'state': state})


def _finding_routes(app, service):
    bank = service.ledger

    @app.post('/api/cases/<case_id>/measure')
    def measure(case_id):
        recipe = payload()
        case, _, _, _, result, arrays = service.session_result(case_id, recipe)
        image = b64encode(render(result, case, arrays)).decode('ascii')
        return jsonify({'result': result, 'preview_png_base64': image})

    @app.post('/api/cases/<case_id>/save')
    def save(case_id):
        recipe = payload()
        case, check, method, settings, result, arrays = service.session_result(case_id, recipe)
        independent_id = None if check is None else check.key
        label = recipe.get('title') or result['measurement']['title']
        record, native = bank.prepare(case.key, independent_id, method, label, settings, result, arrays)
        saved = bank.save_finding(record, native)
        return jsonify(saved), 201

    @app.get('/api/findings')
    def findings():
        return jsonify(bank.list_findings(request.args.get('case')))

    @app.get('/api/findings/<finding_id>')
    def saved_result(finding_id):
        return jsonify(bank.finding(finding_id))

    @app.get('/api/findings/<finding_id>/view.png')
    def saved_image(finding_id):
        record = bank.finding(finding_id)
        source = bank.case(record['case_id'])
        arrays = load_arrays(bank.native_quantities(finding_id))
        return download(render(record['result'], source, arrays), 'image/png')

    @app.get('/api/findings/<finding_id>/table.csv')
    def table_export(finding_id):
        result = bank.finding(finding_id)
        return download(csv_report(result['result']['observations']), 'text/csv', f'{finding_id}-readings.csv')

    @app.get('/api/findings/<finding_id>/values.npz')
    def numeric_export(finding_id):
        data = bank.native_quantities(finding_id)
        return download(data, 'application/octet-stream', f'{finding_id}-measurements.npz')

    @app.get('/api/findings/<finding_id>/evidence.zip')
    def exchange_zip(finding_id):
        record = bank.finding(finding_id)
        source = bank.case(record['case_id'])
        arrays = load_arrays(bank.native_quantities(finding_id))
        plot = render(record['result'], source, arrays)
        details = csv_report(record['result']['observations'])
        observed = bank.original_exchange(finding_id, {'observed-view.png': plot, 'observed-table.csv': details})
        return download(observed, 'application/zip', f'{finding_id}-evidence.zip')

    @app.post('/api/findings/<finding_id>/reproduce')
    def reproduce(finding_id):
        original = bank.finding(finding_id)
        recipe = {'independent_case': original['independent_case_id'], 'operation': original['operation'], 'settings': original['settings']}
        case, _, _, _, result, arrays = service.session_result(original['case_id'], recipe)
        observed, _ = bank.prepare(case.key, original['independent_case_id'], original['operation'], original['name'],
                                  original['settings'], result, arrays)
        same = observed['receipt_sha256'] == original['receipt_sha256']
        if not same:
            raise Error('The fresh measurement from original pixels differs from the retained result.', 409)
        return jsonify({'finding_id': finding_id, 'same_measurement_from_originals': same, 'receipt_sha256': observed['receipt_sha256']})

    @app.post('/api/exchange')
    def receive_exchange():
        raw, _ = uploaded('archive', ARCHIVE_LIMIT)
        return jsonify(bank.accept_exchange(raw)), 201


def create_app(path=None, fixtures=None):
    app = Flask(__name__, static_folder=str(UI), static_url_path='/static')
    app.config.update(MAX_CONTENT_LENGTH=ARCHIVE_LIMIT + 3_000_000, MAX_FORM_PARTS=6, MAX_FORM_MEMORY_SIZE=1_000_000)
    app.after_request(headers)
    app.register_error_handler(Error, errors)
    app.register_error_handler(RequestEntityTooLarge, too_big)
    app.register_error_handler(HTTPException, http_error)
    storage = path if path is not None else os.environ.get('DRAWPATH_DATA', '.data')
    state = Service(storage, TEACHING if fixtures is None else fixtures)
    _case_routes(app, state)
    _finding_routes(app, state)
    return app


def launch():
    bind = os.environ.get('DRAWPATH_HOST', '127.0.0.1')
    port = int(os.environ.get('DRAWPATH_PORT', '8080'))
    create_app().run(host=bind, port=port, threaded=True, use_reloader=False)


if __name__ == '__main__':
    launch()
