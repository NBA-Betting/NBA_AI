"""Local-only Config state, result and action routes."""

import json
import re
import sqlite3

from flask import Blueprint, jsonify, request
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from src.config_runtime.runtime import GENERATE, PREPARE, PUBLISH
from src.config_runtime.model_workflow import model_catalog
from src.forecast_jobs.api import _ORIGIN, _invalid_constant, _loopback, _origin, _unique_object
from src.forecast_jobs.service import MAX_BODY_BYTES, JobServiceUnavailable


_RUN_ID = re.compile(r'[0-9a-f]{32}')
_FIELDS = {
    'update': ((), ()),
    'prepare': ((), ('cutoff_date', 'val_season')),
    'train': (('prepared_run_id', 'models'), ('cutoff_date', 'val_season', 'settings')),
    'generate': (('model',), ('run_id', 'season')),
    'publish': (('draft_id',), ()),
    'schedule-create': (('date', 'time', 'frequency'), ()),
    'schedule-edit': (('id', 'date', 'time', 'frequency'), ()),
    'schedule-pause': (('id',), ()),
    'schedule-resume': (('id',), ()),
    'schedule-delete': (('id',), ()),
}


def _id(value):
    return isinstance(value, str) and _RUN_ID.fullmatch(value) is not None


def create_config_api(runtime):
    bp = Blueprint('config_api', __name__, url_prefix='/api/config')

    @bp.before_request
    def require_local():
        expected = _origin(request.scheme, request.environ.get('HTTP_HOST', ''))
        if expected is None or not _loopback(request.remote_addr or ''):
            return jsonify(error='unsafe_request'), 403
        if request.method == 'POST':
            supplied = _ORIGIN.fullmatch(request.headers.get('Origin', ''))
            if supplied is None or _origin(*supplied.groups()) != expected:
                return jsonify(error='unsafe_request'), 403

    @bp.after_request
    def no_cache(response):
        response.headers['Cache-Control'] = 'no-store'
        return response

    @bp.errorhandler(JobServiceUnavailable)
    @bp.errorhandler(sqlite3.Error)
    def unavailable(_error):
        return jsonify(error='unavailable'), 503

    @bp.get('/state')
    def state():
        if runtime is not None:
            return jsonify(runtime.state())
        return jsonify(enabled=False, updates=dict(history=[], last_success_at=None),
                       schedules=[], jobs=[], models=model_catalog())

    @bp.get('/results/<run_id>')
    def results(run_id):
        if not _id(run_id):
            return jsonify(error='not_found'), 404
        empty = dict(prepared=None, training=None, draft=None, publication=None)
        return jsonify(runtime.results(run_id) if runtime is not None else empty)

    @bp.get('/schedules/<schedule_id>/history')
    def history(schedule_id):
        if not _id(schedule_id):
            return jsonify(error='not_found'), 404
        schedules = runtime.schedules if runtime else None
        return jsonify(history=schedules.history(schedule_id) if schedules else [])

    @bp.post('/actions')
    def actions():
        if request.mimetype != 'application/json':
            return jsonify(error='unsupported_media_type'), 415
        limit = request.max_content_length
        request.max_content_length = MAX_BODY_BYTES if limit is None else min(limit, MAX_BODY_BYTES)
        try:
            body = json.loads(request.get_data(cache=False).decode('utf-8'),
                              object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
            if not isinstance(body, dict) or set(body) != {'action', 'params'}:
                raise ValueError('Invalid action body')
            name, params = body['action'], body['params']
            if not isinstance(name, str) or name not in _FIELDS or not isinstance(params, dict):
                raise ValueError('Invalid action')
            required, optional = _FIELDS[name]
            if not set(required) <= params.keys() or params.keys() - set(required + optional):
                raise ValueError('Invalid action fields')
            if any(not _id(value) for key, value in params.items() if key.endswith('_id') or key == 'id'):
                raise ValueError('Invalid ID')
            if 'settings' in params and not isinstance(params['settings'], dict):
                raise ValueError('Invalid model settings')
            if any(not isinstance(value, str) for key, value in params.items() if key not in {'models', 'settings'}):
                raise ValueError('Invalid action value')
            if runtime is None or runtime.schedules is None:
                raise JobServiceUnavailable('Config worker is not running')
            if name.startswith('schedule-'):
                try:
                    return jsonify(schedule=runtime.edit_schedule(name, params))
                except KeyError:
                    return jsonify(error='invalid_action'), 400
            if name == 'train':
                return jsonify(runtime.enqueue_training(params)), 202
            if name == 'update':
                return jsonify(run_id=runtime.update.submit()), 202
            operation = {'prepare': PREPARE, 'generate': GENERATE, 'publish': PUBLISH}[name]
            return jsonify(run_id=runtime.service.submit(operation, params)), 202
        except RequestEntityTooLarge:
            return jsonify(error='body_too_large'), 413
        except (BadRequest, ValueError, RecursionError):
            return jsonify(error='invalid_action'), 400

    return bp
