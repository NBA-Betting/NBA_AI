"""Local-only Flask HTTP adapter, with no application registration side effects."""

from ipaddress import ip_address
import json
import re

from flask import Blueprint, jsonify, request
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from .service import ForecastJobService, InvalidJob, JobServiceUnavailable, MAX_BODY_BYTES


_AUTHORITY = re.compile(r'(\[[0-9a-fA-F:.]+\]|[a-zA-Z0-9.]+)(?::([0-9]{1,5}))?')
_ORIGIN = re.compile(r'(https?)://(.+)')


def _loopback(address: str) -> bool:
    try:
        return '%' not in address and ip_address(address).is_loopback
    except ValueError:
        return False


def _origin(scheme: str, authority: str):
    match = _AUTHORITY.fullmatch(authority)
    if not match or scheme not in ('http', 'https'):
        return None
    name, port_text = match.groups()
    if name.lower() == 'localhost':
        host = 'localhost'
    else:
        address = name.strip('[]')
        if not _loopback(address) or (name.startswith('[') != (':' in address)):
            return None
        host = str(ip_address(address))
    port = int(port_text) if port_text is not None else (443 if scheme == 'https' else 80)
    return (scheme, host, port) if 0 < port <= 65535 else None


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('duplicate JSON keys')
    return result


def _invalid_constant(value):
    raise ValueError(f'invalid JSON constant: {value}')


def create_forecast_api(job_service: ForecastJobService, *, private_operations=()) -> Blueprint:
    """Expose job submit/list/detail under /api/forecast/jobs.

    Register on a loopback server without middleware that rewrites WSGI peer,
    scheme, or Host from forwarded headers. This adapter does not trust those
    headers. Writes require an explicit matching browser Origin, even locally.
    """
    bp = Blueprint('forecast_api', __name__, url_prefix='/api/forecast/jobs')

    @bp.before_request
    def require_local_request():
        expected = _origin(request.scheme, request.environ.get('HTTP_HOST', ''))
        if expected is None or not _loopback(request.remote_addr or ''):
            return jsonify(error='unsafe_request'), 403
        if request.method == 'POST':
            supplied = _ORIGIN.fullmatch(request.headers.get('Origin', ''))
            if supplied is None or _origin(*supplied.groups()) != expected:
                return jsonify(error='unsafe_request'), 403

    @bp.errorhandler(JobServiceUnavailable)
    def unavailable(_error):
        return jsonify(error='unavailable'), 503

    @bp.after_request
    def no_cache(response):
        response.headers['Cache-Control'] = 'no-store'
        return response

    @bp.post('')
    def submit():
        if request.mimetype != 'application/json':
            return jsonify(error='unsupported_media_type'), 415
        limit = request.max_content_length
        request.max_content_length = MAX_BODY_BYTES if limit is None else min(limit, MAX_BODY_BYTES)
        try:
            body = json.loads(request.get_data(cache=False).decode('utf-8'),
                              object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
            if not isinstance(body, dict) or set(body) != {'operation', 'params'}:
                raise InvalidJob('invalid job object')
            if body['operation'] in private_operations:
                raise InvalidJob('operation requires the Config API')
            run_id = job_service.submit(body['operation'], body['params'])
        except RequestEntityTooLarge:
            return jsonify(error='body_too_large'), 413
        except (ValueError, RecursionError, BadRequest):
            return jsonify(error='invalid_job'), 400
        return jsonify(run_id=run_id), 202

    @bp.get('')
    def list_jobs():
        return jsonify(jobs=job_service.list_jobs())

    @bp.get('/<run_id>')
    def get_job(run_id):
        job = job_service.get_job(run_id)
        if job is None:
            return jsonify(error='not_found'), 404
        return jsonify(job)

    return bp
