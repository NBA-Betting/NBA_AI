"""Composition of Config operations on the existing owner-locked worker."""

import logging
from pathlib import Path
import sqlite3
from threading import Event, Thread

from src.config_runtime import drafts, model_workflow as models
from src.config_runtime.schedules import UpdateSchedules
from src.config_runtime.updates import UPDATE_OPERATION, UpdateData, update_operation
from src.forecast_jobs.service import JobServiceUnavailable


GENERATE = 'config_generate_draft'
PUBLISH = 'config_publish_draft'
PREPARE = models.PREPARE_DATA_OPERATION_ID
PRIVATE_OPERATIONS = (UPDATE_OPERATION, PREPARE, GENERATE, PUBLISH)
MODEL_OPERATIONS = ('train_ridge', 'train_xgboost', 'train_mlp', 'train_rouse')


def operations(root, db_path, get_job, layouts):
    return {
        UPDATE_OPERATION: update_operation(),
        PREPARE: models.prepare_data_operation(db_path),
        **drafts.draft_operations(root, db_path, get_job, layouts),
    }


class ConfigRuntime:
    """A scheduler can only run while the launcher owns the job-service lock."""

    def __init__(self, service, root, db_path, layouts):
        self.service = service
        self.root = root
        self.db_path = Path(db_path)
        self.layouts = layouts
        self.update = UpdateData(service)
        self.schedules = None
        self._ticker = None
        self._stop = Event()

    def start(self):
        if self._ticker is not None:
            return
        self.schedules = UpdateSchedules(self.service)
        self._stop.clear()
        self._ticker = Thread(target=self._run, name='config-scheduler', daemon=True)
        try:
            self._ticker.start()
        except Exception:
            self._ticker = None
            self.schedules = None
            raise

    def _run(self):
        while not self._stop.is_set():
            try:
                self.schedules.tick()
            except (sqlite3.Error, JobServiceUnavailable, ValueError, OverflowError):
                logging.getLogger(__name__).exception('Config schedule tick failed')
            self._stop.wait(1)

    def close(self):
        self._stop.set()
        if self._ticker is not None:
            self._ticker.join()
            self._ticker = None
        self.schedules = None

    def state(self):
        schedules = self.schedules
        configured = set(PRIVATE_OPERATIONS + MODEL_OPERATIONS)
        return {
            'enabled': schedules is not None,
            'updates': {'history': self.update.history(), 'last_success_at': self.update.last_success_at()},
            'schedules': [self._schedule_view(item, schedules) for item in schedules.list()] if schedules else [],
            'models': models.model_catalog(),
            'jobs': [job for job in self.service.list_jobs() if job['operation'] in configured],
        }

    def results(self, run_id):
        job = self.service.get_job(run_id)
        result = dict(prepared=None, training=None, draft=None, publication=None)
        if not job or job['state'] != 'succeeded':
            return result
        get = self.service.get_job
        if job['operation'] == PREPARE:
            result['prepared'] = models.prepared_data_result(self.root, get, run_id)
        elif job['operation'] in MODEL_OPERATIONS:
            result['training'] = models.staged_training_result(self.root, get, self.layouts, run_id)
        elif job['operation'] == GENERATE:
            result['draft'] = drafts.read_draft(self.root, get, run_id)
            result['publication'] = drafts.read_publication(self.db_path, run_id)
        return result

    def enqueue_training(self, params):
        prepared_id = params['prepared_run_id']
        selections = params['models']
        if selections == ['rouse'] and params.keys() & {'cutoff_date', 'val_season'}:
            raise ValueError('Rouse Adapted uses a fixed training split.')
        cutoff = params.get('cutoff_date', '2026-03-31')
        validation = params.get('val_season', '2025-2026')
        plan = models.training_requests(selections, cutoff_date=cutoff, val_season=validation,
                                        settings=params.get('settings'))
        result = models.prepared_data_result(self.root, self.service.get_job, prepared_id)
        selected = {row['model'] for row in plan['requests']} | set(plan['skipped_formula_models'])
        if (selected - {'rouse'} and
                (not result or not result['ready'] or (result['cutoff_date'], result['val_season']) != (cutoff, validation))):
            raise ValueError('A matching ready data check is required')
        if 'rouse' in selected and (not result or result.get('rouse', {}).get('ready') is not True):
            raise ValueError('A Rouse-ready data check is required')
        return models.submit_training_plan(self.service.submit, plan)

    @staticmethod
    def _schedule_view(record, schedules):
        return record | {'next_due_at': schedules.next_due_at(record)} if record is not None else None

    def edit_schedule(self, action, params):
        schedules = self.schedules
        if schedules is None:
            raise JobServiceUnavailable('Config worker is not running')
        if action == 'schedule-create':
            record = schedules.create(params['date'], params['time'], params['frequency'])
        elif action == 'schedule-edit':
            record = schedules.edit(params['id'], params['date'], params['time'], params['frequency'])
        elif action == 'schedule-pause':
            record = schedules.pause(params['id'])
        elif action == 'schedule-resume':
            record = schedules.resume(params['id'])
        else:
            schedules.delete(params['id'])
            record = None
        return self._schedule_view(record, schedules)
