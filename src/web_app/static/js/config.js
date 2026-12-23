(() => {
    'use strict';

    const root = document.getElementById('config');
    const el = key => document.getElementById(`config-${key}`);
    const urls = root.dataset;
    const section = urls.section;
    const operations = {prepare: 'prepare_data', generate: 'config_generate_draft', publish: 'config_publish_draft'};
    const labels = {queued: 'Pending', running: 'Running', succeeded: 'Completed', failed: 'Error',
        interrupted: 'Interrupted', active: 'Active', paused: 'Paused', completed: 'Completed', error: 'Error'};
    const repeat = {once: 'Once', daily: 'Daily', weekly: 'Weekly', monthly: 'Monthly'};
    const eastern = new Intl.DateTimeFormat('en-US', {
        dateStyle: 'medium', timeStyle: 'short', timeZone: 'America/New_York'
    });
    const resultCache = new Map();
    const resultRetry = new Map();
    const rendered = new Map();
    let state;
    let online = false;
    let busy = false;
    let refreshTask;
    let editing = null;
    let scheduleHistoryId = null;
    let scheduleHistory = null;
    let pendingJobs = [];
    let upcomingRefresh = true;
    let publishedRun;
    let trainNotice = '';
    let cutoffChosen = false;
    let validationChosen = false;
    // Every available model starts selected; only the user's own choices
    // override that (re-renders and late catalog loads keep them).
    const modelChoices = new Map();

    const active = job => job?.state === 'queued' || job?.state === 'running';
    const jobs = () => {
        const persisted = state?.jobs ?? [];
        return [...pendingJobs.filter(item => !persisted.some(job => job.run_id === item.run_id)), ...persisted];
    };
    const forOperation = operation => jobs().filter(job => job.operation === operation);
    const name = job => labels[job?.state] ?? 'Not started';
    const stamp = value => value && Number.isFinite(Date.parse(value)) ? `${eastern.format(new Date(value))} ET` : '—';
    const count = new Intl.NumberFormat('en-US', {maximumFractionDigits: 3});
    const percent = new Intl.NumberFormat('en-US', {style: 'percent', maximumFractionDigits: 1});
    const enabled = () => online && state?.enabled === true && !busy;
    const err = {invalid_action: 'The request was not valid. Check the settings and try again.',
        unavailable: 'The backend worker is unavailable.', unsafe_request: 'The backend rejected this connection.'};

    function node(tag, value, className) {
        const element = document.createElement(tag);
        if (className) element.className = className;
        if (value !== undefined) element.textContent = value;
        return element;
    }

    function setText(key, value) {
        const element = el(key);
        if (element.textContent !== value) element.textContent = value;
    }

    function replace(key, data, build) {
        const signature = JSON.stringify(data);
        if (rendered.get(key) === signature) return;
        el(key).replaceChildren(...build());
        rendered.set(key, signature);
    }

    async function json(url, options = {}) {
        const response = await fetch(url, {cache: 'no-store', signal: AbortSignal.timeout(10000), ...options});
        const data = await response.json().catch(() => null);
        if (!response.ok || !data) throw new Error(err[data?.error] || `Request failed (HTTP ${response.status}).`);
        return data;
    }

    function indicator(stage, job, message) {
        el(`${stage}-spinner`).hidden = !active(job);
        setText(`${stage}-state`, message);
    }

    function activity(job, heading) {
        const details = node('details', undefined, 'mb-2');
        const when = job.finished_at || job.started_at || job.queued_at;
        details.append(node('summary', `${heading} · ${name(job)}${when ? ` · ${stamp(when)}` : ''}`));
        if (job.error) details.append(node('p', job.error, 'text-danger mb-1'));
        const lines = (job.logs ?? []).slice(-8);
        details.append(list(lines, 'No activity messages reported.'));
        return details;
    }

    function list(lines, empty) {
        if (!lines.length) return node('p', empty, 'text-muted mb-2');
        const ul = node('ul', undefined, 'mb-2');
        lines.forEach(line => ul.append(node('li', line)));
        return ul;
    }

    function renderUpdate() {
        const history = state?.updates.history ?? [];
        const latest = pendingJobs[0] ?? history[0];
        const running = history.find(active) ?? (active(latest) ? latest : null);
        const current = running ?? latest;
        setText('last-success', state?.updates.last_success_at ? stamp(state.updates.last_success_at) : 'None recorded');
        const message = current?.state === 'succeeded' ? 'Data updated successfully.' :
            current?.state === 'failed' ? 'Could not complete the update. See update history for details.' : name(current);
        indicator('update', current, message);
        el('update-now').disabled = !enabled() || Boolean(running);
        renderElapsed(current);
        replace('update-history', history.map(({elapsed_seconds, ...job}) => job), () => history.length ?
            history.map(job => activity(job, job.source === 'scheduled' ? 'Scheduled update' : 'Manual update')) :
            [node('p', 'No updates recorded.')]);
    }

    function renderElapsed(job) {
        const started = Date.parse(job?.started_at);
        const end = job?.finished_at ? Date.parse(job.finished_at) : Date.now();
        const seconds = Number.isFinite(started) && (job?.state === 'running' || job?.finished_at) ?
            Math.max(0, Math.floor((end - started) / 1000)) : job?.elapsed_seconds;
        el('update-elapsed').hidden = !Number.isFinite(seconds);
        if (Number.isFinite(seconds)) setText('update-elapsed', `Elapsed: ${Math.floor(seconds / 60)}m ${Math.floor(seconds % 60)}s`);
    }

    function button(label, click, action) {
        const element = node('button', label, 'btn btn-sm btn-outline-secondary');
        element.type = 'button';
        element.dataset.scheduleAction = action;
        element.addEventListener('click', click);
        return element;
    }

    function editSchedule(schedule = null) {
        editing = schedule?.id ?? null;
        const form = el('schedule-form');
        form.elements.date.value = schedule?.date ?? '';
        form.elements.time.value = schedule?.time ?? '';
        form.elements.frequency.value = schedule?.frequency ?? 'once';
        setText('schedule-mode', editing ? 'Edit schedule' : 'New schedule');
        el('schedule-cancel').hidden = !editing;
        if (schedule) form.elements.date.focus();
    }

    function renderSchedules() {
        const schedules = state?.schedules ?? [];
        el('schedule-fields').disabled = !enabled();
        replace('schedules', schedules, () => schedules.length ? schedules.map(schedule => {
            const row = node('article', undefined, 'border rounded p-3 mb-2');
            const {id} = schedule;
            const pause = schedule.state === 'paused' ? 'resume' : 'pause';
            row.dataset.scheduleId = id;
            row.append(node('h4', `${repeat[schedule.frequency]} · ${schedule.date} at ${schedule.time} ET`, 'h6'),
                node('p', `${labels[schedule.state]} · Next update: ${schedule.next_due_at ? stamp(schedule.next_due_at) : 'None scheduled'}`));
            const controls = node('div', undefined, 'd-flex flex-wrap gap-2');
            controls.append(button('Edit', () => editSchedule(schedule), 'edit'),
                button(pause === 'resume' ? 'Resume' : 'Pause', () => submit(`schedule-${pause}`, {id}), pause),
                button('Delete', () => {
                    if (window.confirm('Delete this schedule?')) submit('schedule-delete', {id}, () => {
                        if (editing === id) editSchedule();
                        if (scheduleHistoryId === id) {
                            scheduleHistoryId = null;
                            scheduleHistory = null;
                        }
                    });
                }, 'delete'));
            const history = node('details', undefined, 'mt-2');
            history.open = scheduleHistoryId === id;
            history.append(node('summary', 'Schedule history'), node('div', 'Loading history…'));
            history.addEventListener('toggle', () => {
                if (history.open && scheduleHistoryId !== id) {
                    if (scheduleHistoryId) el('schedules').querySelectorAll('details[open]').forEach(other => {
                        if (other !== history) other.open = false;
                    });
                    scheduleHistoryId = id;
                    scheduleHistory = null;
                    refreshScheduleHistory();
                } else if (!history.open && scheduleHistoryId === id) {
                    scheduleHistoryId = null;
                    scheduleHistory = null;
                }
            });
            row.append(controls, history);
            return row;
        }) : [node('p', 'No schedules saved.')]);
        el('schedules').querySelectorAll('button').forEach(control => { control.disabled = !enabled(); });
        paintScheduleHistory();
    }

    function paintScheduleHistory() {
        if (!scheduleHistoryId) return;
        const row = [...el('schedules').children].find(item => item.dataset.scheduleId === scheduleHistoryId);
        const target = row?.querySelector('details > div');
        const signature = JSON.stringify(scheduleHistory);
        if (!target || target.dataset.signature === signature) return;
        target.dataset.signature = signature;
        const history = scheduleHistory?.history;
        target.replaceChildren(...(history?.length ? history.map(job => activity(job,
            `Occurrence due ${stamp(job.due_at)}`)) : [node('p', scheduleHistory?.error ??
                (history ? 'No occurrences recorded.' : 'Loading history…'))]));
    }

    async function refreshScheduleHistory() {
        const id = scheduleHistoryId;
        if (!id) return;
        paintScheduleHistory();
        const result = await json(`${urls.schedulesUrl}${encodeURIComponent(id)}/history`)
            .catch(error => ({error: error.message}));
        if (scheduleHistoryId !== id) return;
        scheduleHistory = result;
        paintScheduleHistory();
    }

    const result = (job, branch) => resultCache.get(job?.run_id)?.[branch];
    const shortId = id => id ? id.slice(0, 8) : '';
    const metricLabels = {home_mae: 'Home score MAE', away_mae: 'Away score MAE', avg_score_mae: 'Average score MAE',
        spread_mae: 'Spread MAE', win_accuracy: 'Win accuracy', n_samples: 'Validation samples',
        log_loss: 'Log loss', brier: 'Brier score', coverage: 'Evaluation coverage'};
    const probabilityScore = new Intl.NumberFormat(undefined, {maximumFractionDigits: 5});
    const modelInputs = () => [...el('models').querySelectorAll('input[name="models"]')];
    const split = () => ({cutoff_date: el('cutoff').value, val_season: el('validation-season').value});
    const matchesSplit = readiness => readiness?.cutoff_date === split().cutoff_date &&
        readiness?.val_season === split().val_season;

    const selectionIsReady = ({ready, rouseReady}, selected) => selected.length > 0 &&
        selected.every(input => input.value === 'rouse' ? rouseReady : ready);

    function trainingDetails(training) {
        return list([
            ...Object.entries(metricLabels).filter(([key]) => Number.isFinite(training.metrics?.[key]))
                .map(([key, label]) => {
                    const formatter = ['win_accuracy', 'coverage'].includes(key) ? percent :
                        ['log_loss', 'brier'].includes(key) ? probabilityScore : count;
                    return `${label}: ${formatter.format(training.metrics[key])}`;
                }),
            ...(training.cutoff_date ? [`Training cutoff: ${training.cutoff_date}`] : []),
            ...(training.val_season?.length ? [`Validation season: ${training.val_season.join(', ')}`] : []),
            ...(training.train_seasons?.length ? [`Training seasons: ${training.train_seasons.join(', ')}`] : [])
        ], 'No validation metrics reported.');
    }

    function forecastContext() {
        const models = state?.models ?? [];
        const preparations = forOperation(operations.prepare);
        const preparation = preparations[0];
        const readiness = result(preparation, 'prepared');
        const ready = readiness?.ready === true && readiness.run_id === preparation?.run_id &&
            matchesSplit(readiness);
        const rouseReady = readiness?.rouse?.ready === true && readiness.run_id === preparation?.run_id;
        const trainingJobs = jobs().filter(job => models.some(model => model.operation === job.operation));
        const version = el('predictor').value;
        const choices = trainingJobs.flatMap(job => {
            const run = result(job, 'training');
            const model = models.find(item => item.operation === job.operation);
            return run?.run_id === job.run_id && model?.available ? [{id: run.run_id,
                model: model.model === 'rouse' ? 'Rouse' : model.label,
                label: `${model.label} · ${stamp(run.created_at)} · ${shortId(run.run_id)}`}] : [];
        });
        if (models.some(model => model.model === 'baseline' && model.available)) {
            choices.unshift({id: 'baseline', model: 'Baseline', label: 'Baseline · formula'});
        }
        const predictionJobs = jobs().filter(job => [operations.generate, operations.publish].includes(job.operation));
        const draftJob = predictionJobs.find(job => job.operation === operations.generate);
        const draft = result(draftJob, 'draft');
        const publication = result(draftJob, 'publication');
        const preview = choices.find(choice => choice.id === version);
        const canPublish = draft?.draft_id === draftJob?.run_id && draft?.predictions?.length > 0 &&
            draft.model === preview?.model && (version === 'baseline' || draft.model_version === version) && !publication;
        return {models, preparation, readiness, ready, rouseReady, trainingJobs, choices, preview, predictionJobs, draftJob, draft,
            publication, canPublish};
    }

    const settingLabels = {xgb_trials: 'Tree tuning trials', epochs: 'MLP training rounds',
        patience: 'MLP early-stop patience'};

    function renderModelSettings(input, model) {
        const key = `settings-${input.value}`;
        const fields = (model?.settings ?? []).filter(field => Object.hasOwn(settingLabels, field.name));
        replace(key, fields, () => fields.map(field => {
            const label = node('label', settingLabels[field.name], 'd-block small mt-2');
            const control = node('input', undefined, 'form-control');
            control.type = 'number';
            control.name = field.name;
            control.min = field.min;
            control.max = field.max;
            control.step = 1;
            control.value = field.default;
            control.required = true;
            label.append(control);
            return label;
        }));
        for (const control of el(key).querySelectorAll('input')) {
            control.disabled = !input.checked || input.disabled;
        }
    }

    function selectedTrainingSettings(selected) {
        const settings = {};
        for (const input of selected) {
            const values = {};
            for (const control of el(`settings-${input.value}`).querySelectorAll('input')) {
                if (control.disabled) continue;
                if (!control.validity.valid) {
                    control.closest('details').open = true;
                    control.reportValidity();
                    return null;
                }
                values[control.name] = control.valueAsNumber;
            }
            if (Object.keys(values).length) settings[input.value] = values;
        }
        return settings;
    }

    function renderForecast() {
        const {models, preparation, readiness, ready, rouseReady, trainingJobs, choices, predictionJobs, draftJob, draft,
            publication, canPublish} = forecastContext();
        indicator('prepare', preparation, active(preparation) ? `${name(preparation)}: readiness check` : ready ?
            'Data ready for this training and validation split.' : readiness ? (matchesSplit(readiness) ?
                'Data is not ready for training. Review the findings below.' : 'Cutoff or validation season changed. Prepare data again.') :
                (preparation ? `${name(preparation)}: no readiness result available.` : 'Waiting for readiness check.'));
        el('prepare').disabled = !enabled() || Boolean(active(preparation)) || !el('cutoff').validity.valid ||
            !el('validation-season').validity.valid;
        const seasons = readiness?.candidate_seasons ?? [];
        replace('validation-options', seasons, () => seasons.map(season => {
            const option = node('option');
            option.value = season;
            return option;
        }));
        replace('readiness', [readiness, preparation], () => [
            ...(readiness ? [list([
                `Cutoff: ${readiness.cutoff_date} · Validation season: ${readiness.val_season}`,
                `Historical rows: ${readiness.historical_rows} · Incomplete games: ${readiness.incomplete_games} · Duplicate games: ${readiness.duplicate_games}`,
                `Invalid candidate rows: ${readiness.invalid_candidate_rows} · Training rows: ${readiness.n_train} · Validation rows: ${readiness.n_val}`,
                ...(!readiness.n_train ? ['No training games remain. Choose a later cutoff with games from another season, or add earlier history.'] : []),
                ...(!readiness.n_val ? ['No validation games match this season before the cutoff. Choose a season with completed games.'] : []),
                ...(seasons.length ? [`Seasons with usable games: ${seasons.join(', ')}.`] : []),
                ...(readiness.rouse ? [`Rouse Adapted: ${rouseReady ? 'ready' : 'not ready'} · ${count.format(readiness.rouse.n_train)} training, ${count.format(readiness.rouse.n_val)} evaluation games.`] : [])
            ], '')] : []),
            ...(preparation ? [activity(preparation, 'Readiness check')] : [])
        ]);

        el('models').disabled = !online || !state?.enabled;
        const inputs = modelInputs();
        for (const input of inputs) {
            const model = models.find(item => item.model === input.value);
            input.disabled = !model?.available;
            input.checked = !input.disabled && (modelChoices.get(input.value) ?? true);
            setText(`model-${input.value}`, model ? `${model.details}${model.available ? '' : ` · Unavailable${model.unavailable_reason ? `: ${model.unavailable_reason}` : ''}`}` : 'Model information unavailable.');
            renderModelSettings(input, model);
        }
        const available = inputs.filter(input => !input.disabled);
        const selected = available.filter(input => input.checked);
        el('select-all').disabled = !available.length;
        el('select-all').checked = available.length > 0 && selected.length === available.length;
        el('select-all').indeterminate = selected.length > 0 && selected.length < available.length;
        const canTrain = selectionIsReady({ready, rouseReady}, selected);
        const ongoingTraining = trainingJobs.find(active);
        indicator('train', ongoingTraining, ongoingTraining ? `${name(ongoingTraining)}: training selected models` :
            selected.length && !canTrain ? 'Waiting for data readiness for the selected models.' :
                trainNotice || (trainingJobs.length ? `${name(trainingJobs[0])}: see results and activity.` : 'Choose models to train.'));
        el('train').disabled = !enabled() || !canTrain || Boolean(ongoingTraining);
        const recent = ongoingTraining ?? trainingJobs[0];
        const logs = (recent?.logs ?? []).slice(-5);
        const modelLabel = models.find(model => model.operation === recent?.operation)?.label;
        replace('training-log', [modelLabel, recent?.state, recent?.error, logs], () => recent ? [
            node('p', `${modelLabel} · ${name(recent)}`, 'mb-1 fw-semibold'),
            ...(recent.error ? [node('p', recent.error, 'text-danger mb-1')] : []),
            list(logs, 'No activity messages reported yet.')
        ] : [node('p', 'No training activity yet.', 'mb-0')]);
        replace('training-history', trainingJobs.map(job => [job, result(job, 'training')]), () => trainingJobs.length ?
            trainingJobs.map(job => {
                const training = result(job, 'training');
                const model = models.find(item => item.operation === job.operation);
                const heading = `${model.label} · ${shortId(job.run_id)}${training?.created_at ? ` · ${stamp(training.created_at)}` : ''}`;
                const details = activity(job, heading);
                if (training) {
                    details.open = job === trainingJobs[0];
                    details.append(trainingDetails(training));
                }
                return details;
            }) : [node('p', 'No training jobs recorded.')]);

        const selectedVersion = el('predictor').value;
        replace('predictor', choices, () => [['', 'Select a model'], ...choices.map(choice => [choice.id, choice.label])]
            .map(([value, label]) => Object.assign(node('option', label), {value})));
        el('predictor').value = choices.some(choice => choice.id === selectedVersion) ? selectedVersion : '';
        el('predictor').disabled = !choices.length;
        const ongoingPrediction = predictionJobs.find(active);
        indicator('predict', ongoingPrediction, ongoingPrediction ? `${name(ongoingPrediction)}: ${ongoingPrediction.operation === operations.publish ? 'publishing predictions' : 'generating draft'}` :
            publication ? `Published ${publication.published_count} predictions · ${stamp(publication.published_at)}` :
                draft ? (canPublish ? 'Draft ready to publish.' : 'Select the matching model version to publish this draft.') :
                    draftJob ? `${name(draftJob)}: no valid draft available.` : 'No draft selected.');
        el('generate').disabled = !enabled() || !el('predictor').value || Boolean(ongoingPrediction);
        el('publish').disabled = !enabled() || !canPublish || Boolean(ongoingPrediction);
        setText('draft-context', draft ? `${draft.model} · ${draft.season} · ${draft.predictions.length} games · Generated ${stamp(draft.generated_at)}` : '');
        replace('prediction-history', predictionJobs.map(job => [job, result(job, 'draft'), result(job, 'publication')]), () =>
            predictionJobs.length ? predictionJobs.map(job => {
                const saved = result(job, 'draft');
                const receipt = result(job, 'publication');
                const details = activity(job, saved ? `${saved.model} draft · ${stamp(saved.generated_at)}` :
                    `${job.operation === operations.publish ? 'Publication' : 'Draft'} · ${shortId(job.run_id)}`);
                if (saved) {
                    details.open = job === draftJob;
                    details.append(list([
                        `Model version: ${saved.model_version} · Season: ${saved.season}`,
                        receipt ? `Published ${receipt.published_count} · ${stamp(receipt.published_at)}` : 'Not published',
                        ...saved.predictions.map(game => {
                            const matchup = `${game.away_team} at ${game.home_team} · ${stamp(game.tipoff_utc)}`;
                            const probability = game.prediction?.pred_home_win_pct;
                            return Number.isFinite(probability) && probability >= 0 && probability <= 1
                                ? `${matchup} · ${game.away_team} win chance: ${percent.format(1 - probability)} · ${game.home_team} win chance: ${percent.format(probability)}`
                                : `${matchup} · Win chances unavailable`;
                        })
                    ], 'No draft games.'));
                }
                return details;
            }) : [node('p', 'No predictions generated in Config.')]);
    }

    async function loadResults() {
        const trainingOperations = (state.models ?? []).map(model => model.operation).filter(Boolean);
        const preparation = forOperation(operations.prepare)[0];
        const candidates = state.jobs.filter(job => job.state === 'succeeded' &&
            (job === preparation || [operations.generate, ...trainingOperations].includes(job.operation)));
        const ids = new Set(candidates.map(job => job.run_id));
        for (const cache of [resultCache, resultRetry]) {
            for (const key of cache.keys()) if (!ids.has(key)) cache.delete(key);
        }
        const missing = candidates.filter(job => {
            if (resultRetry.get(job.run_id) > Date.now()) return false;
            const saved = resultCache.get(job.run_id);
            return !saved || (job.operation === operations.generate && !saved.publication && saved.checked < Date.now() - 12000);
        });
        const latest = candidates.find(job => job.operation === operations.generate);
        if (upcomingRefresh && latest && !missing.includes(latest)) missing.unshift(latest);
        const prepIndex = missing.indexOf(preparation);
        if (prepIndex > 0) missing.unshift(...missing.splice(prepIndex, 1));
        await Promise.all(missing.slice(0, 8).map(async job => {
            try {
                const data = await json(`${urls.resultsUrl}${encodeURIComponent(job.run_id)}`);
                resultCache.set(job.run_id, {...data, checked: Date.now()});
                resultRetry.delete(job.run_id);
            } catch {
                // Do not enable a gate without a verified result. Back off before retrying.
                resultCache.delete(job.run_id);
                resultRetry.set(job.run_id, Date.now() + 10000);
            }
        }));
    }

    async function loadUpcoming() {
        upcomingRefresh = false;
        try {
            const upcoming = await json(urls.upcomingUrl);
            replace('upcoming', upcoming, () => [node('p', `${upcoming.season} · Next ${upcoming.days} days`), list(
                upcoming.games.map(game => {
                    const predictions = game.predictions.filter(item => Number.isFinite(item.home_win_probability));
                    return `${game.away_team} at ${game.home_team} · ${stamp(game.tipoff_utc)} · ${predictions.length ?
                        predictions.map(item => `${item.predictor}: ${percent.format(item.home_win_probability)} ${game.home_team} win chance`).join('; ') : 'No published predictions'}`;
                }), 'No upcoming games.')]);
        } catch (error) {
            replace('upcoming', error.message, () => [node('p', `Could not load upcoming games: ${error.message}`)]);
        }
    }

    function render() {
        if (section === 'update') renderUpdate();
        else if (section === 'scheduled') renderSchedules();
        else renderForecast();
    }

    function refresh() {
        if (refreshTask) return refreshTask;
        refreshTask = (async () => {
            try {
                state = await json(urls.stateUrl);
                online = true;
                pendingJobs = pendingJobs.filter(item => !state.jobs.some(job => job.run_id === item.run_id));
                setText('status', state.enabled ? '' : 'The backend worker is stopped. Saved information is read-only.');
                if (section === 'forecast') {
                    const publication = forOperation(operations.publish)[0];
                    const published = publication?.state === 'succeeded' && publication.run_id !== publishedRun;
                    if (published) upcomingRefresh = true;
                    await loadResults();
                    const preparation = forOperation(operations.prepare)[0];
                    const saved = result(preparation, 'prepared');
                    if (!cutoffChosen && saved?.cutoff_date) {
                        el('cutoff').value = saved.cutoff_date;
                        cutoffChosen = true;
                    }
                    if (!validationChosen && saved?.val_season) {
                        el('validation-season').value = saved.val_season;
                        validationChosen = true;
                    }
                    if (published) publishedRun = publication.run_id;
                    if (upcomingRefresh) await loadUpcoming();
                } else if (section === 'scheduled') {
                    await refreshScheduleHistory();
                }
            } catch (error) {
                online = false;
                setText('status', `Could not refresh Config. Retrying… ${error.message}`);
            }
            render();
        })().finally(() => { refreshTask = null; });
        return refreshTask;
    }

    async function submit(action, params = {}, onSuccess) {
        if (!enabled()) return;
        busy = true;
        setText('error', '');
        render();
        try {
            await refreshTask;
            const response = await json(urls.actionsUrl, {method: 'POST', headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({action, params})});
            const operation = action === 'update' ? 'update-data' : operations[action];
            if (operation && response.run_id) pendingJobs.unshift({run_id: response.run_id, operation, state: 'queued'});
            if (action === 'train') {
                pendingJobs.unshift(...response.jobs.map(job => ({...job, state: 'queued'})));
                trainNotice = response.skipped_formula_models.includes('baseline') ? 'Baseline is a formula and does not require training.' : '';
            }
            onSuccess?.();
            render();
        } catch (error) {
            setText('error', error.message);
        } finally {
            await refresh();
            busy = false;
            render();
        }
    }

    if (section === 'update') {
        el('update-now').addEventListener('click', () => submit('update'));
        setInterval(() => {
            const history = state?.updates.history ?? [];
            renderElapsed(history.find(active) ?? history[0]);
        }, 1000);
    } else if (section === 'scheduled') {
        el('schedule-cancel').addEventListener('click', () => editSchedule());
        el('schedule-form').addEventListener('submit', event => {
            event.preventDefault();
            const params = Object.fromEntries(new FormData(event.currentTarget));
            if (editing) params.id = editing;
            submit(editing ? 'schedule-edit' : 'schedule-create', params, () => editSchedule());
        });
    } else {
        el('cutoff').addEventListener('input', () => {
            cutoffChosen = true;
            renderForecast();
        });
        el('validation-season').addEventListener('input', () => {
            validationChosen = true;
            renderForecast();
        });
        el('models').addEventListener('change', event => {
            const changed = event.target === el('select-all')
                ? modelInputs().filter(input => !input.disabled) : [event.target];
            for (const input of changed) {
                if (input.name !== 'models') continue;
                if (input !== event.target) input.checked = event.target.checked;
                modelChoices.set(input.value, input.checked);
            }
            renderForecast();
        });
        el('predictor').addEventListener('change', renderForecast);
        el('prepare').addEventListener('click', () => submit('prepare', split()));
        el('train').addEventListener('click', () => {
            const context = forecastContext();
            const selected = modelInputs().filter(input => input.checked && !input.disabled);
            if (!selectionIsReady(context, selected)) return;
            const {preparation} = context;
            const settings = selectedTrainingSettings(selected);
            if (settings === null) return;
            const models = selected.map(input => input.value);
            const splitParams = models.some(model => model !== 'rouse') ? split() : {};
            submit('train', {...splitParams, prepared_run_id: preparation.run_id,
                models, ...(Object.keys(settings).length ? {settings} : {})});
        });
        el('generate').addEventListener('click', () => {
            const {preview} = forecastContext();
            if (preview) submit('generate', preview.id === 'baseline' ? {model: preview.model} :
                {model: preview.model, run_id: preview.id});
        });
        el('publish').addEventListener('click', () => {
            const {canPublish, draft} = forecastContext();
            if (canPublish) submit('publish', {draft_id: draft.draft_id});
        });
    }

    // Poll public snapshots only. The backend owns every job and schedule.
    async function poll() {
        if (!busy) await refresh();
        setTimeout(poll, 2500);
    }
    poll();
})();
