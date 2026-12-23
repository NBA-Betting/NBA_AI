(() => {
    'use strict';

    const byId = (id) => document.getElementById(`forecast-${id}`);
    const page = document.getElementById('forecast');
    const { catalogUrl, jobsUrl, upcomingUrl } = page.dataset;
    const tipoffFormat = new Intl.DateTimeFormat('en-US', {
        timeZone: 'America/New_York', weekday: 'short', month: 'short', day: 'numeric',
        hour: 'numeric', minute: '2-digit', timeZoneName: 'short',
    });
    const percentFormat = new Intl.NumberFormat('en-US', { style: 'percent', maximumFractionDigits: 1 });
    const jobSelect = byId('job-select');
    const activateButton = byId('activate');
    const operations = new Map();
    const submitButtons = new Map();
    const fieldTypes = new Set(['integer', 'number', 'date', 'text', 'select', 'boolean']);
    const runIdPattern = /^[a-zA-Z0-9_-]+$/;
    let selectedJob = null;
    let detailRequest = 0;
    let submitting = false;
    let refreshing = false;
    let jobOptions = '';
    let jobCount = 0;
    let upcomingRequest = 0;
    let lastSubmitted = null;
    let completedUpdates = new Set();

    function node(tag, className, content = '') {
        const element = document.createElement(tag);
        element.className = className;
        element.textContent = content;
        return element;
    }

    function announce(id, message) {
        const target = byId(id);
        if (target.textContent !== message) target.textContent = message;
    }

    async function requestJson(url, body) {
        const headers = { Accept: 'application/json' };
        const options = { headers, mode: 'same-origin', credentials: 'same-origin', cache: 'no-store' };
        if (body !== undefined) {
            headers['Content-Type'] = 'application/json';
            options.method = 'POST';
            options.body = JSON.stringify(body);
        }
        const response = await fetch(url, options);
        if (!response.ok) {
            const payload = await response.json().catch(() => null);
            const code = payload?.error;
            throw new Error(typeof code === 'string' ? code : `HTTP ${response.status}`);
        }
        return response.json();
    }

    function renderMatchup(game) {
        const card = node('article', 'card card-body');
        card.append(node('h3', 'h5', `${game.away_team} at ${game.home_team}`));
        const date = Date.parse(game.tipoff_utc);
        if (Number.isFinite(date)) {
            const time = node('time', 'text-muted small mb-2', tipoffFormat.format(date));
            time.dateTime = game.tipoff_utc;
            card.append(time);
        }
        const comparisons = node('dl', 'forecast-comparisons mb-0');
        for (const { predictor, home_win_probability: probability } of game.predictions) {
            if (typeof predictor !== 'string' || !Number.isFinite(probability) || probability < 0 || probability > 1) continue;
            const home = Math.round(probability * 1000);
            const row = node('div', 'forecast-comparison');
            const values = node('dd', 'forecast-probabilities mb-0');
            values.append(
                node('span', '', `${game.away_team} win chance: ${percentFormat.format((1000 - home) / 1000)}`),
                node('span', '', `${game.home_team} win chance: ${percentFormat.format(home / 1000)}`),
            );
            row.append(node('dt', '', predictor), values);
            comparisons.append(row);
        }
        if (comparisons.children.length) card.append(comparisons);
        else card.append(node('p', 'text-muted mb-0', 'No predictions available for this game yet.'));
        return card;
    }

    async function loadUpcoming() {
        const request = ++upcomingRequest;
        announce('upcoming-error', '');
        announce('upcoming-status', 'Loading upcoming games…');
        try {
            const { games, published_models: models } = await requestJson(upcomingUrl);
            if (request !== upcomingRequest) return;
            if (!Array.isArray(games) || !Array.isArray(models)) throw new Error('invalid response');
            byId('games').replaceChildren(...games.map(renderMatchup));
            announce('published-models', models.length ? `Published models: ${models.join(', ')}` :
                'No published models. Activate a successful training run to publish one.');
            announce('upcoming-status', games.length
                ? `${games.length} upcoming ${games.length === 1 ? 'game' : 'games'}. Win probabilities are estimates.`
                : 'No upcoming games in this window.');
        } catch (error) {
            if (request !== upcomingRequest) return;
            byId('games').replaceChildren();
            announce('published-models', '');
            announce('upcoming-status', '');
            announce('upcoming-error', `Could not load upcoming games (${error.message}). Reload the page to retry.`);
        }
    }

    function makeField(field, id, disabled) {
        const group = node('div', field.type === 'boolean' ? 'form-check mb-3' : 'mb-3');
        const label = node('label', field.type === 'boolean' ? 'form-check-label' : 'form-label',
            field.required && field.type !== 'boolean' ? `${field.label} (required)` : field.label);
        const control = field.type === 'select'
            ? node('select', 'form-select')
            : node('input', field.type === 'boolean' ? 'form-check-input' : 'form-control');
        control.id = id;
        control.name = field.name;
        control.disabled = disabled;
        label.htmlFor = id;

        if (field.type === 'select') {
            control.add(new Option('Select an option', ''));
            field.options.forEach((option, index) => control.add(new Option(option, String(index))));
            const index = field.options.indexOf(field.default);
            control.value = index < 0 ? '' : String(index);
        } else if (field.type === 'boolean') {
            control.type = 'checkbox';
            control.checked = field.default === true;
        } else {
            const numeric = field.type === 'integer' || field.type === 'number';
            control.type = numeric ? 'number' : field.type;
            if (numeric) {
                control.step = field.type === 'integer' ? '1' : 'any';
                if (field.min != null) control.min = field.min;
                if (field.max != null) control.max = field.max;
            }
            if (field.default != null) control.value = field.default;
        }
        if (field.type === 'boolean') {
            // Both checked and unchecked submit a value; required must not force true.
            group.append(control, label);
        } else {
            control.required = Boolean(field.required);
            group.append(label, control);
        }
        return { group, control, field };
    }

    function renderOperation(operation, container) {
        const prefix = `forecast-operation-${container.children.length}-${operation.kind}`;
        const column = node('div', 'col-12 col-lg-6');
        const form = node('form', 'card card-body h-100');
        const title = node('h3', 'h5', operation.label);
        title.id = `${prefix}-title`;
        form.setAttribute('aria-labelledby', title.id);
        form.append(title);
        const inputs = operation.fields.map((field, index) => {
            const input = makeField(field, `${prefix}-${index}`, !operation.enabled);
            form.append(input.group);
            return input;
        });
        if (!operation.enabled) {
            form.append(node('p', 'text-muted', operation.unavailable_reason || 'Unavailable.'));
        }
        const button = node('button', 'btn btn-primary align-self-start',
            operation.kind === 'train' ? `Train: ${operation.label}` : 'Generate predictions');
        button.type = 'submit';
        button.disabled = !operation.enabled;
        submitButtons.set(operation.id, button);
        form.append(button);
        form.addEventListener('submit', (event) => {
            event.preventDefault();
            if (submitting || !operation.enabled) return;
            const values = [];
            for (const { control, field } of inputs) {
                if (field.type === 'boolean') values.push([field.name, control.checked]);
                else if (control.value !== '') {
                    let value = control.value;
                    if (field.type === 'select') value = field.options[Number(value)];
                    if (field.type === 'integer' || field.type === 'number') {
                        value = control.valueAsNumber;
                        if (!Number.isFinite(value) || (field.type === 'integer' && !Number.isSafeInteger(value))) {
                            announce('submit-error', `${field.label} needs a valid ${field.type}.`);
                            return;
                        }
                    }
                    values.push([field.name, value]);
                }
            }
            submit(operation.id, Object.fromEntries(values));
        });
        column.append(form);
        container.append(column);
    }

    async function loadCatalog() {
        announce('catalog-status', 'Loading forecast operations…');
        try {
            const catalog = await requestJson(catalogUrl);
            if (!Array.isArray(catalog.operations)) throw new Error('invalid response');
            for (const operation of catalog.operations) {
                if (!operation || typeof operation.id !== 'string' || operations.has(operation.id)) continue;
                const isTraining = operation.kind === 'train' && !['activate', 'generate_predictions'].includes(operation.id);
                const isPrediction = operation.kind === 'predict' && operation.id === 'generate_predictions';
                const isActivation = operation.kind === 'activate' && operation.id === 'activate';
                if (!isTraining && !isPrediction && !isActivation) continue;
                if (typeof operation.label !== 'string' || typeof operation.enabled !== 'boolean' ||
                    !Array.isArray(operation.fields) || !operation.fields.every((field) => field &&
                        typeof field.name === 'string' && typeof field.label === 'string' && fieldTypes.has(field.type) &&
                        (field.type !== 'select' || (Array.isArray(field.options) &&
                            field.options.every((option) => typeof option === 'string'))))) continue;
                operations.set(operation.id, operation);
                if (isTraining || isPrediction) renderOperation(operation, byId(isTraining ? 'training' : 'prediction'));
            }
            if (!byId('training').children.length) byId('training').append(node('p', 'text-muted', 'No training operations available.'));
            if (!byId('prediction').children.length) byId('prediction').append(node('p', 'text-muted', 'Prediction generation is unavailable.'));
        } catch (error) {
            announce('catalog-error', `Could not load forecast operations (${error.message}). Reload the page to retry.`);
        } finally {
            announce('catalog-status', '');
            updateControls();
        }
    }

    function canActivate() {
        return operations.get('activate')?.enabled === true && selectedJob !== null &&
            selectedJob.run_id === jobSelect.value && selectedJob.state === 'succeeded' &&
            operations.get(selectedJob.operation)?.kind === 'train';
    }

    function updateControls() {
        for (const button of submitButtons.values()) button.setAttribute('aria-disabled', String(submitting || button.disabled));
        activateButton.setAttribute('aria-disabled', String(submitting || !canActivate()));
        const activation = operations.get('activate');
        announce('activation-note', !activation?.enabled
            ? activation?.unavailable_reason || 'Activation is unavailable.'
            : 'Only succeeded training runs can be activated. You will be asked to confirm.');
    }

    async function submit(id, params) {
        if (submitting || operations.get(id)?.enabled !== true || (id === 'activate' && !canActivate())) return;
        submitting = true;
        updateControls();
        const label = operations.get(id).label;
        lastSubmitted = null;
        announce('submit-error', '');
        announce('submit-status', `Submitting ${label}…`);
        try {
            const result = await requestJson(jobsUrl, { operation: id, params });
            if (typeof result.run_id !== 'string') throw new Error('invalid response');
            lastSubmitted = { id: result.run_id, label };
            announce('submit-status', `${label} queued. Run ${result.run_id}.`);
            refreshJobs();
        } catch (error) {
            announce('submit-status', '');
            announce('submit-error', `Could not submit ${label} (${error.message}).`);
        } finally {
            submitting = false;
            updateControls();
        }
    }

    activateButton.addEventListener('click', () => {
        if (submitting || !canActivate()) return;
        const runId = selectedJob.run_id;
        if (window.confirm(`Activate training run ${runId}? This changes the model used for future predictions.`)) {
            submit('activate', { run_id: runId });
        }
    });

    async function refreshDetail() {
        const request = ++detailRequest;
        const runId = jobSelect.value;
        if (!runId) {
            announce('jobs-status', jobCount ? `${jobCount} recent job(s). Select a job to view details.` : 'No forecast jobs yet.');
            return;
        }
        try {
            const job = await requestJson(`${jobsUrl}/${encodeURIComponent(runId)}`);
            if (request !== detailRequest) return;
            if (job.run_id !== runId || typeof job.state !== 'string') throw new Error('invalid response');
            selectedJob = job;
            byId('job-detail').hidden = false;
            const progress = byId('progress');
            const percent = Number.isFinite(job.progress) && job.progress >= 0 && job.progress <= 100 ? job.progress : null;
            if (percent === null) progress.removeAttribute('value');
            else if (percent !== progress.value || !progress.hasAttribute('value')) progress.value = percent;
            announce('log', Array.isArray(job.logs) && job.logs.length ? job.logs.join('\n') : 'No log messages yet.');
            announce('jobs-status', `${job.state}${percent === null ? '' : ` · ${percent}%`}${job.error ? ` · ${job.error}` : ''}`);
            announce('detail-error', '');
        } catch (error) {
            if (request !== detailRequest) return;
            selectedJob = null;
            byId('job-detail').hidden = true;
            announce('jobs-status', '');
            announce('detail-error', `Could not load job details (${error.message}).`);
        } finally {
            if (request === detailRequest) updateControls();
        }
    }

    function changeJob() {
        selectedJob = null;
        byId('job-detail').hidden = true;
        updateControls();
        announce('detail-error', '');
        if (jobSelect.value) announce('jobs-status', 'Loading job details…');
        refreshDetail();
    }

    jobSelect.addEventListener('change', changeJob);

    async function refreshJobs() {
        if (refreshing) return;
        refreshing = true;
        try {
            const result = await requestJson(jobsUrl);
            if (!Array.isArray(result.jobs)) throw new Error('invalid response');
            const jobs = result.jobs.filter((job) => typeof job?.run_id === 'string' && runIdPattern.test(job.run_id));
            const submitted = jobs.find((job) => job.run_id === lastSubmitted?.id);
            if (submitted) {
                announce('submit-status', `${lastSubmitted.label} ${submitted.state}. Run ${submitted.run_id}.`);
            }
            const updates = jobs.filter((job) =>
                (job.operation === 'activate' && job.state === 'succeeded') ||
                (job.operation === 'generate_predictions' && ['succeeded', 'failed'].includes(job.state))
            ).map((job) => job.run_id);
            if (updates.some((id) => !completedUpdates.has(id))) loadUpcoming();
            completedUpdates = new Set(updates);
            const options = jobs.map((job) => [job.run_id,
                `${operations.get(job.operation)?.label || job.operation} — ${job.state} — ${job.run_id}`]);
            jobCount = jobs.length;
            const key = JSON.stringify(options);
            const previous = jobSelect.value;
            if (jobOptions !== key) {
                const existing = new Map(Array.from(jobSelect.options, (option) => [option.value, option]));
                options.forEach(([id, label], index) => {
                    const option = existing.get(id) || new Option(label, id);
                    existing.delete(id);
                    if (option.text !== label) option.text = label;
                    const next = jobSelect.options[index + 1];
                    if (option !== next) jobSelect.insertBefore(option, next || null);
                });
                existing.delete('');
                existing.forEach((option) => option.remove());
                jobSelect.value = jobs.some((job) => job.run_id === previous) ? previous : '';
                jobOptions = key;
            }
            announce('jobs-error', '');
            if (jobSelect.value !== previous) changeJob();
            else await refreshDetail();
        } catch (error) {
            if (!jobSelect.value) announce('jobs-status', '');
            announce('jobs-error', `Could not refresh recent jobs (${error.message}). Retrying automatically.`);
            if (jobSelect.value) await refreshDetail();
        } finally {
            refreshing = false;
        }
    }

    announce('jobs-status', 'Loading recent jobs…');
    loadUpcoming();
    loadCatalog().then(refreshJobs);
    setInterval(refreshJobs, 3000);
})();
