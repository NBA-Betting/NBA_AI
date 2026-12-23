# Config module
Evolve the existing Forecast surface without changing the visual system or algorithms.
Started from `ed134fe`; work remains local to the feature branch.

## Specs
- S1 «Reemplazar la sección Forecast por **Config**, incorporando tres funcionalidades principales:» «**Update Data:**» «**Scheduled:**» «**Forecast:**» «Mantener la estética original» «No realizar modificaciones innecesarias en otras páginas.»
- S2 «Ejecutar el proceso inmediatamente después de la acción del usuario.» «Mostrar fecha y hora de la última actualización exitosa.» «Mostrar tiempo transcurrido durante la ejecución.» «Evitar ejecuciones simultáneas del mismo proceso.» «Mantener el historial de ejecuciones.» «No mostrar porcentajes de progreso ficticios si el proceso no proporciona esa información.» «Solo actualizar datos (recomendado)»
- S3 «Una sola vez.» «Diariamente.» «Semanalmente.» «Mensualmente.» «Guardar programación.» «Editar programación.» «Pausar.» «Reactivar.» «Eliminar.» «La ejecución programada debe continuar funcionando aunque el usuario cierre el navegador.» «Backend stays running (recommended for servers)»
- S4 «**1. Preparar datos → 2. Entrenar y validar → 3. Predecir y publicar**» «Validar la existencia de información histórica.» «Detectar registros incompletos.» «Identificar posibles duplicados.» «Verificar que los datos estén preparados para entrenamiento.»
- S5 «Baseline» «Linear» «Tree» «MLP» «Permitir seleccionar:» «Un modelo.» «Varios modelos.» «Todos los modelos.» «Detalles técnicos» «**2026-03-31**» «Utilizar únicamente métricas compatibles con el tipo de problema y proporcionadas realmente por el pipeline.»
- S6 «**[Generar predicciones]**» «**[Publicar predicciones]**» «No permitir publicar predicciones inexistentes.» «No publicar automáticamente sin una acción explícita del usuario.» «No sobrescribir resultados existentes sin aplicar las reglas de versionado del proyecto.» «Usar las vistas existentes (recomendado)»
- S7 «No utilizar procesos vinculados exclusivamente al ciclo de vida del navegador.» «Todos los comandos deben ejecutarse desde rutas controladas del backend, sin construir comandos de shell a partir de texto libre introducido por el usuario.» «Considera que todo debe ser en ingles alguna duda antes de partir?»

## Tasks
- T1 | S1, S4, S5, S6, S7 | Design and implement the Config navigation and visual shell | `1d836e3`; public route RED 9 failed/13 passed, GREEN 22 passed; connected controls deferred to T5
- T2 | S2, S3, S7 | Add data-only background refresh and persistent scheduling | `6052239`, 48 focused tests; independent verification unavailable (quota) after exact retry preparation
- T3 | S4, S5, S7 | Add readiness, multi-model staged training, and actual evaluation results | `878b8ae`, 56 focused tests; persisted background preparation; native review not due
- T4 | S6, S7 | Separate verified draft generation from explicit versioned publication | `18dcc31`, 24 focused tests; independent verification unavailable (quota)
- T5 | S1–S7 | Integrate Config end-to-end and verify compatibility | HTTP/runtime `9428c1d`, UI/Edge `a6249ce`; 300 passed, five Windows symlink skips; independent source/backend checks passed; independent Edge blocked by browser setup

- T6 | S5, S7 | Implement `design/config-module/02-settings-rail.html` in production and address `x5x8es2q` | `167fd38`; implementation and comments complete; independent backend pass, browser launch unavailable

## Implementation handoffs
- T2 owns the scheduler, fixed data-only refresh operation and atomic enqueue/deduplication primitives; T5 wires them into the existing runtime owner and HTTP composition. No OS task or frontend timer. Persist schedule settings and occurrence history; if the backend was down, enqueue at most the latest due occurrence per schedule after restart, never replay a backlog. Show Eastern Time explicitly, handle DST deterministically and keep the selected monthly day across short months.
- T3 owns readiness/multi-model job helpers and read-only training results from actual legacy metadata. Reuse private artifact layouts and eligibility; keep Baseline visible as a formula, not as a fake successful training job. Legacy direct APIs and the old advanced trainer catalog must keep working.
- T4 owns Config draft generation and explicit publication helpers; use trusted validated training run IDs, allow Baseline without a checkpoint, and never expose a draft through the current Games or published results. Pin actual model/version, season, fixtures, and generation time. Publication is idempotent by draft ID, preserves history, revalidates tipoffs and availability, and never silently activates a staged model or marks nonexistent output published.
- T5 composes new operations, local/same-origin guards, browser views, status and history once the individual APIs are functional. Preserve `/forecast` compatibility; shared nav uses Config. Keep existing Games/Dashboard prediction semantics.
- Integration HTTP contract: GET `/api/config/state` → `{enabled, updates:{history,last_success_at}, schedules, models, jobs}`; existing public job snapshots, update history with timestamps, schedule snapshots with nullable `next_due_at` UTC, model views from model_catalog. Include only relevant Config/training jobs, newest first. GET `/api/config/results/<run_id>` → `{prepared, training, draft, publication}` (nullable branches; for draft id the publication receipt lookup uses that same id). GET `/api/config/schedules/<id>/history` → `{history}`. Apply loopback and no-store to all, existing exact same-origin JSON restrictions to POST.
- POST `/api/config/actions` JSON `{action, params}`. Allowed: `update` (empty); `prepare` (`cutoff_date`, optional `val_season`); `train` (`prepared_run_id`, `models`, `cutoff_date`, optional `val_season` and a `settings` object keyed by selected `tree`/`mlp`); `generate` (`model` as Baseline/Linear/Tree/MLP, `run_id` for trainable, optional `season`); `publish` (`draft_id`). Queued single job returns `202 {run_id}`, train `202 {jobs,skipped_formula_models}`. `schedule-create` (`date,time,frequency`), `schedule-edit` (`id,date,time,frequency`), `schedule-pause|schedule-resume|schedule-delete` (`id`) return `200 {schedule}` (null on delete). Unknown and malformed input return `400 {error}`; unavailable worker returns `503 {error}`. Enforce readiness and matching splits on the server-side Config training action.

## Log
- L1

# Rediseño del módulo Forecast → Config

## 1. Objetivo general

Rediseñar la página actual **Forecast**, transformándola en un módulo denominado **Config**, que permita gestionar la actualización de datos, la programación de procesos automáticos y el entrenamiento y publicación de modelos predictivos.

### Principios fundamentales

- **Mantener la estética original:** respetar el diseño visual existente, los colores, la tipografía, los componentes y el sistema de navegación de la aplicación.
- **Simplicidad:** ocultar la complejidad técnica de los procesos Python y Machine Learning.
- **Experiencia intuitiva:** cualquier usuario debe comprender qué operación está ejecutando sin conocimientos técnicos.
- **Procesamiento en segundo plano:** las operaciones largas no deben bloquear la interfaz.
- **Transparencia:** mostrar estados, progreso, resultados y errores.
- **Consistencia:** reutilizar componentes y patrones existentes siempre que sea posible.

**Importante:** Antes de implementar cualquier cambio, inspeccionar la estructura actual del proyecto, identificar los componentes reutilizables y comprender cómo funciona el pipeline existente.

No realizar modificaciones innecesarias en otras páginas.

---

# 2. Nueva estructura de Config

Reemplazar la sección Forecast por **Config**, incorporando tres funcionalidades principales:

1. **Update Data:** actualización manual de datos.
2. **Scheduled:** programación automática de actualizaciones.
3. **Forecast:** preparación de datos, entrenamiento y publicación de modelos predictivos.

### Diseño de navegación

Crear un menú que permita acceder fácilmente a las tres funcionalidades.

Utilizar el estilo de navegación existente, preferiblemente mediante pestañas o tarjetas de acceso.

Cada sección debe incluir:

- Título.
- Descripción breve.
- Estado actual.
- Acción principal claramente identificable.
- Indicadores visuales de ejecución.
- Mensajes de éxito o error.

Evitar interfaces excesivamente técnicas.

---

# 3. Módulo Update Data

## Objetivo

Permitir actualizar manualmente los datos utilizados por el sistema predictivo.

### Interfaz propuesta

Mostrar una tarjeta principal:

**Actualización de datos**

Descripción:

"Actualiza la información utilizada para generar los pronósticos. El proceso recopila, procesa y prepara los datos más recientes."

Acción principal:

**[Actualizar ahora]**

### Comportamiento

Al pulsar el botón, ejecutar en segundo plano:

`python -m src.pipeline.orchestrator --mode=full --season=Current`

### Requisitos funcionales

1. Ejecutar el proceso inmediatamente después de la acción del usuario.
2. No bloquear la interfaz durante la ejecución.
3. Mostrar estados:
   - Pendiente.
   - Ejecutando.
   - Completado.
   - Error.
4. Mostrar fecha y hora de la última actualización exitosa.
5. Mostrar tiempo transcurrido durante la ejecución.
6. Mostrar un indicador de actividad.
7. Permitir consultar los errores cuando corresponda.
8. Evitar ejecuciones simultáneas del mismo proceso.
9. Mantener el historial de ejecuciones.

### Experiencia visual

Durante la ejecución:

**Actualizando datos...**

Mostrar un indicador animado acompañado del estado real del proceso.

Al finalizar:

**✓ Datos actualizados correctamente**

Mostrar la fecha y hora de finalización.

En caso de error:

**No fue posible completar la actualización.**

Ofrecer una opción para consultar detalles o volver a intentarlo.

No mostrar porcentajes de progreso ficticios si el proceso no proporciona esa información.

---

# 4. Módulo Scheduled

## Objetivo

Permitir que el usuario programe actualizaciones automáticas sin necesidad de utilizar directamente cron, scripts BAT o herramientas del sistema operativo.

### Interfaz propuesta

Crear una sección visual denominada:

**Actualizaciones programadas**

Descripción:

"Programa cuándo deseas que el sistema actualice automáticamente los datos."

### Componentes

**1. Calendario**

Incorporar un selector de fecha visual consistente con la estética de la aplicación.

**2. Selector de hora**

Permitir seleccionar la hora de ejecución.

**3. Frecuencia**

Ofrecer las siguientes alternativas:

- Una sola vez.
- Diariamente.
- Semanalmente.
- Mensualmente.

**4. Estado de programación**

Mostrar si la programación se encuentra:

- Activa.
- Pausada.
- Completada.
- Con error.

**5. Acciones**

- Guardar programación.
- Editar programación.
- Pausar.
- Reactivar.
- Eliminar.

### Funcionamiento técnico

Cuando el usuario guarde una programación:

1. Validar fecha, hora y frecuencia.
2. Registrar la configuración de programación.
3. Crear o actualizar una tarea persistente en el sistema.
4. Ejecutar automáticamente el pipeline cuando corresponda.
5. Registrar el resultado de cada ejecución.

El comando ejecutado será:

`python -m src.pipeline.orchestrator --mode=full --season=Current`

### Planificador del sistema

Implementar el mecanismo adecuado según el entorno de despliegue:

- Linux: cron o un scheduler equivalente.
- Windows: Task Scheduler mediante scripts compatibles.
- Contenedores o servidores: mecanismo persistente compatible con la infraestructura.

No asumir el sistema operativo antes de inspeccionar el proyecto.

**Requisito crítico:** La ejecución programada debe continuar funcionando aunque el usuario cierre el navegador.

La programación no debe depender de temporizadores del frontend.

### Diseño sugerido

Mostrar visualmente:

**Próxima actualización**

Fecha: [Fecha configurada]

Hora: [Hora configurada]

Frecuencia: [Frecuencia]

Estado: ● Activa

Incorporar una sección adicional para visualizar el historial de actualizaciones automáticas.

---

# 5. Módulo Forecast

## Objetivo

Transformar Forecast en un asistente visual extremadamente sencillo que permita preparar datos, entrenar modelos y publicar predicciones.

El usuario no debe necesitar conocimientos de Machine Learning.

La experiencia debe organizarse en tres etapas claramente diferenciadas.

## Diseño principal

Crear un flujo visual de tres pasos:

**1. Preparar datos → 2. Entrenar y validar → 3. Predecir y publicar**

Cada etapa debe tener:

- Descripción sencilla.
- Estado de ejecución.
- Acción principal.
- Resultado.
- Indicador visual de finalización.

Permitir avanzar solo cuando estén satisfechos los requisitos de la siguiente etapa.

---

## ETAPA 1: Preparar datos

### Objetivo

Preparar la información necesaria para entrenar modelos de predicción.

### Descripción para el usuario

"Preparamos el historial de partidos, revisamos la calidad de los datos y organizamos la información que utilizarán los modelos."

### Funcionalidades

- Consultar datos disponibles.
- Validar la existencia de información histórica.
- Detectar registros incompletos.
- Identificar posibles duplicados.
- Verificar que los datos estén preparados para entrenamiento.

Reutilizar los procesos de preparación existentes.

No implementar nuevas transformaciones si ya están contempladas en el pipeline.

### Interfaz

**Paso 1: Preparar datos**

Estado: Pendiente / Preparando / Listo / Error.

Acción:

**[Preparar datos]**

Resultado esperado:

**✓ Datos preparados para entrenamiento**

Proporcionar un resumen sencillo con la información disponible.

---

## ETAPA 2: Entrenar y validar

### Objetivo

Permitir seleccionar uno o varios modelos predictivos, entrenarlos y consultar sus resultados.

### Modelos disponibles

El sistema debe reconocer los siguientes modelos:

### Modelo 1: Baseline

**Tipo:** Fórmula estadística.

Descripción para el usuario:

"Utiliza los promedios de puntos por partido de los equipos para generar una predicción sencilla."

Configuración técnica:

- Basado en promedios Team PPG.
- No requiere archivo de modelo entrenado.

### Modelo 2: Linear

**Tipo:** Ridge Regression.

Descripción para el usuario:

"Analiza estadísticas anteriores para encontrar relaciones y estimar resultados futuros."

Configuración técnica:

- Ridge Regression.
- 43 variables históricas.
- Variables calculadas mediante ventanas móviles de partidos anteriores.

### Modelo 3: Tree

**Tipo:** XGBoost.

Descripción para el usuario:

"Identifica patrones complejos en los datos históricos para mejorar las predicciones."

Configuración técnica:

- XGBoost.
- Mismas variables utilizadas por Linear.
- Hiperparámetros optimizados mediante Optuna.

### Modelo 4: MLP

**Tipo:** Red neuronal.

Descripción para el usuario:

"Utiliza una red neuronal para aprender patrones complejos a partir del historial de partidos."

Configuración técnica:

- Arquitectura: 256-128-64.
- Función de pérdida: Huber Loss.

### Diseño de selección

Mostrar los cuatro modelos mediante tarjetas seleccionables.

Cada tarjeta debe incluir:

- Nombre.
- Tipo.
- Explicación sencilla.
- Configuración técnica resumida.
- Estado del modelo.
- Indicador de disponibilidad.

Permitir seleccionar:

- Un modelo.
- Varios modelos.
- Todos los modelos.

La experiencia predeterminada debe ser sencilla.

Las configuraciones avanzadas deben permanecer ocultas en una sección desplegable denominada **Detalles técnicos**.

### Fecha de corte

Incorporar un selector visual:

**Entrenar con datos hasta: [Fecha]**

Utilizar inicialmente como referencia:

**2026-03-31**

Permitir modificar la fecha cuando el pipeline admita este parámetro.

### Ejecución

El comando de entrenamiento existente es:

`python scripts/train_legacy_models.py --cutoff-date 2026-03-31`

La implementación debe comprobar cómo el script selecciona los modelos.

**No asumir que acepta parámetros adicionales para seleccionar modelos individuales.**

Si esa capacidad no existe:

- Inspeccionar el script.
- Reutilizar su lógica.
- Implementar la selección individual de modelos de forma compatible.
- Mantener el funcionamiento del entrenamiento existente.

Los entrenamientos deben ejecutarse en segundo plano.

### Estados

- Sin entrenar.
- En entrenamiento.
- Entrenado.
- Validado.
- Error.

### Validación

Al completar el entrenamiento, presentar métricas de evaluación disponibles.

Priorizar indicadores fáciles de comprender:

- Precisión o calidad predictiva.
- Error de predicción.
- Fecha del último entrenamiento.
- Resultado de la validación.

Utilizar únicamente métricas compatibles con el tipo de problema y proporcionadas realmente por el pipeline.

No inventar métricas o resultados.

Si las métricas son técnicas, incluir explicaciones sencillas.

### Acción principal

**[Entrenar modelos seleccionados]**

Durante el entrenamiento, mostrar:

**Entrenando modelos...**

El usuario podrá seguir utilizando la aplicación.

Al finalizar:

**✓ Entrenamiento completado**

Mostrar un resumen del resultado de cada modelo.

---

## ETAPA 3: Predecir y publicar

### Objetivo

Utilizar los modelos preparados para generar predicciones y poner sus resultados a disposición del sistema.

### Descripción

"Utiliza los modelos entrenados para generar nuevas predicciones y consultar sus resultados."

### Funcionalidades

- Seleccionar un modelo entrenado y validado.
- Generar predicciones.
- Consultar los resultados disponibles.
- Publicar las predicciones mediante el mecanismo existente.
- Mostrar la fecha de generación.
- Identificar el modelo utilizado.

### Acción principal

**[Generar predicciones]**

Una vez generadas:

**[Publicar predicciones]**

### Reglas

- No permitir publicar predicciones inexistentes.
- No publicar automáticamente sin una acción explícita del usuario.
- Validar que el modelo seleccionado esté disponible.
- Reutilizar los mecanismos de inferencia y publicación actuales.
- No sobrescribir resultados existentes sin aplicar las reglas de versionado del proyecto.

### Resultado esperado

**✓ Predicciones generadas correctamente**

Mostrar:

- Modelo utilizado.
- Fecha de generación.
- Estado de publicación.
- Resumen de resultados.

---

# 6. Procesamiento en segundo plano

Todas las operaciones de larga duración deben ejecutarse mediante un mecanismo de tareas en segundo plano del backend.

Aplica a:

- Actualización manual.
- Actualización programada.
- Entrenamiento de modelos.
- Generación de predicciones.

### Requisitos

1. El frontend solicita la operación al backend.
2. El backend registra un trabajo identificable.
3. El sistema ejecuta el trabajo independientemente de la conexión del navegador.
4. El frontend consulta el estado del trabajo mediante polling o eventos.
5. El backend almacena el estado y resultado.
6. Los errores quedan registrados.
7. El usuario puede consultar el historial.

Evitar ejecutar procesos pesados dentro de las solicitudes HTTP.

No utilizar procesos vinculados exclusivamente al ciclo de vida del navegador.

### Estados compartidos

Utilizar una estructura coherente:

- Pending.
- Running.
- Completed.
- Failed.
- Cancelled, únicamente si existe cancelación efectiva.

El sistema debe reflejar el estado real del proceso, no un estado simulado.

Todos los comandos deben ejecutarse desde rutas controladas del backend, sin construir comandos de shell a partir de texto libre introducido por el usuario.

---

# 7. Experiencia de usuario y diseño visual

La nueva sección Config debe sentirse como una evolución natural de Forecast.

### Mantener

- Paleta de colores.
- Tipografía.
- Espaciados.
- Iconografía.
- Componentes.
- Estilos de tarjetas.
- Navegación.
- Comportamiento responsive.

### Mejorar

- Jerarquía visual.
- Claridad de las acciones.
- Indicadores de estado.
- Feedback durante procesos largos.
- Organización del contenido.
- Comprensión de los modelos predictivos.

### Criterios de UX

- Evitar mostrar comandos Python en la interfaz.
- No exponer configuraciones técnicas innecesarias.
- Utilizar lenguaje comprensible.
- Destacar una acción principal por sección.
- Mostrar avisos de confirmación cuando corresponda.
- Ofrecer información técnica ampliada únicamente cuando el usuario la solicite.
- Priorizar una experiencia de escritorio sin descuidar dispositivos móviles.

---

# 8. Arquitectura e integración

Antes de desarrollar:

1. Inspeccionar el frontend actual.
2. Identificar la página Forecast y sus rutas.
3. Revisar los componentes del diseño original.
4. Inspeccionar el backend y sus endpoints.
5. Revisar `src.pipeline.orchestrator`.
6. Revisar `scripts/train_legacy_models.py`.
7. Identificar los modelos existentes y sus configuraciones reales.
8. Revisar los procesos actuales de inferencia y publicación.
9. Determinar el entorno de ejecución y las opciones de programación disponibles.

### Restricciones

- No romper funcionalidades existentes.
- No duplicar pipelines.
- No modificar algoritmos predictivos sin necesidad.
- No sustituir la arquitectura existente sin justificación.
- Integrar las nuevas funcionalidades respetando la organización del proyecto.
- Mantener compatibilidad con los scripts actuales en la medida de lo posible.
- Preservar los mecanismos existentes de almacenamiento y publicación.

---

# 9. Criterios de aceptación

La implementación se considerará completa cuando:

### Config
- La página Forecast haya sido reemplazada por Config.
- La estética original se mantenga.
- Las tres secciones sean accesibles e intuitivas.

### Update Data
- La actualización pueda iniciarse inmediatamente.
- El proceso se ejecute realmente en segundo plano.
- El usuario pueda consultar el resultado.

### Scheduled
- El usuario pueda crear y editar programaciones.
- Las tareas se ejecuten automáticamente en el sistema.
- El proceso no dependa de que el navegador permanezca abierto.
- Exista un registro de ejecuciones.

### Forecast
- El flujo contenga exactamente tres etapas principales.
- El usuario pueda preparar datos.
- Los cuatro modelos estén disponibles según las capacidades reales del proyecto.
- Se puedan seleccionar modelos para entrenamiento.
- Los entrenamientos se realicen en segundo plano.
- Se visualicen resultados de validación existentes.
- Se puedan generar y publicar predicciones utilizando los mecanismos disponibles.

### Calidad
- No existan ejecuciones duplicadas accidentales.
- Los errores se comuniquen claramente.
- Las tareas persistan según la arquitectura seleccionada.
- El diseño sea coherente con la aplicación.
- No se hayan introducido regresiones en funcionalidades existentes.

---

# 10. Metodología de implementación

Implementar en el siguiente orden:

**Fase 1: Análisis del proyecto**
- Comprender la arquitectura.
- Revisar scripts y pipelines.
- Identificar componentes reutilizables.
- Identificar dependencias y limitaciones.

**Fase 2: Diseño**
- Rediseñar la página Forecast como Config.
- Crear navegación entre las tres secciones.
- Incorporar los componentes visuales.

**Fase 3: Backend**
- Integrar actualización manual.
- Implementar gestión de tareas en segundo plano.
- Incorporar programación persistente.
- Integrar entrenamiento selectivo.
- Conectar generación y publicación de predicciones.

**Fase 4: Integración**
- Conectar frontend y backend.
- Implementar seguimiento de estados.
- Incorporar mensajes y notificaciones.

**Fase 5: Validación**
- Ejecutar pruebas de funcionalidad.
- Validar que los procesos se lancen correctamente.
- Comprobar la persistencia de las programaciones.
- Revisar la compatibilidad con el diseño existente.
- Verificar que las funcionalidades anteriores continúen funcionando.

## Instrucción final


**El objetivo es evolucionar la aplicación existente, manteniendo su identidad visual y aprovechando toda su arquitectura actual.**

Priorizar una experiencia de usuario limpia, moderna y extremadamente sencilla basandonos en la existente.

La complejidad de los procesos de datos y Machine Learning debe permanecer en el backend.

El usuario solamente debe comprender tres conceptos:

**Actualizar datos → Entrenar modelos → Generar predicciones.**

Al terminar, entregar un resumen de:
1. Archivos modificados.
2. Funcionalidades implementadas.
3. APIs o servicios añadidos.
4. Cambios realizados en los pipelines.
5. Pruebas ejecutadas y sus resultados.
6. Limitaciones o dependencias pendientes.

Considera que todo debe ser en ingles alguna duda antes de partir?

- L2 Scheduler: «Backend stays running (recommended for servers)». User decisions: «Solo actualizar datos (recomendado)» and «Usar las vistas existentes (recomendado)». Drafts private to Config; native current app result storage only on explicit publication; published history retained. Use visibly labeled Eastern Time as in the NBA pipeline. The current CLI behaviors stay intact.
- L3 Read-only Phase 1 found a serial SQLite job worker, a legacy subset CLI with real metrics, and no current recurrent scheduler or prediction draft store. Current `full` includes prediction writes; Config opts out without redefining the CLI default.

- L4 Canvas: `design/config-module/01-section-tabs.html`, `02-settings-rail.html`, and `03-quick-access.html`. Handoff chosen: `config-module/01-section-tabs.html` (Section tabs); the other two are alternatives. Keep the compatibility `/forecast` route while putting `Config` in the main nav.
- L5 Shell implementation at `1d836e3`: `/config` defaults to Update Data, section query supports deep links, and `/forecast` remains compatible. All 22 focused HTML/HTTP checks passed. Native assess: medium, review not due for the shell. Independent backend work units T2, T3 and T4 started with disjoint edit surfaces; integration T5 follows.
- L6 Readiness, model subset selection, artifact metrics, and existing trainer compatibility passed 53 focused checks. A follow-up wraps readiness as a persisted background operation instead of burdening the HTTP request.
- L7 Backend units committed: `6052239` data updates/scheduling, `18dcc31` isolated drafts/publication, `878b8ae` readiness/metadata. Writer GREEN 48, 24, and 56 respectively. High-risk slices are independently under verification. The native reviewer routing configuration remains unavailable from the earlier session; no new reviewer lineup has started.
- L8 Canvas comments were applied only to the Settings rail alternate: navigation, schedule editor, true-state loader examples, and models/settings/activity preview. Keyboard and responsive checks passed at 390px and 1280px.
- L9 Runtime integration worker hit quota after writing failing HTTP/recurrence tests (RED 8 failed and 37 passed). Parent connected the owned scheduler and guarded endpoints; GREEN 46 passed including real Ridge training, private prediction drafts, publication, and a scheduled update with the browser closed. Legacy job HTTP responses matched the prior code in a differential probe. Slices T2 and T4 independently ran out of verifier quota before producing a verdict.
- L10 Production UI `a6249ce` passed the browser flow using real controls: manual refresh, schedule create/edit/pause/resume/delete, persisted readiness after reload, real Ridge training, private draft, publication, and one backend occurrence after browser shutdown. Data-refresh feeds were stubbed, and no active database was written. Consolidated Config/Forecast suite: 299 passed, five symlink-permission skips. The exact T5 detached worktree is registered for independent verification. Native inspection emitted partial forecast step 1 (`execute`, `fresh_target_ready`); saved reviewer routing is still unavailable.
- L11 Handoff: `config-module/02-settings-rail.html` (Settings rail) is the chosen production direction. Open comment `x5x8es2q`: «en esta parte te pedi que mostremos y seleccionemos que modelo queremos utilizar junto con las configuraciones al respecto y que nos muestre un pequeño log de su avance». Bind supported legacy trainer options and show a compact log from actual jobs.
- L12 Independent T5 review: 54 focused checks passed, but S6 failed source inspection because the private draft rendered fixtures without predicted values. Browser RED reproduced it; `167fd38` displays both teams' win chances on the open draft, while the shared store remains empty until Publish. That commit also exposes the existing Tree/MLP options (validation before queueing, default behavior preserved) and a compact live training log. After both changes, 30 focused tests including Edge passed; `x5x8es2q` is resolved and the Settings rail handoff is marked implemented. Native inspect (partial: step 1, execute, `fresh_target_ready`) was not started because reviewer routing is unavailable. A differential probe on the previous commit confirmed identical stdout, stderr and exit code for legacy model selections without additional settings. The consolidated rerun passed 300 tests, with the same five Windows symbolic-link permission skips. Independent follow-up against exact `167fd38` had 20 passing tests. Edge refused remote debugging in the verifier's scratch environment before any application assertion; the independent command exited 1 (one launch failure). Source review confirmed the private preview and activity rendering, and the independent backend settings tests passed. The parent Edge regression passed. T2 and T4 still have no independent verdict due to quota; native reviewer routing remains unavailable.
