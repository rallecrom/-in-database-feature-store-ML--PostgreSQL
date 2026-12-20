-- Функции feature store. Все операции выполняются внутри СУБД.

-- Безопасное квотирование имени таблицы вида schema.table
CREATE OR REPLACE FUNCTION fs._qual(p_name text) RETURNS text
LANGUAGE sql IMMUTABLE AS $$
    SELECT string_agg(quote_ident(part), '.' ORDER BY ord)
    FROM unnest(parse_ident(p_name)) WITH ORDINALITY AS t(part, ord)
$$;

-- Строка группы признаков по имени (ошибка, если группы нет)
CREATE OR REPLACE FUNCTION fs._group(p_group text) RETURNS fs.feature_group
LANGUAGE plpgsql STABLE AS $$
DECLARE
    g fs.feature_group%ROWTYPE;
BEGIN
    SELECT group_id, group_name, entity_name, version, ttl, description,
           offline_table, online_table, created_at
      INTO g
      FROM fs.feature_group
     WHERE group_name = p_group;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'feature group % not found', p_group;
    END IF;
    RETURN g;
END $$;

-- Регистрация группы признаков и создание таблиц offline / online
-- p_features: {"имя_признака": "тип", ...}
CREATE OR REPLACE FUNCTION fs.register_feature_group(
    p_group       text,
    p_entity      text,
    p_features    jsonb,
    p_ttl         interval DEFAULT NULL,
    p_description text DEFAULT NULL
) RETURNS integer
LANGUAGE plpgsql AS $$
DECLARE
    v_group_id integer;
    v_off      text := 'fs_data.' || p_group || '_offline';
    v_on       text := 'fs_data.' || p_group || '_online';
    v_cols     text := '';
    f          record;
    v_allowed  text[] := ARRAY['integer','bigint','numeric','double precision',
                               'real','text','boolean','smallint'];
BEGIN
    IF jsonb_typeof(p_features) <> 'object' OR p_features = '{}'::jsonb THEN
        RAISE EXCEPTION 'p_features must be a non-empty JSON object';
    END IF;

    INSERT INTO fs.entity(entity_name) VALUES (p_entity) ON CONFLICT DO NOTHING;

    INSERT INTO fs.feature_group(group_name, entity_name, ttl, description,
                                 offline_table, online_table)
    VALUES (p_group, p_entity, p_ttl, p_description, v_off, v_on)
    RETURNING group_id INTO v_group_id;

    FOR f IN SELECT key AS name, value #>> '{}' AS dtype FROM jsonb_each(p_features) LOOP
        IF NOT (f.dtype = ANY (v_allowed)) THEN
            RAISE EXCEPTION 'unsupported type % for feature %', f.dtype, f.name;
        END IF;
        INSERT INTO fs.feature_definition(group_id, feature_name, dtype)
        VALUES (v_group_id, f.name, f.dtype);
        v_cols := v_cols || format(', %I %s', f.name, f.dtype);
    END LOOP;

    -- История значений: ключ (сущность, момент события)
    EXECUTE format(
        'CREATE TABLE %s (entity_id bigint NOT NULL, event_ts timestamptz NOT NULL%s,
                          PRIMARY KEY (entity_id, event_ts))',
        fs._qual(v_off), v_cols);

    -- Последние значения для быстрого чтения
    EXECUTE format(
        'CREATE TABLE %s (entity_id bigint PRIMARY KEY, event_ts timestamptz NOT NULL%s)',
        fs._qual(v_on), v_cols);

    RETURN v_group_id;
END $$;

-- Материализация: перенос последних значений из offline в online
CREATE OR REPLACE FUNCTION fs.materialize_online(p_group text) RETURNS bigint
LANGUAGE plpgsql AS $$
DECLARE
    g         fs.feature_group%ROWTYPE;
    v_cols    text;
    v_set     text;
    v_n       bigint;
    t0        timestamptz := clock_timestamp();
BEGIN
    g := fs._group(p_group);

    SELECT string_agg(quote_ident(feature_name), ', ' ORDER BY feature_id),
           string_agg(format('%1$I = EXCLUDED.%1$I', feature_name), ', ' ORDER BY feature_id)
      INTO v_cols, v_set
      FROM fs.feature_definition WHERE group_id = g.group_id;

    EXECUTE format($q$
        INSERT INTO %1$s AS o (entity_id, event_ts, %2$s)
        SELECT DISTINCT ON (entity_id) entity_id, event_ts, %2$s
        FROM %3$s
        ORDER BY entity_id, event_ts DESC
        ON CONFLICT (entity_id) DO UPDATE
           SET event_ts = EXCLUDED.event_ts, %4$s
         WHERE o.event_ts < EXCLUDED.event_ts
        $q$, fs._qual(g.online_table), v_cols, fs._qual(g.offline_table), v_set);
    GET DIAGNOSTICS v_n = ROW_COUNT;

    INSERT INTO fs.operation_log(group_name, operation, rows_affected, duration_ms)
    VALUES (p_group, 'materialize_online', v_n,
            extract(epoch FROM clock_timestamp() - t0) * 1000);
    RETURN v_n;
END $$;

-- Чтение признаков одной сущности для онлайн-предсказания
CREATE OR REPLACE FUNCTION fs.get_online_features(p_group text, p_entity_id bigint)
RETURNS jsonb
LANGUAGE plpgsql STABLE AS $$
DECLARE
    g fs.feature_group%ROWTYPE;
    r jsonb;
BEGIN
    g := fs._group(p_group);

    EXECUTE format(
        'SELECT to_jsonb(t) FROM %s t
          WHERE entity_id = $1
            AND ($2 IS NULL OR t.event_ts > now() - $2)',
        fs._qual(g.online_table))
    INTO r USING p_entity_id, g.ttl;
    RETURN r;
END $$;

-- Обучающая выборка с point-in-time корректностью.
-- p_labels: таблица с колонками entity_id, event_ts и любыми другими (метка, сумма ...)
-- p_out: имя создаваемой таблицы с результатом
-- p_leaky = true: «наивное» соединение по последнему значению без учёта времени
--           (нужно только для демонстрации утечки данных из будущего)
CREATE OR REPLACE FUNCTION fs.build_training_set(
    p_group    text,
    p_labels   text,
    p_out      text,
    p_features text[] DEFAULT NULL,
    p_leaky    boolean DEFAULT false
) RETURNS bigint
LANGUAGE plpgsql AS $$
DECLARE
    g         fs.feature_group%ROWTYPE;
    v_inner   text;
    v_outer   text;
    v_labels  text;
    v_cond    text;
    v_n       bigint;
    t0        timestamptz := clock_timestamp();
BEGIN
    g := fs._group(p_group);
    IF to_regclass(p_labels) IS NULL THEN
        RAISE EXCEPTION 'labels table % not found', p_labels;
    END IF;

    -- столбцы таблицы меток перечисляются явно
    SELECT string_agg(format('l.%I', a.attname), ', ' ORDER BY a.attnum)
      INTO v_labels
      FROM pg_attribute AS a
     WHERE a.attrelid = to_regclass(p_labels)
       AND a.attnum > 0
       AND NOT a.attisdropped;

    SELECT string_agg(format('o.%I', feature_name), ', ' ORDER BY feature_id),
           string_agg(format('f.%I', feature_name), ', ' ORDER BY feature_id)
      INTO v_inner, v_outer
      FROM fs.feature_definition
     WHERE group_id = g.group_id
       AND (p_features IS NULL OR feature_name = ANY (p_features));
    IF v_inner IS NULL THEN RAISE EXCEPTION 'no features selected'; END IF;

    v_cond := 'o.entity_id = l.entity_id';
    IF NOT p_leaky THEN
        v_cond := v_cond || ' AND o.event_ts <= l.event_ts';
        IF g.ttl IS NOT NULL THEN
            v_cond := v_cond || format(' AND o.event_ts > l.event_ts - %L::interval', g.ttl);
        END IF;
    END IF;

    EXECUTE format($q$
        CREATE TABLE %1$s AS
        SELECT %7$s, %2$s
        FROM %3$s AS l
        LEFT JOIN LATERAL (
            SELECT %4$s
            FROM %5$s AS o
            WHERE %6$s
            ORDER BY o.event_ts DESC
            LIMIT 1
        ) AS f ON true
        $q$,
        fs._qual(p_out), v_outer, fs._qual(p_labels), v_inner,
        fs._qual(g.offline_table), v_cond, v_labels);
    GET DIAGNOSTICS v_n = ROW_COUNT;

    INSERT INTO fs.operation_log(group_name, operation, rows_affected, duration_ms)
    VALUES (p_group,
            CASE WHEN p_leaky THEN 'training_set_leaky' ELSE 'training_set_pit' END,
            v_n, extract(epoch FROM clock_timestamp() - t0) * 1000);
    RETURN v_n;
END $$;

-- Отчёт о качестве данных группы: пропуски и диапазоны
CREATE OR REPLACE FUNCTION fs.data_quality_report(p_group text)
RETURNS TABLE (feature text, total_rows bigint, null_rows bigint,
               null_share numeric, min_value text, max_value text)
LANGUAGE plpgsql AS $$
DECLARE
    g fs.feature_group%ROWTYPE;
    d record;
BEGIN
    g := fs._group(p_group);

    FOR d IN SELECT feature_name, dtype FROM fs.feature_definition
              WHERE group_id = g.group_id ORDER BY feature_id LOOP
        feature := d.feature_name;
        IF d.dtype = 'boolean' OR d.dtype = 'text' THEN
            EXECUTE format('SELECT count(*), count(*) FILTER (WHERE %1$I IS NULL), NULL, NULL FROM %2$s',
                           d.feature_name, fs._qual(g.offline_table))
            INTO total_rows, null_rows, min_value, max_value;
        ELSE
            EXECUTE format('SELECT count(*), count(*) FILTER (WHERE %1$I IS NULL),
                                   min(%1$I)::text, max(%1$I)::text FROM %2$s',
                           d.feature_name, fs._qual(g.offline_table))
            INTO total_rows, null_rows, min_value, max_value;
        END IF;
        null_share := CASE WHEN total_rows = 0 THEN 0
                           ELSE round(null_rows::numeric / total_rows, 4) END;
        RETURN NEXT;
    END LOOP;
END $$;
