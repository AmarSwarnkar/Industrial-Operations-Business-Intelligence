CREATE SCHEMA IF NOT EXISTS ops_bi;

CREATE TABLE IF NOT EXISTS ops_bi.fact_oee_daily (
    period TEXT NOT NULL CHECK (period IN ('baseline', 'post')),
    date DATE NOT NULL,
    oee_pct NUMERIC(8, 6),
    availability_pct NUMERIC(8, 6),
    performance_pct NUMERIC(8, 6),
    quality_pct NUMERIC(8, 6),
    good_quantity NUMERIC(14, 3),
    total_quantity NUMERIC(14, 3),
    planned_time_seconds NUMERIC(14, 3),
    planned_stops_seconds NUMERIC(14, 3),
    unplanned_stops_seconds NUMERIC(14, 3),
    good_production_time_seconds NUMERIC(14, 3),
    slow_production_time_seconds NUMERIC(14, 3),
    ideal_production_quantity NUMERIC(14, 3),
    source_file TEXT NOT NULL,
    source_row INTEGER NOT NULL,
    PRIMARY KEY (period, date),
    CHECK (oee_pct IS NULL OR oee_pct BETWEEN 0 AND 1),
    CHECK (availability_pct IS NULL OR availability_pct BETWEEN 0 AND 1),
    CHECK (performance_pct IS NULL OR performance_pct BETWEEN 0 AND 1),
    CHECK (quality_pct IS NULL OR quality_pct BETWEEN 0 AND 1),
    CHECK (good_quantity IS NULL OR total_quantity IS NULL OR good_quantity <= total_quantity)
);

CREATE TABLE IF NOT EXISTS ops_bi.fact_downtime_event (
    event_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    period TEXT NOT NULL CHECK (period IN ('baseline', 'post')),
    date DATE NOT NULL,
    product_code TEXT,
    stop_reason TEXT,
    stop_type TEXT,
    stop_location TEXT,
    duration_minutes NUMERIC(14, 3) NOT NULL CHECK (duration_minutes >= 0),
    start_time TEXT,
    end_time TEXT,
    extra_text TEXT,
    source_file TEXT NOT NULL,
    source_row INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_fact_oee_daily_date
    ON ops_bi.fact_oee_daily (date);

CREATE INDEX IF NOT EXISTS ix_fact_downtime_event_date_period
    ON ops_bi.fact_downtime_event (date, period);
