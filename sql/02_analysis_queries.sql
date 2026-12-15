-- Source OEE roll-up: planned-time-weighted mean of source daily OEE.
-- Returns NULL if planned-time values are absent or zero.
SELECT
    period,
    SUM(oee_pct * planned_time_seconds)
        / NULLIF(SUM(planned_time_seconds) FILTER (WHERE oee_pct IS NOT NULL), 0)
        AS source_oee_planned_time_weighted
FROM ops_bi.fact_oee_daily
WHERE oee_pct IS NOT NULL
GROUP BY period
ORDER BY period;

-- Production and derived rejects. Rejects are not categorized defect types.
SELECT
    period,
    SUM(total_quantity) AS total_units,
    SUM(good_quantity) AS good_units,
    SUM(total_quantity - good_quantity) AS rejected_units,
    SUM(total_quantity - good_quantity)
        / NULLIF(SUM(total_quantity), 0) AS reject_rate
FROM ops_bi.fact_oee_daily
WHERE total_quantity IS NOT NULL
  AND good_quantity IS NOT NULL
GROUP BY period
ORDER BY period;

-- Downtime Pareto input. This is event data, not a maintenance work-order log.
SELECT
    period,
    COALESCE(NULLIF(stop_reason, ''), '(unclassified)') AS stop_reason,
    COUNT(*) AS event_count,
    SUM(duration_minutes) AS downtime_minutes
FROM ops_bi.fact_downtime_event
GROUP BY period, COALESCE(NULLIF(stop_reason, ''), '(unclassified)')
ORDER BY period, downtime_minutes DESC;

-- Reconciliation check; daily stop totals and event log may use different rules.
SELECT
    o.period,
    o.date,
    o.planned_stops_seconds,
    o.unplanned_stops_seconds,
    SUM(
        CASE WHEN LOWER(TRIM(d.stop_type)) = 'unplanned'
             THEN d.duration_minutes * 60 ELSE 0 END
    ) AS event_unplanned_seconds
FROM ops_bi.fact_oee_daily AS o
LEFT JOIN ops_bi.fact_downtime_event AS d
    ON d.period = o.period AND d.date = o.date
GROUP BY o.period, o.date, o.planned_stops_seconds, o.unplanned_stops_seconds
ORDER BY o.period, o.date;
