use std::time::{SystemTime, UNIX_EPOCH};

pub mod agent;
pub mod doctor;
pub mod jepa;
pub mod os;
pub mod strategy;
pub mod ui;
pub mod voice;

/// Format a [`SystemTime`] as an exact millisecond-precision UTC timestamp `YYYY-MM-DD HH:MM:SS.mmm`
/// using Howard Hinnant's civil-from-days algorithm (zero external dependencies).
pub fn format_log_timestamp(ts: SystemTime) -> String {
    let dur = ts.duration_since(UNIX_EPOCH).unwrap_or_default();
    let total_secs = dur.as_secs();
    let millis = dur.subsec_millis();

    let days = (total_secs / 86_400) as i64;
    let secs_of_day = total_secs % 86_400;
    let hour = secs_of_day / 3_600;
    let min = (secs_of_day % 3_600) / 60;
    let sec = secs_of_day % 60;

    // Civil date from days since 1970-01-01 (Howard Hinnant).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { y + 1 } else { y };

    format!("{year:04}-{month:02}-{day:02} {hour:02}:{min:02}:{sec:02}.{millis:03}")
}

/// Return the current wall-clock timestamp formatted as `YYYY-MM-DD HH:MM:SS.mmm`.
#[inline]
pub fn log_ts() -> String {
    format_log_timestamp(SystemTime::now())
}

#[cfg(test)]
mod log_ts_tests {
    use super::{format_log_timestamp, log_ts};
    use std::time::{Duration, UNIX_EPOCH};

    #[test]
    fn format_log_timestamp_formats_utc_iso_millisecond_precision() {
        assert_eq!(
            format_log_timestamp(UNIX_EPOCH),
            "1970-01-01 00:00:00.000"
        );
        // 2026-12-17 14:52:21.790 UTC = 1_797_519_141s + 790ms
        let ts = UNIX_EPOCH + Duration::from_millis(1_797_519_141_790);
        assert_eq!(format_log_timestamp(ts), "2026-12-17 14:52:21.790");

        // Leap day check: 2024-02-29 23:59:59.042 UTC = 1_709_251_199s + 42ms
        let leap = UNIX_EPOCH + Duration::from_millis(1_709_251_199_042);
        assert_eq!(format_log_timestamp(leap), "2024-02-29 23:59:59.042");

        let now = log_ts();
        assert_eq!(now.len(), 23, "expected YYYY-MM-DD HH:MM:SS.mmm: {now}");
    }
}
