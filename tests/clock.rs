//! Alone in its own process, because it changes the time zone.
// Windows takes the zone from system settings, not `TZ`.
#![cfg(unix)]

#[test]
fn days_follow_the_local_time_zone() {
    // 2026-12-24 16:30 UTC is already the 25th in Tokyo.
    let at = 20_811 * 86_400 + 16 * 3600 + 1800;
    std::env::set_var("TZ", "Asia/Tokyo");
    assert_eq!(bab::sys::local_day(at), 20_812);
}
