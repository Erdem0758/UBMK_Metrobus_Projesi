import holidays

TR_HOLIDAYS = holidays.country_holidays("TR", years=range(2023, 2028))

HALF_DAYS = {
    "2023-04-20", "2023-06-27", "2023-10-28",
    "2024-04-09", "2024-06-15", "2024-10-28",
    "2025-03-29", "2025-06-05", "2025-10-28",
    "2026-03-19", "2026-05-26", "2026-10-28",
    "2027-03-08", "2027-05-15", "2027-10-28",
}

# Hukumet karariyla ilan edilen resmi idari izin (tam kopru) gunleri
ADMIN_BRIDGE_DAYS = {
    "2024-06-20", "2024-06-21",
}

SCHOOL_HOLIDAY_RANGES = [
    ("2023-06-17", "2023-09-10"),
    ("2023-11-11", "2023-11-19"),
    ("2024-01-20", "2024-02-04"),
    ("2024-04-06", "2024-04-14"),
    ("2024-06-15", "2024-09-08"),
    ("2024-11-09", "2024-11-17"),
    ("2025-01-18", "2025-02-02"),
    ("2025-03-29", "2025-04-06"),
    ("2025-06-21", "2025-09-07"),
    ("2025-11-08", "2025-11-16"),
    ("2026-01-17", "2026-02-01"),
    ("2026-03-14", "2026-03-22"),
    ("2026-06-27", "2026-09-13"),
    ("2026-11-14", "2026-11-22"),
    ("2027-01-23", "2027-02-07"),
    ("2027-03-06", "2027-03-14"),
    ("2027-06-26", "2027-09-12"),
]


def check_off_day(date_obj):
    """(hafta_sonu, resmi_tatil, yarim_gun, kapali_gun, idari_kopru) dondurur."""
    date_str = date_obj.strftime("%Y-%m-%d")
    is_wknd = 1 if date_obj.weekday() >= 5 else 0
    is_half = 1 if date_str in HALF_DAYS else 0
    is_admin = 1 if date_str in ADMIN_BRIDGE_DAYS else 0
    is_pub = 1 if (date_obj in TR_HOLIDAYS and is_half == 0) else 0
    is_off = 1 if (is_wknd or is_pub or is_admin) else 0
    return is_wknd, is_pub, is_half, is_off, is_admin


def check_school_holiday(dt):
    date_str = dt.strftime("%Y-%m-%d")
    for start_d, end_d in SCHOOL_HOLIDAY_RANGES:
        if start_d <= date_str <= end_d:
            return 1
    return 0

def month_window(m):
    return {(m - 2) % 12 + 1, m, m % 12 + 1}


def get_reference(hist, dow, hour, hol_flag, month):
    base = hist[(hist["transition_hour"] == hour) & (hist["is_public_holiday"] == hol_flag)]
    tiers = [
        base[(base["day_of_week"] == dow) & (base["month"].isin(month_window(month)))],
        base[base["day_of_week"] == dow],
        base,
    ]
    for t in tiers:
        if len(t) >= 3:
            return t["number_of_passenger"]
    return base["number_of_passenger"]