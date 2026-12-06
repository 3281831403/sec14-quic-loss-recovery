"""Public smoke tests for QUIC loss recovery."""

from __future__ import annotations

import pytest

from quicloss import (
    STAGES,
    compute_pto,
    detect_lost,
    parse_ack_frame,
    parse_packet_log,
    process_ack,
    render_ranges,
    update_rtt,
    validate_ack,
)

NOW = 1300
PACKETS = (
    "pn=0,sent=1000,size=1200,ae=1,space=app;"
    "pn=1,sent=1010,size=1200,ae=1,space=app;"
    "pn=2,sent=1030,size=1000,ae=1,space=app;"
    "pn=3,sent=1140,size=1200,ae=0,space=app;"
    "pn=4,sent=1160,size=1200,ae=1,space=app;"
    "pn=5,sent=1200,size=1200,ae=1,space=app"
)
ACK = "largest=5;delay=10;ranges=5-4,2-2,0-0"
EMPTY = {"srtt": None, "rttvar": None, "min_rtt": None, "latest_rtt": None}
CONFIG = {"max_ack_delay": 25, "granularity": 1, "backoff": 0, "confirmed": True}


def test_packet_log_and_range_list_are_closed() -> None:
    packets = parse_packet_log(PACKETS)
    assert packets[0] == {
        "pn": 0,
        "sent": 1000,
        "size": 1200,
        "ack_eliciting": True,
        "space": "app",
    }
    assert packets[3]["ack_eliciting"] is False
    ack = parse_ack_frame(ACK)
    assert ack == {"largest": 5, "delay": 10, "ranges": ((5, 4), (2, 2), (0, 0))}
    assert render_ranges(ack["ranges"]) == "5-4,2-2,0-0"
    assert validate_ack(ack, packets)["acked"] == (0, 2, 4, 5)
    mismatch = parse_ack_frame("largest=5;delay=10;ranges=4-4")
    assert validate_ack(mismatch, packets)["reason"] == "largest_mismatch"
    overlap = parse_ack_frame("largest=5;delay=10;ranges=5-5,4-4")
    assert validate_ack(overlap, packets)["reason"] == "ranges_overlap"
    stranger = parse_ack_frame("largest=5;delay=10;ranges=5-5,9-9")
    assert validate_ack(stranger, packets)["reason"] == "unknown_packet"
    for broken in (
        PACKETS.replace("pn=3", "pn=2"),
        PACKETS.replace("space=app", "space=APP"),
        PACKETS.replace("size=1200", "size=0"),
    ):
        with pytest.raises(ValueError):
            parse_packet_log(broken)


def test_smoothed_estimator_folds_the_delay_first() -> None:
    first = update_rtt(EMPTY, 100, 10, 25)
    assert first == {"srtt": 100.0, "rttvar": 50.0, "min_rtt": 100.0, "latest_rtt": 100.0}
    second = update_rtt(first, 370, 10, 25)
    assert second["srtt"] == 132.5
    assert second["rttvar"] == 102.5
    assert second["min_rtt"] == 100.0
    assert second["latest_rtt"] == 370.0
    with pytest.raises(ValueError):
        update_rtt(first, -1, 0, 25)


def test_loss_uses_the_wider_of_the_two_samples() -> None:
    packets = parse_packet_log(PACKETS)
    wide = {"srtt": 132.5, "rttvar": 102.5, "min_rtt": 100.0, "latest_rtt": 370.0}
    boundary = PACKETS.replace("pn=4,sent=1160", "pn=4,sent=800")
    assert detect_lost(parse_packet_log(boundary), (0, 1, 2, 5), 5, 1200, wide) == ()
    quiet = {"srtt": 100.0, "rttvar": 50.0, "min_rtt": 100.0, "latest_rtt": 100.0}
    assert detect_lost(parse_packet_log(boundary), (0, 1, 2, 5), 5, 1200, quiet) == (4,)


def test_probe_timeout_counts_the_ack_delay_and_backoff() -> None:
    state = {"srtt": 100.0, "rttvar": 50.0, "min_rtt": 100.0, "latest_rtt": 100.0}
    assert compute_pto(state, 25, 1, 0) == 325.0
    assert compute_pto(state, 25, 4, 2) == 1300.0
    with pytest.raises(ValueError):
        compute_pto(state, 25, 1, 17)
    accepted = process_ack(PACKETS, ACK, EMPTY, CONFIG, NOW)
    repeat = process_ack(PACKETS, ACK, accepted["next_state"], CONFIG, NOW)
    assert repeat["stage"] == "rtt"
    assert repeat["reason"] == "duplicate_ack"
    assert repeat["next_state"] == accepted["next_state"]


def test_ack_walk_stops_at_its_stage() -> None:
    outcome = process_ack(PACKETS, ACK, EMPTY, CONFIG, NOW)
    assert outcome["state"] == "accepted"
    assert outcome["stage"] == "emit"
    assert outcome["stages"] == list(STAGES)
    assert outcome["acked"] == (0, 2, 4, 5)
    assert outcome["lost"] == (1,)
    assert outcome["pto"] == 325.0
    assert outcome["next_state"] == {
        "srtt": 100.0,
        "rttvar": 50.0,
        "min_rtt": 100.0,
        "latest_rtt": 100.0,
        "largest_acked": 5,
    }
    assert process_ack(PACKETS, ACK, EMPTY, CONFIG, NOW) == outcome
    denied = process_ack(PACKETS, ACK, EMPTY, dict(CONFIG, backoff=17), NOW)
    assert denied["stage"] == "pto"
    assert denied["stages"] == ["parse", "validate", "rtt", "loss", "pto"]
    assert denied["acked"] == ()
    assert denied["lost"] == ()