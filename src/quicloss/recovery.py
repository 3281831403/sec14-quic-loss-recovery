"""QUIC loss recovery over a recorded packet log and one acknowledgement frame.

The log lists the packets a sender has in flight, each with its packet number,
send time, size, whether it is ack eliciting and its packet number space.  The
acknowledgement frame carries the largest acknowledged packet, the peer delay
and a descending list of acknowledged ranges.  Validation closes the range
list, the round trip estimator keeps a smoothed value, a variance, the minimum
sample and the latest sample, loss detection applies both a packet threshold
and a time threshold, and the probe timeout follows the smoothed value with a
backoff.  The walk is parse, validate, rtt, loss, pto and emit; a refusal stops
at its own stage (which is counted among the stages walked), leaves the
caller's counters untouched and publishes nothing.
"""

from __future__ import annotations

import re

ERROR = "invalid acknowledgement frame"
STAGES = ("parse", "validate", "rtt", "loss", "pto", "emit")
PACKET_FIELDS = ("pn", "sent", "size", "ae", "space")
SPACES = ("initial", "handshake", "app")
ACK_FIELDS = ("largest", "delay", "ranges")
DIGITS = re.compile(r"[0-9]+")
MAX_LOG = 8192
MAX_PACKETS = 16
MAX_RANGES = 8
MAX_RANGE_SPAN = 16
PACKET_THRESHOLD = 3
TIME_NUMERATOR = 9
TIME_DENOMINATOR = 8
# Between two neighbouring acknowledged segments at least one unacknowledged
# packet number must lie: the lower segment's high must be at least two below
# the upper segment's low.
RANGE_GAP_DISTANCE = 2


def _text(value, limit):
    try:
        text = str(value).encode("ascii").decode("ascii")
    except UnicodeEncodeError as exc:
        raise ValueError(ERROR) from exc
    if not 1 <= len(text) <= limit:
        raise ValueError(ERROR)
    return text


def _int(value, limit):
    text = _text(value, 12)
    if not DIGITS.fullmatch(text):
        raise ValueError(ERROR)
    if len(text) > 1 and text.startswith("0"):
        raise ValueError(ERROR)
    number = int(text)
    if number > limit:
        raise ValueError(ERROR)
    return number


def _summary(value):
    return dict(value) if isinstance(value, dict) else {}


def parse_packet_log(text):
    """Decode the in flight packets, keeping their send order."""
    body = _text(text, MAX_LOG)
    packets = []
    for chunk in body.split(";"):
        fields = {}
        for part in chunk.split(","):
            name, sep, value = part.partition("=")
            if not sep or name not in PACKET_FIELDS or name in fields or not value:
                raise ValueError(ERROR)
            fields[name] = value
        if len(fields) != len(PACKET_FIELDS):
            raise ValueError(ERROR)
        size = _int(fields["size"], 1500)
        if size < 1:
            raise ValueError(ERROR)
        if fields["ae"] not in ("0", "1"):
            raise ValueError(ERROR)
        if fields["space"] not in SPACES:
            raise ValueError(ERROR)
        packets.append(
            {
                "pn": _int(fields["pn"], 1099511627776),
                "sent": _int(fields["sent"], 1000000000),
                "size": size,
                "ack_eliciting": fields["ae"] == "1",
                "space": fields["space"],
            }
        )
    if not 1 <= len(packets) <= MAX_PACKETS:
        raise ValueError(ERROR)
    numbers = [packet["pn"] for packet in packets]
    if len(set(numbers)) != len(numbers) or numbers != sorted(numbers):
        raise ValueError(ERROR)
    return tuple(packets)


def parse_ack_frame(text):
    """Decode one acknowledgement frame into its largest, delay and ranges."""
    body = _text(text, 512)
    fields = {}
    for chunk in body.split(";"):
        name, sep, value = chunk.partition("=")
        if not sep or name not in ACK_FIELDS or name in fields or not value:
            raise ValueError(ERROR)
        fields[name] = value
    for name in ACK_FIELDS:
        if name not in fields:
            raise ValueError(ERROR)
    ranges = []
    for token in fields["ranges"].split(","):
        high_text, sep, low_text = token.partition("-")
        if not sep:
            raise ValueError(ERROR)
        high = _int(high_text, 1099511627776)
        low = _int(low_text, 1099511627776)
        if low > high:
            raise ValueError(ERROR)
        ranges.append((high, low))
    if not 1 <= len(ranges) <= MAX_RANGES:
        raise ValueError(ERROR)
    return {
        "largest": _int(fields["largest"], 1099511627776),
        "delay": _int(fields["delay"], 1000000),
        "ranges": tuple(ranges),
    }


def render_ranges(ranges):
    """Render acknowledged ranges in their canonical high-low form."""
    return ",".join("%d-%d" % (high, low) for high, low in ranges)


def validate_ack(ack, packets):
    """Close the acknowledged ranges over the packet log.

    The first range's high must equal the frame's largest acknowledged packet,
    ranges are written high-low and strictly descending by high, every span is
    at most sixteen packets, neighbouring segments keep at least one
    unacknowledged packet number between them, and every acknowledged number
    must exist in the packet log.
    """
    result = {"state": "rejected", "reason": "", "acked": ()}
    if not packets:
        result["reason"] = "empty_log"
        return result
    known = {packet["pn"] for packet in packets}
    ranges = ack["ranges"]
    if ack["largest"] != ranges[0][0]:
        result["reason"] = "largest_mismatch"
        return result
    previous = None  # (high, low) of the preceding, higher segment
    acked = []
    for high, low in ranges:
        if high - low + 1 > MAX_RANGE_SPAN:
            result["reason"] = "range_too_wide"
            return result
        for number in range(low, high + 1):
            if number not in known:
                result["reason"] = "unknown_packet"
                return result
            acked.append(number)
        if previous is not None:
            prev_high, prev_low = previous
            # Descending by high: a later segment must sit strictly lower.
            if high >= prev_high:
                result["reason"] = "ranges_overlap"
                return result
            # At least one unacknowledged number between the segments:
            # prev_low - high - 1 >= 1  <=>  prev_low - high >= 2.
            if prev_low - high < RANGE_GAP_DISTANCE:
                result["reason"] = "ranges_overlap"
                return result
        previous = (high, low)
    result.update(state="ok", acked=tuple(sorted(acked)))
    return result


def update_rtt(state, latest_rtt, ack_delay=0, max_ack_delay=25, confirmed=True):
    """Fold one round trip sample into the smoothed estimator.

    The first sample seeds the smoothed value with the sample itself and the
    variance with half of it.  For later samples the variance is updated first
    from the previous smoothed value and the adjusted sample, and only then is
    the smoothed value blended.  The peer delay deduction is capped by the
    configured maximum acknowledgement delay.  ``min_rtt`` tracks the minimum
    of the raw samples and never rises.
    """
    if latest_rtt < 0 or ack_delay < 0:
        raise ValueError(ERROR)
    raw_sample = float(latest_rtt)
    adjusted = raw_sample
    if (
        state.get("min_rtt") is not None
        and confirmed
        and latest_rtt > state["min_rtt"] + ack_delay
    ):
        deduction = min(ack_delay, max_ack_delay)
        adjusted = latest_rtt - deduction

    if state.get("srtt") is None:
        srtt = float(adjusted)
        rttvar = srtt / 2.0
        min_rtt = raw_sample
    else:
        old_srtt = float(state["srtt"])
        old_rttvar = float(state["rttvar"])
        # Variance first, against the OLD smoothed value.
        rttvar = 0.75 * old_rttvar + 0.25 * abs(old_srtt - adjusted)
        # Smoothed value afterwards, blended with the adjusted sample.
        srtt = 0.875 * old_srtt + 0.125 * adjusted
        old_min = state.get("min_rtt")
        min_rtt = raw_sample if old_min is None else min(float(old_min), raw_sample)

    return {
        "srtt": srtt,
        "rttvar": rttvar,
        "min_rtt": min_rtt,
        "latest_rtt": raw_sample,
    }


def detect_lost(packets, acked, largest_acked, largest_sent, state):
    """Mark packets lost by the packet threshold or the time threshold.

    A packet is lost when its packet number is at least three below the largest
    acknowledged number, or when it was sent no later than the largest
    acknowledged packet's send time minus 9/8 of the wider of the smoothed RTT
    and the latest sample.  Each packet is reported at most once, in log order.
    """
    srtt = float(state["srtt"])
    latest = float(state["latest_rtt"])
    time_base = max(srtt, latest)
    loss_delay = float(TIME_NUMERATOR) / float(TIME_DENOMINATOR) * time_base
    time_boundary = float(largest_sent) - loss_delay
    packet_floor = largest_acked - PACKET_THRESHOLD
    acked_set = set(acked)
    lost = []
    for packet in packets:
        number = packet["pn"]
        if number in acked_set or number > largest_acked:
            continue
        if number <= packet_floor:
            lost.append(number)
        elif packet["sent"] <= time_boundary:
            lost.append(number)
    return tuple(lost)


def compute_pto(state, max_ack_delay=25, granularity=1, backoff=0):
    """Derive the probe timeout with the acknowledged delay and a backoff.

    PTO is ``srtt + max(4*rttvar, granularity) + max_ack_delay`` and is doubled
    once per backoff step (backoff exponent in 0..16).
    """
    if not 0 <= backoff <= 16:
        raise ValueError(ERROR)
    base = (
        float(state["srtt"])
        + max(4.0 * float(state["rttvar"]), float(granularity))
        + float(max_ack_delay)
    )
    return base * (2 ** backoff)


def _reject(result, stage, reason):
    result.update(
        state="rejected",
        stage=stage,
        reason=reason,
        # The stage that refused is itself counted as a walked stage.
        stages=list(STAGES[: STAGES.index(stage) + 1]),
        acked=(),
        lost=(),
        pto=0.0,
    )
    return result


def process_ack(packets_text, ack_text, state, config, now):
    """Walk parse, validate, rtt, loss, pto and emit for one acknowledgement.

    The caller's state and config are never mutated; a refusal at any stage
    returns the stages walked so far (including the refusing stage), empty
    counters and a snapshot of the incoming state as ``next_state``.  Repeating
    the same call with the same inputs yields an equal result.
    """
    config = dict(config) if isinstance(config, dict) else {}
    result = {
        "state": "rejected",
        "stage": "parse",
        "reason": "",
        "stages": [],
        "acked": (),
        "lost": (),
        "pto": 0.0,
        "next_state": _summary(state),
    }
    try:
        packets = parse_packet_log(packets_text)
        ack = parse_ack_frame(ack_text)
    except (TypeError, ValueError):
        return _reject(result, "parse", "malformed_frame")

    checked = validate_ack(ack, packets)
    if checked["state"] != "ok":
        return _reject(result, "validate", checked["reason"])

    largest = ack["largest"]
    recorded_largest = state.get("largest_acked", -1) if isinstance(state, dict) else -1
    if recorded_largest is not None and largest <= int(recorded_largest):
        # A frame whose largest number is not above the recorded high-water
        # mark is a duplicate: fold nothing and update no counter.
        return _reject(result, "rtt", "duplicate_ack")

    sent_at = {packet["pn"]: packet["sent"] for packet in packets}[largest]
    latest_rtt = now - sent_at
    if latest_rtt < 0:
        return _reject(result, "rtt", "negative_sample")
    try:
        renewed = update_rtt(
            state,
            latest_rtt,
            ack["delay"],
            int(config.get("max_ack_delay", 25)),
            bool(config.get("confirmed", True)),
        )
    except (TypeError, ValueError):
        return _reject(result, "rtt", "bad_config")

    lost = detect_lost(packets, checked["acked"], largest, sent_at, renewed)
    try:
        pto = compute_pto(
            renewed,
            int(config.get("max_ack_delay", 25)),
            int(config.get("granularity", 1)),
            int(config.get("backoff", 0)),
        )
    except (TypeError, ValueError):
        return _reject(result, "pto", "bad_config")

    result.update(
        state="accepted",
        stage="emit",
        stages=list(STAGES),
        acked=checked["acked"],
        lost=lost,
        pto=pto,
        next_state=dict(renewed, largest_acked=largest),
    )
    return result
