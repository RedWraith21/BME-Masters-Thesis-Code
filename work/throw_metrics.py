"""
Metrics of Interest for disc golf drives, computed from OpenCap output: key
frames and distances from the .trc markers; every angle, when the trial's .mot
and scaled .osim are supplied, from the inverse-kinematics skeleton (see
ELBOW FLEXION SOURCE and ANGLE SOURCE).

Reports exactly the metrics on the "Metrics of Interest" sheet. Per-frame
metrics are evaluated at all four key frames (reach back, plant, power pocket,
release); plant-step geometry and timing are single values per trial.
Key frames come from throw_events.py. A trial with no valid plant (NO VALID
PLANT) or without a run-up (STANDSTILL DRIVES) reports only what it can.

Coordinates: meters, Y vertical. All marker signals are low-pass filtered
(zero-phase Butterworth, 12 Hz; see FILTER CUTOFF in throw_events.py) before
use; the inverse-kinematics values are used unfiltered (see ANGLE SOURCE).
Metric definitions and signs: see METRIC DEFINITIONS below.

Conventions shared by every metric (right-handed thrower; a left-hander is
mirrored so the meanings stay the same):
  drive line      horizontal direction of pelvis-center travel from 0.5 s
                  before reach back to the plant (full load), pointing toward
                  the target (see DRIVE LINE METHOD); to the power pocket
                  when there is no valid plant; none for a standstill drive.
  lateral axis    horizontal, perpendicular to the drive line, positive to the
                  left of the drive line when looking toward the target
                  (mirrored for a left-hander). For a right-handed backhand
                  approached side-on, that is the side the chest faces.
  signed angles   in the horizontal plane are positive counter-clockwise when
                  viewed from above.
  heights         measured from the recording's floor level (Y = 0).
                  OpenCap's vertical coordinate can shift by several
                  centimeters within a recording and between recordings, so
                  absolute heights (Wrist Height) carry that uncertainty. No
                  correction is applied: a neutral trial or the opening
                  stance does not match the floor at the moment of the throw,
                  and a body-based reference (e.g. the plant heel) is wrong
                  whenever the thrower does not fully load the foot or never
                  makes heel contact.

Left-handed throwers are supported by mirroring but untested on real data.
"""

from collections import OrderedDict

import numpy as np

from ik_model import Model
from throw_events import (
    STANDSTILL_THRESHOLD,
    elbow_flexion,
    hand_forward_speed,
    load_mot,
    load_trc,
    lowpass,
    max_elbow_flexion,
    min_elbow_flexion,
    plant_full_load,
    release_frame,
    standstill_forward,
    standstill_speed,
    throw_anchor,
)

VERTICAL = 1
UP = np.array([0.0, 1.0, 0.0])
KEY_FRAMES = ("reach back", "plant", "power pocket", "release")


# ----------------------------------------------------------------------
# Vector helpers (arrays of shape (n, 3) or (3,))
# ----------------------------------------------------------------------


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _flat(v):
    """Horizontal unit vector: drop the vertical component, renormalize."""
    w = np.array(v, dtype=float, copy=True)
    w[..., VERTICAL] = 0.0
    return _unit(w)


def horizontal_angle(a, b):
    """Signed angle (deg) from a to b in the horizontal plane, CCW from above."""
    a, b = _flat(a), _flat(b)
    cross = np.cross(a, b)[..., VERTICAL]
    return np.degrees(np.arctan2(cross, np.sum(a * b, axis=-1)))


def elevation(v):
    """Angle (deg) of v above the horizontal plane; negative = pointing down."""
    ratio = v[..., VERTICAL] / np.linalg.norm(v, axis=-1)
    return np.degrees(np.arcsin(np.clip(ratio, -1.0, 1.0)))


# ----------------------------------------------------------------------
# Landmarks and reference lines
# ----------------------------------------------------------------------


def landmarks(markers, fs, side="r", fc=12.0):
    """Filtered landmark trajectories used by every metric."""
    p, q = ("r", "L") if side == "r" else ("L", "r")

    def f(*names):
        return lowpass(sum(markers[n] for n in names) / len(names), fs, fc)

    return {
        "shoulder": f(f"{p}_shoulder_study"),
        "other shoulder": f(f"{q}_shoulder_study"),
        "elbow": f(f"{p}_lelbow_study", f"{p}_melbow_study"),
        "wrist": f(f"{p}_lwrist_study", f"{p}_mwrist_study"),
        "pelvis": f("r.ASIS_study", "L.ASIS_study", "r.PSIS_study", "L.PSIS_study"),
        "pelvis line": f("r.ASIS_study") - f("L.ASIS_study"),
        "right shoulder line": f("r_shoulder_study") - f("L_shoulder_study"),
        "C7": f("C7_study"),
        "plant heel": f(f"{p}_calc_study"),
        "trail heel": f(f"{q}_calc_study"),
    }


# ----------------------------------------------------------------------
# DRIVE LINE METHOD
#
# What it measures: the direction the thrower's body is actually traveling
# during the approach -- the reference axis for every "along the drive line"
# and "perpendicular to the drive line" metric. It is the thrower's own line,
# not the line to the target: the metrics describe mechanics relative to
# where the body is moving, not aim.
#
# Step 1. Window: from 0.5 s before reach back to the plant (full load) --
#         to the power pocket when there is no valid plant (NO VALID PLANT).
# Step 2. Drive line = horizontal direction of the pelvis center's net
#         displacement over that window: pelvis[end] - pelvis[start], with
#         the vertical component removed, normalized.
#   Pelvis center stands in for center of mass, so this approximates the
#   direction of the body's momentum. The window ends at the plant because
#   that is where the approach ends; afterward the pelvis is braking and
#   rotating about the brace leg.
#
# Used by: Shoulder Line to Drive Line Angle, Spine Tilt Along the Drive Line,
#   both Plant Foot Offsets from Pelvis Center, Plant Foot to Drive Line
#   Angle, Wrist to Pelvis Center Offset, Stride Length, Plant Foot Offset
#   From Trail Foot, and (through pull onset) Plant to Pull Timing.
#
# Rejected alternatives:
#   - Line to the target: would measure aim, not mechanics. A thrower who
#     runs slightly off-target but braces correctly along their own path has
#     correct mechanics. Aim error, if needed, belongs in its own metric
#     (angle between this line and the target line).
#   - Hand (wrist) velocity at release: by release the upper body is
#     rotating, so the throwing shoulder, elbow, and wrist all move along
#     curves around the trunk; and the wrist marker's direction is not the
#     disc's launch direction -- the disc sits beyond the wrist, and the model
#     has no wrist joint. Straight throws can show the wrist moving well off
#     the line at release.
#   - Ending the window at release: includes post-plant braking and rotation,
#     which are not part of the approach.
#   - Ending the window at the power pocket: an arm event. For a thrower with
#     a poor pocket, an arm fault would move the reference that every
#     lower-body metric is measured against. (Used only when there is no
#     valid plant to end it at; see NO VALID PLANT.)
#   - Instantaneous pelvis velocity: the pelvis weaves from step to step
#     during the approach (for example through an x-step); the net
#     displacement averages this out.
#
# Known limitations:
#   - The window's start is tied to reach back, an arm event. Anchoring it to
#     the plant instead (e.g. 0.75 s before the plant) would make the line
#     fully independent of the arm.
#   - Treats a curved approach as a single direction.
#   - Because the line moves with the thrower, it cannot detect running
#     off-line or throwing across the body.
#   - Raises if reach back is detected more than 0.5 s after the plant (or
#     the power pocket, with no valid plant), leaving an empty window.
# ----------------------------------------------------------------------


def drive_line(pelvis, start, end):
    """Horizontal unit vector of pelvis-center travel. See DRIVE LINE METHOD above.

    start, end: frame indices of the window (Step 1 is done by the caller,
    analyze_markers). Raises ValueError if the window is empty.
    """
    if start >= end:
        raise ValueError(
            f"Drive-line window is empty (start frame {start} >= end frame {end}): "
            "reach back was detected more than 0.5 s after the window's end (the "
            "plant, or the power pocket with no valid plant)."
        )
    return _flat(pelvis[end] - pelvis[start])  # Step 2


def lateral_axis(drive, side="r"):
    """Horizontal axis perpendicular to the drive line; positive = left of the
    line looking toward the target (right-hander; mirrored for a left-hander)."""
    return np.cross(UP, drive) * (1.0 if side == "r" else -1.0)


def pull_onset_detail(wrist, pelvis, drive, pocket, fs, lookback=1.0, drive_speed=1.0,
                      min_slow=0.05, prominence=0.1, pause_speed=0.6):
    """Start of the pull. Returns (frame, kind); kind is "reversal", "pause", or
    "window start". See PULL ONSET METHOD below.

    Parameters (defaults in brackets):
      lookback     seconds before the power pocket to search          [1.0 s]
      drive_speed  forward hand speed that counts as "driving"         [1.0 m/s]
      min_slow     how long the hand must stay below drive_speed to
                   count as a genuine slow period                      [0.05 s]
      prominence   how much the speed must rise before a dip to count
                   as a pause                                          [0.1 m/s]
      pause_speed  a pause must bring the hand below this speed        [0.6 m/s]
    """
    # ------------------------------------------------------------------
    # PULL ONSET METHOD
    #
    # What it measures: the moment the hand begins its drive toward the power
    # pocket. Found by tracing the drive backward in time to where it began:
    # the hand's last reversal (it had been moving back, relative to the body)
    # or the bottom of its last pause, whichever is reached first.
    #
    # Step 1. Hand speed relative to the body, along the drive line.
    #   v(t) = d/dt [ (wrist midpoint - pelvis center) . drive line ]
    #   Positive = hand moving toward the target relative to the pelvis.
    #   Body-relative, because the whole body travels toward the target during
    #   the approach; measured against the ground, the hand may never reverse.
    #
    # Step 2. Start point: within the `lookback` window before the power
    #   pocket, the end of the last run of frames with v < drive_speed lasting
    #   at least `min_slow` (3 frames at 60 Hz). After it the hand only
    #   accelerates into the pocket. The minimum duration rejects single-frame
    #   marker glitches, which a real hand cannot produce mid-drive.
    #
    # Step 3. Walk backward in time from the start point until the first of:
    #   (a) REVERSAL: v <= 0 (the hand was moving backward). Pull onset is the
    #       frame at the crossing whose speed is closest to zero -- the moment
    #       the hand stopped going back and started forward.
    #   (b) PAUSE: v has risen more than `prominence` above the lowest speed
    #       seen so far, and that lowest speed is below `pause_speed`. Pull
    #       onset is that lowest-speed frame -- the bottom of the pause. A dip
    #       that stays above pause_speed is a slight slowdown while the hand is
    #       already moving, not a pause, and the walk continues past it.
    #   (c) the start of the lookback window: the lowest-speed frame seen is
    #       used and the trial is flagged for video review.
    #
    # Why no fixed window: taking the slowest frame in a fixed window before
    # the start point fails when the hand reverses straight into the drive
    # with no pause -- speed then rises through the whole window, its first
    # frame is always the "slowest", and the result is set by the window
    # length rather than the motion. Tracing back to the reversal or pause
    # follows the motion however far back it began.
    #
    # Why pause_speed: without it, a slight slowdown while the hand is already
    # moving can pass the prominence test at some filter cutoffs and not
    # others, switching the result between that slowdown and the earlier
    # reversal.
    #
    # Reach back never comes after pull onset: see REACH BACK CAP.
    #
    # Rejected alternatives:
    #   - Slowest frame in a fixed window: see above.
    #   - Deepest reach back (minimum wrist position): the hand can hold near
    #     its deepest point for a long time, so the minimum is ill-conditioned
    #     and shifts with small changes to the drive line.
    #   - Peak hand acceleration: double differentiation is noise-sensitive,
    #     and heavy filtering can smooth a brief pre-plant acceleration below
    #     a later one.
    #   - Shoulders starting to unwind: a different event -- the trunk can
    #     begin rotating well before the hand drives -- and the shoulder turn
    #     often plateaus, leaving no sharp onset.
    # ------------------------------------------------------------------

    # Step 1
    velocity = np.gradient((wrist - pelvis) @ drive, 1.0 / fs)

    # Step 2
    lo = max(0, pocket - round(lookback * fs))
    need = max(1, round(min_slow * fs))
    start, run = None, 0
    for i in range(lo, pocket + 1):
        run = run + 1 if velocity[i] < drive_speed else 0
        if run >= need:
            start = i  # keeps advancing to the end of each qualifying run
    if start is None:
        raise ValueError(
            f"Hand never stays below {drive_speed} m/s for {min_slow} s in the "
            f"{lookback} s before the power pocket; pull onset is undefined."
        )

    # Step 3
    lowest = start
    for i in range(start, lo - 1, -1):
        if velocity[i] <= 0:                                          # (a)
            nearer = i == start or abs(velocity[i]) <= abs(velocity[i + 1])
            return (i if nearer else i + 1), "reversal"
        if velocity[i] < velocity[lowest]:
            lowest = i
        if velocity[i] - velocity[lowest] > prominence:               # (b)
            if velocity[lowest] < pause_speed:
                return lowest, "pause"
            lowest = i  # a slowdown while moving, not a pause: keep going
    return lowest, "window start"                                     # (c)


def pull_onset(wrist, pelvis, drive, pocket, fs, **params):
    """Pull onset frame. See PULL ONSET METHOD in pull_onset_detail()."""
    return pull_onset_detail(wrist, pelvis, drive, pocket, fs, **params)[0]


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------


# ----------------------------------------------------------------------
# METRIC DEFINITIONS (right-handed thrower; a left-hander is mirrored)
#
# "Shoulder line" points from the non-throwing to the throwing shoulder;
# "upper arm" from the shoulder to the elbow; "forearm" from the elbow to the
# wrist; "spine" from the pelvis center to C7; "pelvis line" from the left to
# the right front of the pelvis (ASIS). Horizontal angles are signed
# counter-clockwise viewed from above; elevations are angles above the
# horizontal plane (negative = below).
#
# Angles are measured on the inverse-kinematics skeleton when the .mot and
# scaled .osim are supplied (see ANGLE SOURCE): shoulder, elbow and wrist are
# the model's joint centers, the pelvis points and C7 the model's markers on
# its rigid pelvis and torso, the plant heel the model's heel (calcaneus)
# marker. Distances (m) and timings (ms) always use the filtered .trc markers:
# shoulder = acromion marker, elbow and wrist = midpoints of the two markers
# across each joint, pelvis center = mean of the four pelvis markers, plant
# heel = heel marker. The drive line and lateral axis come from the markers in
# both cases (see DRIVE LINE METHOD).
#
# Per frame (evaluated at every key frame):
#   X-Factor                      horizontal angle from the pelvis line
#                                 (left to right ASIS) to the shoulder line
#                                 (left to right shoulder); positive = more
#                                 coil (shoulders turned further than the
#                                 pelvis).
#   Elbow Flexion                 0 = straight arm (see ELBOW FLEXION SOURCE).
#   Elbow-Shoulder Line ... Side View
#                                 elevation of the upper arm; 0 = elbow level
#                                 with the shoulder, negative = elbow below it.
#   Elbow-Shoulder Line ... Top-Down
#                                 angle at the throwing shoulder, in the
#                                 horizontal plane, from straight in front of
#                                 the chest (perpendicular to the shoulder
#                                 line, on the chest side) to the upper arm;
#                                 -180 to +180 deg. 0 = elbow straight in
#                                 front; negative = elbow swung toward the
#                                 other (trail) shoulder, across the chest,
#                                 -90 = pointing at it; positive = elbow swung
#                                 away from it, +90 = in line with the
#                                 shoulders, above +90 = behind the shoulder
#                                 line. The scale wraps (+180 = -180) at the
#                                 elbow pointing straight behind the back. At
#                                 reach back, power pocket and release the
#                                 upper arm points into the front half of the
#                                 body or out to the side, so placing the wrap
#                                 behind keeps those values well clear of it;
#                                 the arm reaches the wrap only when it swings
#                                 round behind the body after release or hangs
#                                 down. Hanging also makes any value poorly
#                                 defined: the closer the upper arm is to
#                                 vertical, the shorter its top-down
#                                 projection, so a small sideways shift of the
#                                 elbow turns the angle widely (about 4 deg per
#                                 cm with the upper arm 60 deg below
#                                 horizontal, about 21 deg per cm at 85 deg,
#                                 for a 30 cm upper arm); read it alongside the
#                                 Side View angle.
#   Forearm Vertical Angle        elevation of the forearm; negative = wrist
#                                 below the elbow.
#   Shoulder Line to Drive Line   horizontal angle from the drive line to the
#                                 shoulder line; 0 = throwing shoulder pointing
#                                 at the target, increasing as the shoulders
#                                 rotate counter-clockwise viewed from above
#                                 (turning the back toward the target, into
#                                 the reach back); 90 = shoulder line
#                                 perpendicular to the drive line.
#   Wrist Height                  vertical position of the wrist midpoint
#                                 (see "heights" in the module docstring).
#   Spine Tilt ... Along the Drive Line
#                                 tilt of the spine from vertical, in the
#                                 vertical plane containing the drive line;
#                                 positive = leaning toward the target.
#   Plant Foot Offset from Pelvis Center (along / perpendicular)
#                                 plant heel at the plant frame minus the
#                                 pelvis center, on the drive line / lateral
#                                 axis; positive = heel ahead of / left of the
#                                 pelvis. The heel is fixed at its plant
#                                 position, so before the plant these describe
#                                 where the foot will land.
#   Plant Foot to Drive Line Angle
#                                 direction from the pelvis center to that
#                                 heel position, relative to the drive line;
#                                 0 = straight ahead, positive = to the left.
#                                 Ill-conditioned when the pelvis is nearly
#                                 over the heel (both offsets near zero), so
#                                 meaningful mainly at the plant. Measured on
#                                 the skeleton's heel and pelvis (see ANGLE
#                                 SOURCE), so it need not equal the angle of
#                                 the two marker-based offsets above.
#   Wrist to Pelvis Center Offset Perpendicular
#                                 wrist midpoint minus pelvis center on the
#                                 lateral axis; positive = wrist left of the
#                                 pelvis.
#
# Plant step (one value per trial, at the plant frame):
#   Stride Length                 plant heel minus trail heel along the drive
#                                 line; positive = plant heel ahead.
#   Offset From Trail Foot        the same, on the lateral axis; positive =
#                                 plant heel left of the trail heel.
#   Plant to Pull Timing          pull onset time minus plant time (ms);
#                                 negative = the hand began its drive before
#                                 full load onto the plant foot.
# ----------------------------------------------------------------------


def per_frame_metrics(L, drive, lateral, plant, side="r", ik=None):
    """Every per-frame metric as a full time series, keyed by sheet name.
    See METRIC DEFINITIONS above. L: marker landmarks (see landmarks()).
    ik: the same landmarks on the inverse-kinematics skeleton (see
    ik_landmarks()); if given, every angle is measured on it and only the
    distances use L. Elbow Flexion is filled in by analyze_markers()."""
    sign = 1.0 if side == "r" else -1.0
    A = L if ik is None else ik                          # landmarks for the angles

    def heel_from_pelvis(P):
        # Plant heel is taken where it is at the plant, so after the plant these
        # read as "where the pelvis is relative to the brace foot".
        return P["plant heel"][plant] - P["pelvis"]

    shoulder_line = A["shoulder"] - A["other shoulder"]  # toward throwing shoulder
    upper_arm = A["elbow"] - A["shoulder"]
    spine = A["C7"] - A["pelvis"]
    heel_angle = heel_from_pelvis(A)
    heel = heel_from_pelvis(L)

    return OrderedDict([
        ("X-Factor (deg)",
         sign * horizontal_angle(A["pelvis line"], A["right shoulder line"])),
        ("Elbow Flexion (deg)", None),  # filled in analyze_markers() (.mot or markers)
        ("Elbow-Shoulder Line to Shoulder Line Side View Angle (deg)",
         elevation(upper_arm)),
        ("Elbow-Shoulder Line to Shoulder Line Top-Down Angle (deg)",
         np.mod(270.0 - sign * horizontal_angle(shoulder_line, upper_arm), 360.0) - 180.0),
        ("Forearm Vertical Angle (deg)", elevation(A["wrist"] - A["elbow"])),
        ("Shoulder Line to Drive Line Angle (deg)",
         sign * horizontal_angle(np.broadcast_to(drive, shoulder_line.shape),
                                 shoulder_line)),
        ("Wrist Height (m)", L["wrist"][:, VERTICAL]),
        ("Spine Tilt from Vertical Along the Drive Line (deg)",
         np.degrees(np.arctan2(spine @ drive, spine @ UP))),
        ("Plant Foot Offset from Pelvis Center Along the Drive Line (m)", heel @ drive),
        ("Plant Foot Offset from Pelvis Center Perpendicular to the Drive Line (m)",
         heel @ lateral),
        ("Plant Foot to Drive Line Angle (deg)",
         np.degrees(np.arctan2(heel_angle @ lateral, heel_angle @ drive))),
        ("Wrist to Pelvis Center Offset Perpendicular to the Drive Line (m)",
         (L["wrist"] - L["pelvis"]) @ lateral),
    ])


def plant_step_metrics(L, drive, lateral, plant, pull, time):
    """Single-valued plant-step metrics. `time` is the recording's time column."""
    feet = L["plant heel"][plant] - L["trail heel"][plant]
    return OrderedDict([
        ("Plant Foot Stride Length (m)", float(feet @ drive)),
        ("Plant Foot Offset From Trail Foot Perpendicular to the Drive Line (m)",
         float(feet @ lateral)),
        ("Plant to Pull Timing (ms)", float(time[pull] - time[plant]) * 1000.0),
    ])


# ----------------------------------------------------------------------
# ELBOW FLEXION SOURCE
#
# What it reports: when a .mot is supplied, OpenCap's inverse kinematics
# elbow angle (elbow_flex_r, unfiltered) is used to REPORT Elbow Flexion and
# to DETECT reach back (the elbow rule and the bent-arm fallback's bend
# test). Every other key frame -- anchor, power pocket, plant, release -- is
# detected from the .trc. Without a .mot, reach back falls back to the
# marker angle.
#
# Why the .mot for the reported value: elbow flexion is a true joint angle on
# the anatomical scale (0 deg = straight arm) and is compared with published
# values. The 3-point marker angle reads high as the arm straightens -- the
# shoulder marker sits on the acromion, off the humeral axis, and the elbow
# carries a slight natural carrying angle -- and the discrepancy is not a
# fixed offset (it changes with arm posture, and can reverse sign after
# release), so the marker angle cannot simply be corrected.
#
# Why reach back is detected on the .mot: the marker angle is built on the
# shoulder marker, which moves relative to the torso (see SHOULDER WIDTH QA)
# and shifts the apparent elbow angle. OpenCap's model has a rigid torso and
# no shoulder-blade joint, so its elbow angle is unaffected.
#
# Why the other key frames stay on markers:
#   - Power pocket: .mot solver spikes can exceed the true pocket inside its
#     search window (see POWER POCKET METHOD).
#   - Anchor, release and plant: not elbow-based (the anchor and release use
#     the hand's forward speed; the plant uses the foot markers).
#
# Why the .mot is used UNFILTERED (for detection and reporting): filtering
# would smear solver artifacts into neighboring frames and ring around the
# model's 0 deg limit, pulling values below it and moving detections onto
# it. The filter is used only as a detector (QA below).
#
# QA (stored per trial):
#   - "at joint limit": the value is <= 0.05 deg, i.e. the model's floor. The
#     arm is at least this straight; it may be straighter.
#   - "unstable": the unfiltered value differs from a 12 Hz-filtered copy by
#     more than 5 deg at that frame -- likely a solver artifact.
#
# Requirements: the .mot must share the .trc's frame count and timestamps
# (checked).
#
# Known limitations:
#   - OpenCap's published validation covers the pelvis, lumbar and leg
#     angles; the arm angles are not part of it.
#   - Floor effect: anything straighter than 0 deg reads 0 deg.
# ----------------------------------------------------------------------


def elbow_flexion_from_mot(coordinates, n_frames, side="r"):
    """Unfiltered elbow_flex_r / elbow_flex_l from a .mot, checked against the
    trial length. (OpenSim coordinate names are lowercase, unlike the "L_"
    marker prefixes.)"""
    values = np.asarray(coordinates[f"elbow_flex_{'r' if side == 'r' else 'l'}"],
                        dtype=float)
    if len(values) != n_frames:
        raise ValueError(f".mot has {len(values)} frames but the .trc has {n_frames}.")
    return values


# ----------------------------------------------------------------------
# ANGLE SOURCE
#
# What it reports: when a trial's .mot and its session's scaled .osim are
# supplied, every angle is measured on OpenCap's inverse-kinematics skeleton --
# the model shown in the OpenCap viewer -- instead of on the markers: X-Factor,
# both Elbow-Shoulder Line angles, Forearm Vertical Angle, Shoulder Line to
# Drive Line Angle, Spine Tilt, Plant Foot to Drive Line Angle (Elbow Flexion
# is the model's elbow coordinate itself; see ELBOW FLEXION SOURCE).
# Distances, heights, timings, the drive line and every key frame keep the
# markers.
#
# Method: forward kinematics of the scaled model from the .mot (ik_model.py)
# gives, at every frame, the landmarks the angle definitions use (see METRIC
# DEFINITIONS):
#   shoulder, other shoulder   shoulder joint centers (acromial joints)
#   elbow                      elbow joint center
#   wrist                      wrist joint center (radius-hand joint)
#   pelvis center, pelvis line the model's four pelvis markers (ASIS, PSIS):
#                              their mean; right minus left ASIS
#   shoulder line              right minus left shoulder joint center
#   C7                         the model's C7 marker
#   plant heel, trail heel     the model's heel (calcaneus) markers
# The model's markers are fixed to its bones, so these points keep the
# skeleton's fixed segment lengths and move only as its joints turn.
#
# Why the skeleton and not the markers:
#   - One definition for every angle: all come from the same fitted skeleton,
#     whose joint centers lie inside the body, rather than from surface
#     points. The marker shoulder is the acromion marker, which sits on top
#     of the shoulder and moves with the shoulder blade (see SHOULDER WIDTH
#     QA); with the arm pointing down, a few centimeters there turn the
#     Top-Down angle by tens of degrees.
#   - OpenCap's published validation (Uhlrich et al. 2023, PLOS Comput Biol
#     19:e1011462; 4.5 deg mean absolute error against marker-based motion
#     capture) is of these inverse-kinematics angles.
#   - The values match the skeleton seen in the OpenCap viewer.
#   - Against joint centers marked by hand on both calibrated videos (Throwers 9
#     and 12, 33 drives, reach back, power pocket, release), the skeleton was closer
#     for Elbow Flexion, Side View and X-Factor, within 2 deg of the markers
#     for Forearm Vertical, Spine Tilt and Plant Foot to Drive Line, and the
#     video could not decide Top-Down or Shoulder Line to Drive Line.
#
# Why unfiltered: as for Elbow Flexion, the values are used as the solver
# produced them, which is what the viewer shows; the solver already smooths
# the skeleton's motion through its fixed segment lengths and joint limits.
#
# Check: the model's markers lie a median of about 3 cm from the .trc markers
# they were fitted to (QA line "IK model fit"); a much larger value means the
# .osim does not belong to the session of the .mot.
#
# Known limitations:
#   - The model's torso is rigid with no shoulder-blade joint, so the shoulder
#     line follows the trunk, not shoulder-blade motion.
#   - OpenCap's published validation covers the pelvis, lumbar and leg
#     angles; the arm angles are not part of it.
#   - Without a .mot and .osim, every angle falls back to the markers (QA
#     line "angle source"); Elbow Flexion needs only the .mot.
# ----------------------------------------------------------------------

def ik_landmarks(model, coordinates, n_frames, side="r"):
    """Angle landmarks per frame on the inverse-kinematics skeleton, keyed like
    landmarks(). model: ik_model.Model. See ANGLE SOURCE."""
    bodies, centers = model.pose(coordinates)
    if len(centers["ground_pelvis"]) != n_frames:
        raise ValueError(f".mot has {len(centers['ground_pelvis'])} frames but the .trc "
                         f"has {n_frames}.")
    p, q = ("r", "l") if side == "r" else ("l", "r")
    m, k = ("r", "L") if side == "r" else ("L", "r")

    def marker(name):
        return model.marker(bodies, name)

    return {
        "shoulder": centers[f"acromial_{p}"],
        "other shoulder": centers[f"acromial_{q}"],
        "elbow": centers[f"elbow_{p}"],
        "wrist": centers[f"radius_hand_{p}"],
        "pelvis": sum(marker(n) for n in ("r.ASIS_study", "L.ASIS_study",
                                          "r.PSIS_study", "L.PSIS_study")) / 4,
        "pelvis line": marker("r.ASIS_study") - marker("L.ASIS_study"),
        "right shoulder line": centers["acromial_r"] - centers["acromial_l"],
        "C7": marker("C7_study"),
        "plant heel": marker(f"{m}_calc_study"),
        "trail heel": marker(f"{k}_calc_study"),
    }, bodies


def model_fit_check(model, bodies, markers, frames):
    """Median and 90th percentile distance (mm) between the skeleton's markers
    and the raw .trc markers at the key frames (see ANGLE SOURCE, Check)."""
    names = [n for n in model.markers if n in markers]
    idx = list(frames.values())
    d = np.concatenate([np.linalg.norm(model.marker(bodies, n)[idx] - markers[n][idx],
                                       axis=1) for n in names]) * 1000
    return f"median {np.median(d):.0f}, 90th percentile {np.percentile(d, 90):.0f}"


def elbow_flexion_checks(values, frames, fs, fc=12.0, limit=0.05, unstable=5.0):
    """QA text for the .mot elbow flexion at each key frame (see ELBOW FLEXION SOURCE)."""
    smooth = lowpass(values, fs, fc)
    notes = []
    for name, frame in frames.items():
        if values[frame] <= limit:
            notes.append(f"{name}: at joint limit")
        if abs(values[frame] - smooth[frame]) > unstable:
            notes.append(f"{name}: unstable ({values[frame]:.1f} vs {smooth[frame]:.1f} smoothed)")
    return "; ".join(notes) or "ok"


# ----------------------------------------------------------------------
# SHOULDER WIDTH QA
#
# What it reports: how much the distance between the two shoulder markers
# changes from reach back to release (for a trial without a release, to the
# end of the swing), in mm (range, then min-max), plus its value at each key
# frame.
#
# Why: the shoulder markers move relative to the torso during the throw --
# real shoulder-blade motion, marker drift, or both. Four metrics are built
# directly on the shoulder markers and have no .mot equivalent, so they carry
# that movement: X-Factor, Shoulder Line to Drive Line Angle, and both
# Elbow-Shoulder Line angles. The power pocket is always detected on the
# marker angle, so it carries it too; without a .mot, so do Elbow Flexion and
# the reach back detection.
#
# How to read it: compare trials. There is no validated threshold; a trial
# whose range is well above the others deserves a look at video before its
# shoulder-based metrics are trusted.
# ----------------------------------------------------------------------


# ----------------------------------------------------------------------
# SEARCH WINDOW EDGE QA
#
# What it reports: any key-frame search that returned the very first or last
# frame of its window. A result on the edge usually means the real event lies
# outside the window, so the detector returned the nearest thing inside it --
# for example a follow-through bend at the far edge of the power pocket's
# window.
#
# Windows checked: power pocket (0.3 s before the anchor to 0.03 s after it),
# reach back (1.0 s before the pocket; start edge), final stride peak for the
# plant (1.0 s before the pocket; start edge), release (0.3 s after the
# anchor; end edge -- the hand never stopped moving forward). Pull onset
# reports its own edge case in "pull onset type". Edges clipped by the start
# or end of the recording are included -- the event may have been cut off.
# ----------------------------------------------------------------------


def window_edge_check(anchor, pocket, reach, release, stride_peak, fs, n_frames,
                      pocket_window=0.30, pocket_after=1 / 30, lookback=1.0,
                      release_window=0.30):
    """Events found on the edge of their search window (see SEARCH WINDOW EDGE QA)."""
    before = max(0, pocket - round(lookback * fs))
    edges = {
        "power pocket": (max(0, anchor - round(pocket_window * fs)),
                         min(n_frames - 1, anchor + round(pocket_after * fs)), pocket),
        "reach back": (before, None, reach),
        "stride peak (plant)": (before, None, stride_peak),
        "release": (None, min(n_frames - 1, anchor + round(release_window * fs)), release),
    }
    hits = [name for name, (lo, hi, f) in edges.items()
            if f is not None and f in (lo, hi)]
    return "REVIEW VIDEO: " + ", ".join(hits) if hits else "ok"


# ----------------------------------------------------------------------
# PLANT FOOT QA
#
# What it reports: whether the trail foot is ahead of the plant foot along
# the drive line at release. In a backhand drive the final stride carries
# the plant foot (the throwing-side foot) past the trail foot, and the
# thrower releases over the braced plant foot, so the plant heel leads at
# release. A trail foot in front at release means the thrower released
# braced on the other foot -- a reverse plant, or a release made before the
# plant foot came down -- and the trial needs a look at video. Release is
# the moment checked because that is when the brace matters; checking at the
# detected plant misses a thrower who steps through onto the trail foot
# before release, since the plant foot leads at its own landing either way.
# The metrics are still reported: bracing on the other foot is a form
# finding, and the plant definition is not switched to the other foot.
# ----------------------------------------------------------------------


def plant_foot_check(lead):
    """QA text for the plant foot (see PLANT FOOT QA). `lead`: plant heel minus
    trail heel along the drive line at release (m)."""
    if lead >= 0:
        return "ok"
    return ("REVIEW VIDEO: the trail foot is ahead of the plant foot at release "
            "(released braced on the other foot)")


def shoulder_width_check(L, frames, shown=None):
    """Shoulder-marker separation from reach back to release (see SHOULDER WIDTH QA).
    shown: key frames to list (default: all of `frames`)."""
    width = 1000 * np.linalg.norm(L["shoulder"] - L["other shoulder"], axis=1)
    span = width[frames["reach back"]:frames["release"] + 1]
    at = ", ".join(f"{k} {width[f]:.0f}" for k, f in (shown or frames).items())
    return (f"range {span.max() - span.min():.0f} "
            f"({span.min():.0f}-{span.max():.0f}); at key frames: {at}")


# ----------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------


# ----------------------------------------------------------------------
# REACH BACK CAP
#
# Reach back is the end of the arm's movement back; pull onset is the hand
# starting forward. Reach back therefore never comes after pull onset.
#
# The elbow rule (REACH BACK METHOD in throw_events.py) can land after pull
# onset when the hand reverses while the elbow is still straightening -- the
# arm has not settled at full extension before the pull begins. The arm's
# backward movement ends where the hand reverses, so reach back is then set
# to the pull onset frame. QA reports which case applied.
#
# Pull onset is measured along the drive line, whose window starts 0.5 s
# before reach back, so moving reach back can move pull onset. The two are
# therefore recomputed, together with the BENT-ARM REACH BACK FALLBACK, until
# reach back stops moving (at most five passes; in practice one or two).
# Reach back is then never later than the final pull onset.
# ----------------------------------------------------------------------


# ----------------------------------------------------------------------
# BENT-ARM REACH BACK FALLBACK
#
# What it handles: an elbow rule result that comes before the hand has
# finished moving back. The elbow rule (REACH BACK METHOD in throw_events.py)
# takes reach back as the start of the arm's least-bent hold, which assumes
# the arm straightens as the hand comes back. Two cases break that:
#   - The arm folds instead of extending. A thrower who brings the disc back
#     with the elbow bending -- a short reach back that stops near the chest
#     or the opposite shoulder -- has the least-bent arm at the START of the
#     backswing.
#   - The arm is already extended before the backswing. An arm that is
#     straight in front of the body (left over from the run-up or a preceding
#     movement) can be the least-bent moment in the window even though the
#     hand has not yet started back.
# In both, the elbow rule returns that early moment, or the start of its
# search window, long before the hand stops moving back.
#
# Rule: reach back is the frame where the hand is farthest back (wrist
# relative to the pelvis center, along the drive line), searched from the
# start of the elbow rule's window to pull onset, when any of these holds:
#   (a) the elbow rule's result is the first frame of the recording -- the
#       recording starts inside the backswing, so the least-bent moment it
#       finds is wherever the recording happens to begin;
#   (b) the elbow bends more than `bend` (20 deg) between the elbow rule's
#       result and the hand's farthest-back point -- the arm folded while the
#       hand was still moving back;
#   (c) the hand is not behind the pelvis center along the drive line at the
#       elbow rule's result -- the reach back takes the disc behind the body,
#       so a hand level with or ahead of the pelvis has not reached back yet.
# Otherwise the elbow rule stands.
#
# Why the hand's farthest-back point: reach back is the end of the arm's
# movement back. With no extended hold to mark it, the end of that movement
# is where the hand stops going back. It lies at or before pull onset by
# construction, so the REACH BACK CAP is satisfied.
#
# Why 20 deg in (b): an arm that reaches back extended holds a nearly
# constant elbow angle as the hand finishes moving back (the elbow rule's
# hold tolerance is 3 deg). A bend several times that while the hand is
# still going back is the arm folding, not noise around an extended hold.
#
# Why the pelvis center in (c): it is the body's own reference for "behind",
# the same origin the farthest-back search measures from, and it needs no
# tuned margin. A hand that has reached back is behind it; a hand level with
# it is at most at the start of the backswing. (b) alone misses this case
# when the arm bends only moderately (less than 20 deg) on the way back.
#
# Why not use the farthest-back hand for every thrower: when the arm does
# extend, the hand can drift at or near its deepest point for a long time,
# so its minimum is ill-conditioned (see PULL ONSET METHOD, rejected
# alternatives), while the start of the extended hold is sharp.
#
# A thrower whose hand reverses with no pause gets the same frame for reach
# back and pull onset under this rule: the end of the movement back and the
# start of the movement forward coincide. QA ("reach back source") reports
# which rule applied.
# ----------------------------------------------------------------------


def hand_farthest_back(wrist, pelvis, drive, lo, hi):
    """Frame in [lo, hi] where the wrist is farthest back from the pelvis center
    along the drive line (see BENT-ARM REACH BACK FALLBACK)."""
    lo = min(lo, hi)
    along = (wrist[lo:hi + 1] - pelvis[lo:hi + 1]) @ drive
    return lo + int(np.argmin(along))


def bent_arm_reach_back(flex, along, elbow_reach, back, bend=20.0):
    """True if the bent-arm fallback applies (see BENT-ARM REACH BACK FALLBACK).

    along: wrist minus pelvis center along the drive line, per frame (m;
    negative = hand behind the pelvis).
    """
    return (elbow_reach == 0                                  # (a)
            or flex[back] - flex[elbow_reach] > bend          # (b)
            or along[elbow_reach] >= 0)                       # (c)


# ----------------------------------------------------------------------
# NO VALID PLANT
#
# The plant is the brace the thrower releases over. When the plant foot's
# final landing comes after release (PLANT METHOD, Step 4, in
# throw_events.py), the disc left the hand before any brace on that foot
# existed, so the trial has no valid plant. It is reported as "No valid
# plant" rather than at the later landing:
#   - the plant column's time reads "No valid plant" and its metrics are
#     empty;
#   - metrics defined by the plant heel's position at the plant (both Plant
#     Foot Offsets from Pelvis Center, Plant Foot to Drive Line Angle) are
#     empty at every key frame, and so are the plant-step metrics (Stride
#     Length, Plant Foot Offset From Trail Foot, Plant to Pull Timing);
#   - the drive line ends at the power pocket instead of the plant. The
#     drive line ends at the plant to capture the approach before the brace
#     turns the body; with no brace before release, the power pocket is the
#     nearest event to where the plant normally falls, and it still precedes
#     the rotation into release.
# The QA line "plant check" gives the time of the landing after release,
# and "plant foot check" still reports which foot led at release. A trial
# without a release (flagged from video) is not affected: its plant search is
# not bounded by release.
# ----------------------------------------------------------------------

NO_VALID_PLANT = "No valid plant"

PLANT_HEEL_METRICS = (
    "Plant Foot Offset from Pelvis Center Along the Drive Line (m)",
    "Plant Foot Offset from Pelvis Center Perpendicular to the Drive Line (m)",
    "Plant Foot to Drive Line Angle (deg)",
)


# ----------------------------------------------------------------------
# STANDSTILL DRIVES
#
# A drive thrown without a run-up (STANDSTILL METHOD in throw_events.py) has
# no plant step and no pelvis travel to define a drive line. It is detected
# from the pelvis's speed before the throw, and only what does not depend on
# a plant or a drive line is reported; everything else reads "NA - Standstill
# Drive":
#   - Key frames: reach back, power pocket and release are reported; plant
#     and pull onset are NA. The anchor, pocket and release are found with
#     the heel line as the forward direction. Reach back is the elbow rule
#     alone: the REACH BACK CAP and the BENT-ARM REACH BACK FALLBACK both
#     measure the hand along the drive line.
#   - Metrics at every key frame: X-Factor, Elbow Flexion, both Elbow-Shoulder
#     Line angles, Forearm Vertical Angle and Wrist Height are reported. The
#     drive-line metrics (Shoulder Line to Drive Line Angle, Spine Tilt from
#     Vertical Along the Drive Line, Wrist to Pelvis Center Offset
#     Perpendicular to the Drive Line) and the plant-heel metrics are NA.
#   - Plant-step metrics are NA, and so are the QA lines that need a plant,
#     a drive line or pull onset.
# The heel line is not reported as a drive line: a standing thrower's stance
# need not point exactly at the target, and an error of a few degrees that
# does not matter for finding when the hand stops moving forward would bias
# every angle measured against the line.
# QA "drive type" gives the pelvis speed the decision was made on.
# ----------------------------------------------------------------------

NA_STANDSTILL = "NA - Standstill Drive"

DRIVE_LINE_METRICS = (
    "Shoulder Line to Drive Line Angle (deg)",
    "Spine Tilt from Vertical Along the Drive Line (deg)",
    "Wrist to Pelvis Center Offset Perpendicular to the Drive Line (m)",
)


def analyze_markers(markers, fs, side="r", fc=12.0, mot=None, released=True, time=None,
                    model=None):
    """Detect key frames and compute every metric. Returns (per_frame, plant_step, qa).

    mot: coordinates from the trial's .mot (see load_mot). If given, Elbow
    Flexion is reported from it and reach back is detected on it (see ELBOW
    FLEXION SOURCE). model: the session's scaled ik_model.Model; with the .mot,
    every angle is measured on the skeleton (see ANGLE SOURCE).
    released: False for a trial where the thrower swings without letting go
    (judged from video). Its release column is reported as None (not
    applicable) and the plant search is not bounded by release; see RELEASE
    METHOD in throw_events.py.
    A plant foot landing after release is reported as "No valid plant"; see
    NO VALID PLANT. A drive without a run-up reports only what needs no plant
    or drive line; see STANDSTILL DRIVES.
    time: the recording's own time column. Reported times and timings are
    read from it, so they match the OpenCap web app; if None, frame / fs.
    """
    # Reach back is detected on the .mot's elbow angle when supplied (see
    # ELBOW FLEXION SOURCE); the anchor, pocket, release, and plant use markers.
    # Order matters: drive type (STANDSTILL DRIVES) -> anchor -> pocket
    # (searched up to just after the anchor) and release (searched after it) -> plant
    # (full-load search ends at release unless no plant is found by then) and
    # reach back (before the pocket) -> drive line and pull onset, with reach
    # back capped at pull onset (REACH BACK CAP) or moved to the hand's
    # farthest-back point (BENT-ARM REACH BACK FALLBACK). A standstill drive
    # stops after reach back: it has no plant, drive line or pull onset.
    n_frames = len(markers["C7_study"])
    if time is None:
        time = np.arange(n_frames) / fs
    mot_flex = None if mot is None else elbow_flexion_from_mot(mot, n_frames, side)
    flex = elbow_flexion(markers, fs, side, fc) if mot_flex is None else mot_flex
    L = landmarks(markers, fs, side, fc)

    pelvis_speed = standstill_speed(markers, fs, side, fc)        # STANDSTILL DRIVES
    standstill = pelvis_speed < STANDSTILL_THRESHOLD
    if standstill:
        direction, anchor, pocket = standstill_forward(markers, fs, side, fc)
        anchor, pocket = anchor.frame, pocket.frame
    else:
        direction = None
        anchor = throw_anchor(markers, fs, side, fc).frame
        pocket = max_elbow_flexion(markers, fs, side, anchor, fc=fc).frame
    # Without a release the same stand-in still marks the end of the swing
    # (for the shoulder-width span), but it must not bound the plant search.
    release = release_frame(markers, fs, side, anchor, fc=fc, direction=direction).frame

    if standstill:
        forward, _ = hand_forward_speed(markers, fs, side, fc, direction)
        reach = min_elbow_flexion(markers, fs, side, anchor, fc=fc, flex=mot_flex,
                                  pocket=pocket, forward=forward).frame
        plant, valid_plant, line_end = None, False, pocket
        drive, pull, pull_kind, source, start = direction, None, None, "standstill", None
    else:
        plant = plant_full_load(markers, fs, side, pocket, fc=fc,
                                release=release if released else None)
        valid_plant = not (released and plant.frame > release)      # NO VALID PLANT
        line_end = plant.frame if valid_plant else pocket
        reach = min_elbow_flexion(markers, fs, side, anchor, fc=fc, flex=mot_flex,
                                  pocket=pocket).frame
        elbow_reach, source = reach, "elbow rule"
        window_start = max(0, pocket - round(1.0 * fs))  # REACH BACK METHOD's window
        for _ in range(5):        # REACH BACK CAP and BENT-ARM REACH BACK FALLBACK
            # DRIVE LINE METHOD, Step 1: 0.5 s before reach back to the plant
            # (to the power pocket when there is no valid plant).
            start = max(0, reach - round(0.5 * fs))
            drive = drive_line(L["pelvis"], start, line_end)
            pull, pull_kind = pull_onset_detail(L["wrist"], L["pelvis"], drive, pocket, fs)
            back = hand_farthest_back(L["wrist"], L["pelvis"], drive, window_start, pull)
            along = (L["wrist"] - L["pelvis"]) @ drive
            if bent_arm_reach_back(flex, along, elbow_reach, back):
                source = "bent arm"
                if reach == back:
                    break
                reach = back
            elif reach <= pull:
                break
            else:
                reach, source = pull, "capped"
        reach = min(reach, pull)
    lateral = lateral_axis(drive, side)
    frames = OrderedDict([("reach back", reach), ("plant", line_end),
                          ("power pocket", pocket), ("release", release)])
    # Key frames that exist in this trial (QA checks run on these only).
    found = OrderedDict((k, f) for k, f in frames.items()
                        if (k != "plant" or valid_plant) and (k != "release" or released))

    ik, bodies = (None, None) if mot is None or model is None else \
        ik_landmarks(model, mot, n_frames, side)
    series = per_frame_metrics(L, drive, lateral, line_end, side, ik)
    series["Elbow Flexion (deg)"] = flex
    blank = NA_STANDSTILL if standstill else None
    not_reported = set(PLANT_HEEL_METRICS) if not valid_plant else set()
    if standstill:
        not_reported |= set(DRIVE_LINE_METRICS)

    per_frame = OrderedDict()
    for name, frame in frames.items():
        if name not in found:                         # not applicable
            fill = NA_STANDSTILL if standstill and name == "plant" else None
            row = OrderedDict((k, fill) for k in ["frame", "time (s)", *series])
            if name == "plant" and not standstill:
                row["time (s)"] = NO_VALID_PLANT
        else:
            row = OrderedDict([("frame", frame), ("time (s)", round(float(time[frame]), 3))])
            for metric, values in series.items():
                row[metric] = (blank if metric in not_reported
                               else round(float(values[frame]), 3 if "(m)" in metric else 1))
        per_frame[name] = row

    plant_step = OrderedDict(
        (k, blank if not valid_plant else round(v, 3) if "(m)" in k else round(v))
        for k, v in plant_step_metrics(L, drive, lateral, line_end,
                                       pocket if pull is None else pull, time).items()
    )

    if standstill:
        plant_check = plant_foot = NA_STANDSTILL
    else:
        plant_check = plant.method if valid_plant else (
            f"{NO_VALID_PLANT}: the plant foot landed after release "
            f"(at {float(time[plant.frame]):.3f} s); drive line ends at the power pocket")
        plant_foot = plant_foot_check(
            float((L["plant heel"][release] - L["trail heel"][release]) @ drive))

    qa = OrderedDict([
        ("drive type", f"{'standstill' if standstill else 'run-up'} (pelvis "
                       f"{pelvis_speed:.2f} m/s before the throw; standstill below "
                       f"{STANDSTILL_THRESHOLD} m/s)"),
        # Required order: reach back before plant and pocket, pocket before
        # release. Plant and pocket may come in either order -- pocket first
        # is a form issue, reported below, not a detection error.
        ("key frames in order",
         found["reach back"] < min(found.get("plant", pocket), pocket)
         and (not released or pocket < release)),
        ("release", "yes" if released else "no release (flagged from video)"),
        ("power pocket relative to plant (ms)",
         round(float(time[pocket] - time[plant.frame]) * 1000) if valid_plant else blank),
        ("plant check", plant_check),
        ("plant foot check", plant_foot),
        ("elbow flexion source",
         "markers (3-point angle; reads high near full extension)" if mot is None
         else ".mot (OpenCap IK, unfiltered)"),
        ("angle source",
         "OpenCap IK skeleton (.mot on the scaled .osim, unfiltered)" if ik is not None
         else "markers (no .mot and scaled .osim supplied)"),
        ("IK model fit (mm)",
         "n/a" if ik is None else model_fit_check(model, bodies, markers, found)),
        ("elbow flexion check",
         "n/a" if mot is None
         else elbow_flexion_checks(series["Elbow Flexion (deg)"], found, fs, fc)),
        ("shoulder width change (mm)", shoulder_width_check(L, frames, found)),
        ("search window edge",
         window_edge_check(anchor, pocket, reach, release if released else None,
                           plant.stride_peak if valid_plant else None, fs, n_frames)),
        ("pull onset frame", NA_STANDSTILL if standstill else pull),
        ("reach back source", {
            "elbow rule": "elbow rule",
            "standstill": "elbow rule (standstill drive: no pull onset cap or bent-arm "
                          "fallback)",
            "capped": "capped at pull onset (elbow still straightening when the hand reversed)",
            "bent arm": "hand farthest back (bent-arm fallback: the elbow rule's frame "
                        "came before the hand finished moving back)",
        }[source]),
        ("pull onset type",
         NA_STANDSTILL if standstill
         else pull_kind if pull_kind != "window start"
         else "REVIEW VIDEO: no reversal or pause found in the search window"),
        ("drive line frames", NA_STANDSTILL if standstill else (start, line_end)),
    ])
    return per_frame, plant_step, qa


def analyze(path, side="r", fc=12.0, mot=None, released=True, model=None):
    """Analyze one .trc file. Returns (per_frame, plant_step, qa).

    mot: path to this trial's .mot; if given, Elbow Flexion is reported from it
    and reach back is detected on it. Its timestamps must match the .trc.
    model: path to the session's scaled .osim (or an ik_model.Model); with the
    .mot, every angle is measured on the skeleton (see ANGLE SOURCE).
    released: False if the video shows the thrower never lets go of the disc.
    """
    time, fs, markers = load_trc(path)
    coordinates = None
    if mot is not None:
        mot_time, coordinates = load_mot(mot)
        if len(mot_time) != len(time) or np.abs(mot_time - time).max() > 1e-4:
            raise ValueError(f"{mot} does not share {path}'s timestamps.")
    if isinstance(model, str):
        model = Model(model)
    return analyze_markers(markers, fs, side, fc, coordinates, released, time, model)


def report(path, side="r", mot=None, released=True, model=None):
    """Print every metric at every key frame, the plant step, and the QA lines."""
    per_frame, plant_step, qa = analyze(path, side, mot=mot, released=released,
                                        model=model)
    rows = list(next(iter(per_frame.values())))
    width = max(len(r) for r in rows) + 2

    def shown(v):
        return "n/a" if v is None else v

    col = 2 + max(15, *(len(str(shown(v))) for r in per_frame.values() for v in r.values()))

    print(f"{path}   side={side}\n")
    print(" " * width + "".join(f"{k:>{col}}" for k in per_frame))
    print("-" * (width + col * len(per_frame)))
    for row in rows:
        print(f"{row:<{width}}" + "".join(f"{shown(per_frame[e][row]):>{col}}"
                                          for e in per_frame))

    print("\nplant step")
    print("-" * (width + col))
    for k, v in plant_step.items():
        print(f"  {k:<{width}}{shown(v):>{col - 2}}")

    print("\nQA (not metrics; not exported)")
    for k, v in qa.items():
        print(f"  {k}: {v}")


def to_csv(paths, out="throw_metrics.csv", side="r", mots=None, no_release=(),
           models=None):
    """Batch export: one row per trial, one column per metric per key frame.

    mots, models: lists of .mot / scaled .osim paths matching `paths`
    one-to-one, or None. All or none: mixing sources would put two different
    scales in one column.
    no_release: trial paths where the video shows no release; their release
    columns are left empty. Values a trial cannot report are empty (no
    release, no valid plant) or read "NA - Standstill Drive".
    """
    for name, given in (("a .mot", mots), ("a scaled .osim", models)):
        if given is not None and (len(given) != len(paths) or any(x is None for x in given)):
            raise ValueError(f"Supply {name} for every trial, or none.")
    import csv

    records = []
    for i, path in enumerate(paths):
        per_frame, plant_step, _ = analyze(path, side,
                                           mot=None if mots is None else mots[i],
                                           released=path not in set(no_release),
                                           model=None if models is None else models[i])
        row = {"trial": path}
        for event, metrics in per_frame.items():
            row.update({f"{event} | {k}": v for k, v in metrics.items()})
        row.update(plant_step)
        records.append(row)

    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    return out


if __name__ == "__main__":
    import sys

    # usage: python throw_metrics.py TRIAL.trc [r|L] [TRIAL.mot|-] [MODEL.osim|-]
    #        [--no-release]
    released = "--no-release" not in sys.argv
    args = [a for a in sys.argv if a != "--no-release"]

    def arg(i):
        return args[i] if len(args) > i and args[i] != "-" else None

    if arg(1) is None:
        sys.exit("usage: python throw_metrics.py TRIAL.trc [r|L] [TRIAL.mot|-] "
                 "[MODEL.osim|-] [--no-release]")
    report(arg(1), arg(2) or "r", arg(3), released, arg(4))
