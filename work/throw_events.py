"""
Key-frame detection for disc golf throws from OpenCap .trc marker data
(plus, optionally, the .mot inverse-kinematics elbow angle for reach back).

Key frames, in the order they usually occur (the power pocket may come
before the plant -- a form issue, not a detection error):
    reach back     first sustained minimal elbow flexion before the drive; never
                   after pull onset (capped in throw_metrics.analyze_markers);
                   the hand's farthest-back point for a bent-arm reach back
                   (BENT-ARM REACH BACK FALLBACK in throw_metrics.py)
    plant          full load onto the plant foot (the foot reaches its loaded level)
    power pocket   maximum elbow flexion as the hand is pulled through
    release        last frame the hand still moves forward relative to the
                   pelvis

Detection order (each step depends on the ones before it):
    1. throw anchor  = the pull-through's peak forward hand speed relative to
                       the pelvis (forward = the approach direction, or the
                       heel line for a standstill drive; see STANDSTILL
                       METHOD)
    2. power pocket  = searched in the 0.30 s before the anchor (to two
                       frames after it)
    3. release       = searched forward from the anchor
    4. plant         = searched from the final stride before the power pocket;
                       the search ends at release unless the plant foot has
                       not landed by then (none for a standstill drive)
       reach back    = searched in the 1.0 s before the power pocket

Every detector searches a window tied to the throw, never the whole
recording: a whole-recording minimum or maximum can land on the standing
setup pose or on the follow-through instead. Each detector's method,
rationale, rejected alternatives, and limitations are documented in a METHOD
comment block above it. Run sensitivity() on new data: a key frame that moves
by more than a frame or two across filter cutoffs is not robust.

Elbow flexion from markers: 180 deg minus the angle at the elbow midpoint
between the vectors to the shoulder and to the wrist midpoint. 0 deg =
straight arm -- the same convention as OpenSim's elbow_flex_r, though not the
same values: the marker angle reads high as the arm straightens (see ELBOW
FLEXION SOURCE in throw_metrics.py).

report() and sensitivity() below are marker-only diagnostics: they do not use
a .mot, the no-release flag, the reach back cap or bent-arm fallback, or the
standstill protocol, so their key frames can differ from
throw_metrics.analyze(). On a standstill drive their approach direction is
unreliable.
"""

from collections import namedtuple

import numpy as np
from scipy.signal import butter, filtfilt

# Event.time is frame / fs: seconds from the first frame. Reported times in
# throw_metrics.py come from the recording's own time column instead.
Event = namedtuple("Event", ["frame", "time", "value"])

# ----------------------------------------------------------------------
# I/O and filtering
# ----------------------------------------------------------------------


def load_trc(path):
    """Read an OpenCap .trc file.

    Returns (time, fs, markers) where markers maps marker name -> (n, 3)
    array of XYZ positions in meters. Y is vertical (OpenSim convention).
    """
    with open(path) as fh:
        lines = fh.read().split("\n")

    fs = float(lines[2].split("\t")[0])
    names = [n for n in lines[3].split("\t")[2:] if n.strip()]

    data = np.genfromtxt(path, skip_header=6, delimiter="\t")
    time = data[:, 1]
    markers = {n: data[:, 2 + 3 * i: 5 + 3 * i] for i, n in enumerate(names)}

    return time, fs, markers


def load_mot(path):
    """Read an OpenCap/OpenSim .mot (inverse-kinematics coordinates).

    Returns (time, coordinates) where coordinates maps coordinate name (e.g.
    "elbow_flex_r") -> 1D array. Angles are in degrees (inDegrees=yes).
    """
    with open(path) as fh:
        lines = fh.read().splitlines()
    header = next(i for i, line in enumerate(lines) if line.strip() == "endheader")
    if not any("inDegrees=yes" in line for line in lines[:header]):
        raise ValueError(f"{path}: expected inDegrees=yes in the header.")
    names = lines[header + 1].split("\t")
    data = np.array([[float(x) for x in line.split("\t")]
                     for line in lines[header + 2:] if line.strip()])
    return data[:, 0], {n: data[:, i] for i, n in enumerate(names) if i}


# ----------------------------------------------------------------------
# FILTER CUTOFF
#
# Every marker trajectory is low-pass filtered once, at a single cutoff of
# 12 Hz (4th-order Butterworth, applied forward and backward).
#
# Why filter: marker noise is small in position but is amplified by
# differentiation, and many detectors differentiate (wrist speed, the hand's
# forward speed for the anchor, release, reach back and pull onset, pelvis
# speed for standstill detection, the foot's descent rate for the plant QA).
# Unfiltered, noise produces spurious peaks and jittery event times.
#
# Why the cutoff matters: too high passes noise; too low removes real fast
# motion -- the fastest events (the elbow whip and peak hand speed at
# release) are shrunk and smeared in time.
#
# Why 12 Hz: residual analysis (Winter's method: filter at a range of
# cutoffs, estimate the noise level from the residual at high cutoffs, and
# take the cutoff where the residual falls to that level; Winter DA,
# Biomechanics and Motor Control of Human Movement, 4th ed., Wiley, 2009)
# applied to OpenCap drive recordings over the throw puts the optimum near
# 12 Hz for vertical coordinates and between roughly 13 and 17 Hz for
# horizontal ones, depending on which frequency band is assumed to be noise.
# 12 Hz matches the vertical optimum and is at the conservative end of the
# horizontal range. A single cutoff is used for simplicity: key frames are
# stable to within a frame or two across 8-20 Hz, and changing the cutoff
# moves reported values mainly when a key frame shifts by a frame during fast
# motion.
#
# Why zero-phase (forward and backward): a single-pass filter delays the
# signal, which would shift every event time measured from it. Running the
# filter twice squares its magnitude response: at the nominal 12 Hz the
# signal is halved (-6 dB), and the -3 dB point falls at about 11 Hz. The
# residual analysis above used this same filter, so its figures refer to the
# same nominal cutoff.
#
# Background and limitations:
#   - OpenCap's markers are not raw: OpenCap filters marker data before
#     export (just below 30 Hz for non-gait activities, as stated by its
#     developers) and its marker-prediction model smooths its output. This
#     filter is applied on top, and the residual analysis's assumption that
#     what it removes is random noise holds less well on such data.
#   - Residual analysis is known to err toward oversmoothing.
#   - The .mot elbow angle is not filtered here (see ELBOW FLEXION SOURCE in
#     throw_metrics.py).
# ----------------------------------------------------------------------


def lowpass(x, fs, fc=12.0, order=4):
    """Zero-phase Butterworth low-pass. See FILTER CUTOFF above."""
    b, a = butter(order, fc / (fs / 2.0), "low")
    return filtfilt(b, a, x, axis=0)


def _speed(pos, fs):
    """Resultant 3D speed (m/s) of a marker trajectory."""
    return np.linalg.norm(np.gradient(pos, 1.0 / fs, axis=0), axis=1)


def _mid(markers, a, b):
    return (markers[a] + markers[b]) / 2.0


# ----------------------------------------------------------------------
# Derived signals
# ----------------------------------------------------------------------


def elbow_flexion(markers, fs, side="r", fc=12.0):
    """Elbow flexion angle (deg) from markers. 0 = straight, 90 = right angle.

    Built from the shoulder marker and the medial/lateral midpoints at the
    elbow and wrist, so it comes straight from the .trc and never touches
    inverse kinematics or the scaled model.
    """
    p = "r" if side == "r" else "L"
    shoulder = lowpass(markers[f"{p}_shoulder_study"], fs, fc)
    elbow = lowpass(_mid(markers, f"{p}_lelbow_study", f"{p}_melbow_study"), fs, fc)
    wrist = lowpass(_mid(markers, f"{p}_lwrist_study", f"{p}_mwrist_study"), fs, fc)

    upper, fore = shoulder - elbow, wrist - elbow
    cos = np.sum(upper * fore, axis=1) / (
        np.linalg.norm(upper, axis=1) * np.linalg.norm(fore, axis=1)
    )
    return 180.0 - np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def wrist_speed(markers, fs, side="r", fc=12.0):
    """3D speed (m/s) of the wrist-marker midpoint in the lab frame."""
    p = "r" if side == "r" else "L"
    wrist = lowpass(_mid(markers, f"{p}_lwrist_study", f"{p}_mwrist_study"), fs, fc)
    return _speed(wrist, fs)


def _pelvis_center(markers, fs, fc=12.0):
    return lowpass(sum(markers[f"{m}_study"] for m in
                       ("r.ASIS", "L.ASIS", "r.PSIS", "L.PSIS")) / 4.0, fs, fc)


def hand_forward_speed(markers, fs, side="r", fc=12.0, direction=None):
    """Forward speed (m/s) of the hand relative to the pelvis.

    Steps 1-3 of THROW ANCHOR METHOD. Positive = the hand is gaining on the
    pelvis along the approach direction, or along `direction` (a horizontal
    unit vector) when given -- the heel line for a standstill drive (STANDSTILL
    METHOD). Returns (speed series, frame of peak lab-frame wrist speed).
    """
    p = "r" if side == "r" else "L"
    wrist = lowpass(_mid(markers, f"{p}_lwrist_study", f"{p}_mwrist_study"), fs, fc)
    pelvis = _pelvis_center(markers, fs, fc)

    fastest = int(np.argmax(_speed(wrist, fs)))                          # Step 1
    if direction is not None:
        approach = np.asarray(direction, float)
    else:
        start = max(0, fastest - round(1.0 * fs))                        # Step 2
        end = fastest - round(0.2 * fs)
        if end <= start:
            raise ValueError("the recording starts too close to the throw to find "
                             "the approach direction")
        travel = pelvis[end] - pelvis[start]
        travel[1] = 0.0                               # horizontal: Y is vertical
        approach = travel / np.linalg.norm(travel)

    forward = np.gradient((wrist - pelvis) @ approach, 1.0 / fs)         # Step 3
    return forward, fastest


# ----------------------------------------------------------------------
# THROW ANCHOR METHOD
#
# What it measures: nothing reported -- it locates the pull-through within the
# recording so the key-frame detectors know where to search.
#
# Step 1. Coarse location: the frame of peak wrist speed (3D speed of the
#         wrist-marker midpoint in the lab frame) over the whole recording.
# Step 2. Approach direction: horizontal direction of the pelvis center's
#         travel from 1.0 s to 0.2 s before that frame.
# Step 3. Forward hand speed: rate of change of the wrist's position relative
#         to the pelvis center, measured along the approach direction.
# Step 4. Anchor = the last peak of forward hand speed within +/-0.30 s of
#         the coarse location that reaches at least `frac` (80%) of the
#         highest forward hand speed in that window.
#
# Rationale: the pull-through is the one moment the hand travels fast in the
# direction of the throw relative to the body. Peak wrist speed alone finds
# the throw but not reliably the pull-through: after release the arm swings
# on around the body at nearly the speed it had at release -- and can exceed
# it -- so the fastest frame can fall in the follow-through. During the
# follow-through the hand moves across and back relative to the pelvis, not
# forward, so it cannot produce the peaks of Step 4.
#
# Why the last strong peak and not the highest: the arm folding into the
# power pocket also moves the hand forward relative to the pelvis. A thrower
# who folds the arm quickly -- forming the pocket with the back to the
# target, for example -- can move the hand forward faster during the fold
# than during the pull-through that follows it, and a marker error during
# the fold can add to that speed. The pull-through is the last fast forward
# push before release, so the last peak that reaches most of the highest
# forward speed is taken.
#
# Why 80%: a pull-through somewhat slower than an earlier fold still
# qualifies, while a minor forward bump after the pull-through (the arm
# settling as it unfolds into the follow-through) stays well below it.
#
# Why the pelvis's earlier travel for the direction: the drive line (DRIVE
# LINE METHOD in throw_metrics.py) is defined from reach back and the plant,
# which are found after the anchor. Pelvis travel over the approach gives the
# same kind of direction without depending on any key frame; it stops 0.2 s
# before the coarse location so that the brace and rotation are left out.
#
# Recording protocol this relies on: one drive per recording and no practice
# drives, so the throw holds the fastest hand movement in every file; and a
# moving approach, so the pelvis's travel defines a direction (a standstill
# drive uses the heel line instead; see STANDSTILL METHOD).
#
# Rejected alternatives:
#   - Peak wrist speed as the anchor: can fall in the follow-through (above).
#   - The highest peak of forward hand speed: can fall on the fold into the
#     power pocket (above).
#   - Using the anchor as release: forward hand speed peaks while the arm is
#     still folded, before release is physically possible.
#
# Known limitations:
#   - Any hand movement faster than the throw in the same recording (a second
#     throw, a fast movement afterward) captures the coarse location.
#     Recordings trimmed to the throw remove the risk.
#   - A standstill drive has no approach direction: its pelvis barely moves.
#     Such drives use the heel line instead (STANDSTILL METHOD).
# ----------------------------------------------------------------------


def throw_anchor(markers, fs, side="r", fc=12.0, window=0.30, direction=None, frac=0.8):
    """Frame of the pull-through's peak forward hand speed. See THROW ANCHOR
    METHOD above.

    direction: forward direction to use instead of the approach direction
    (standstill drives; see STANDSTILL METHOD).
    frac: share of the window's highest forward speed a later peak must
    reach to be taken as the pull-through [0.8].
    Not a key frame and not release; returns Event(frame, time, forward speed).
    """
    forward, fastest = hand_forward_speed(markers, fs, side, fc, direction)  # Steps 1-3
    half = round(window * fs)                                            # Step 4
    lo, hi = max(0, fastest - half), min(len(forward), fastest + half + 1)
    seg = forward[lo:hi]
    i = np.arange(1, len(seg) - 1)
    peaks = i[(seg[i] >= seg[i - 1]) & (seg[i] > seg[i + 1]) & (seg[i] >= frac * seg.max())]
    frame = lo + (int(peaks[-1]) if peaks.size else int(np.argmax(seg)))
    return Event(frame, frame / fs, float(forward[frame]))


# ----------------------------------------------------------------------
# POWER POCKET METHOD
#
# What it measures: the moment the throwing arm is most bent as the hand is
# pulled through toward the target.
#
# Step 1. Elbow flexion time series from the markers (see module docstring).
# Step 2. Search window: from 0.30 s before the throw anchor to 0.03 s (two
#         frames at 60 Hz) after it.
# Step 3. Power pocket = the highest peak (local maximum) of elbow flexion in
#         that window. If the window holds no peak, its largest value is used.
#
# Design decision: this is the frame of maximum elbow flexion, which is not
# always the visually ideal power pocket. A thrower who misses the pocket
# reaches maximum flexion at an unrepresentative moment; that mismatch is
# deliberate and diagnostic -- the metrics at this frame describe where the
# arm actually is when it is most bent.
#
# Why the window ends just after the anchor: the arm folds as the hand is
# pulled forward and unfolds to release, so the pocket lies at or just before
# the anchor. The arm commonly bends again in the follow-through, sometimes
# further than in the pocket; a window that reached past the anchor would let
# that second bend win. The two-frame allowance covers a pocket that falls a
# frame or two after the anchor.
#
# Why a peak and not simply the largest value: at the late edge of the window
# the elbow angle may already be rising toward the follow-through bend. A
# rising edge is not a moment of maximum flexion; a peak is.
#
# Why markers and not the .mot: the inverse-kinematics elbow angle carries
# occasional solver spikes. The marker angle is computed directly from marker
# positions and has no solver artifacts. The reported Elbow Flexion value
# still comes from the .mot (see ELBOW FLEXION SOURCE in throw_metrics.py).
#
# Rejected alternatives:
#   - Maximum elbow flexion over the whole recording: can land on the
#     standing setup pose, where the arm rests bent.
#   - Maximum elbow flexion within a window centered on the anchor: can land
#     on the follow-through bend.
#   - Maximum of the .mot elbow angle: see above.
#
# Known limitations:
#   - Depends on the pocket lying within 0.30 s before the anchor; a result
#     on the edge of the window is flagged by the SEARCH WINDOW EDGE QA.
#   - Elbow angle comes from OpenCap's predicted elbow and wrist markers, not
#     from the joint itself.
# ----------------------------------------------------------------------


def max_elbow_flexion(markers, fs, side="r", anchor=None, window=0.30, fc=12.0,
                      flex=None, after=1 / 30):
    """Power pocket. See POWER POCKET METHOD above.

    window: seconds before the anchor to search                  [0.30]
    after:  seconds after the anchor to search                   [1/30]
    flex:   elbow flexion series to search (deg); defaults to the marker
            angle, which is what the pipeline uses (see POWER POCKET METHOD).
    Returns Event(frame, time, elbow flexion in deg).
    """
    if flex is None:                             # Step 1
        flex = elbow_flexion(markers, fs, side, fc)
    if anchor is None:
        anchor = throw_anchor(markers, fs, side, fc).frame

    lo = max(0, anchor - round(window * fs))     # Step 2
    hi = min(len(flex) - 1, anchor + round(after * fs))
    i = np.arange(max(lo, 1), min(hi, len(flex) - 2) + 1)                # Step 3
    peaks = i[(flex[i] >= flex[i - 1]) & (flex[i] > flex[i + 1])]
    candidates = peaks if peaks.size else np.arange(lo, hi + 1)
    frame = int(candidates[np.argmax(flex[candidates])])
    return Event(frame, frame / fs, float(flex[frame]))


# ----------------------------------------------------------------------
# REACH BACK METHOD
#
# What it measures: the thrower's intended reach back -- the moment the
# throwing arm first settles at its most extended position before the pull.
#
# Step 1. Find the power pocket (POWER POCKET METHOD).
# Step 2. Search window: from 1.0 s before the power pocket to the start of
#         the drive -- the last frame at or before the pocket at which the
#         hand's forward speed relative to the pelvis (THROW ANCHOR METHOD,
#         Steps 1-3; along the heel line for a standstill drive) is below
#         1.0 m/s.
#         In that window, find the minimum elbow flexion -- from OpenCap's
#         elbow_flex (.mot, unfiltered) when a .mot is supplied, otherwise
#         from the marker angle.
# Step 3. Reach back = the first frame that begins a run of at least `sustain`
#         (100 ms) during which elbow flexion stays within `tol` (3 deg) of
#         that minimum. If no run lasts that long (a brief, V-shaped minimum),
#         the minimum itself is used.
#
# Why the first sustained frame, not the minimum: throwers often keep
# straightening the arm slightly as the pull begins, so the minimum can fall
# inside the pull rather than at the intended reach back. The first moment
# the arm settles near full extension is the position the thrower reached for.
#
# Why the window ends at the start of the drive: the arm often straightens a
# few degrees further once the hand is being driven forward. That later,
# lower value belongs to the pull. If it set the minimum, the hold at the
# intended reach back could sit just outside the tolerance and be missed
# altogether. The 1.0 m/s threshold is the forward hand speed that counts as
# driving in PULL ONSET METHOD (throw_metrics.py).
#
# Why 3 deg / 100 ms: the tolerance absorbs the small further straightening
# that can follow the reach back without extending to an earlier, unrelated
# near-plateau; the duration requires a genuine hold rather than a momentary
# pass through the value.
#
# Why the .mot, when available: the marker angle is built on the shoulder
# marker, which moves relative to the torso during the reach back (shoulder-
# blade motion, marker drift, or both) and shifts the apparent elbow angle.
# OpenCap's model has a rigid torso and no shoulder-blade joint, so its elbow
# angle is unaffected.
#
# Why the unfiltered .mot: a low-pass filter rings near the model's 0 deg
# elbow limit and can move the detected frame onto the limit itself.
#
# Rejected alternatives:
#   - Minimum elbow flexion before the pocket: can land inside the pull.
#   - First sustained minimum measured against the lowest value anywhere
#     before the pocket: the pull's further straightening lowers that value
#     and can hide the hold (see above).
#   - Minimum elbow flexion over the whole recording: can land in the
#     follow-through, where the arm straightens again after release -- hence
#     searching backward from the pocket.
#   - Deepest hand position behind the pelvis: the hand can hold near its
#     deepest point for a long time, which makes that minimum ill-conditioned.
#     It is used only when the arm never extends (BENT-ARM REACH BACK
#     FALLBACK in throw_metrics.py).
#
# Known limitations:
#   - Without a .mot the marker angle is used, which is exposed to shoulder-
#     marker movement; QA reports shoulder-width change per trial
#     (throw_metrics.py).
#   - When the .mot sits on its 0 deg limit, the 3 deg tolerance still finds
#     the first moment the arm got there.
#   - A .mot solver artifact inside the search window could shift the
#     minimum; the reported value is checked for artifacts at the key frame.
#   - Defined by the arm, not by shoulder turn or hand depth. A thrower who
#     reaches back with the elbow bending has the least-bent arm at the start
#     of the backswing, and an arm already straight in front of the body can
#     be least bent before the backswing starts; the pipeline then uses the
#     hand's farthest-back point instead (BENT-ARM REACH BACK FALLBACK in
#     throw_metrics.py); this function alone does not.
#   - A result at the start of the 1.0 s window means the true reach back may
#     lie outside it; flagged by the SEARCH WINDOW EDGE QA.
#   - The arm can still be straightening when the hand starts forward. The
#     pipeline then caps reach back at pull onset (REACH BACK CAP in
#     throw_metrics.py); this function alone does not.
# ----------------------------------------------------------------------


def min_elbow_flexion(markers, fs, side="r", anchor=None, lookback=1.0, tol=3.0,
                      sustain=0.10, fc=12.0, flex=None, pocket=None, drive=1.0,
                      forward=None):
    """Reach back. See REACH BACK METHOD above.

    lookback: seconds before the power pocket to search      [1.0]
    tol:      degrees above the minimum that count as minimal [3.0]
    sustain:  seconds the arm must stay that extended         [0.10]
    drive:    forward hand speed that ends the search         [1.0 m/s]
    flex:     elbow flexion series (deg); defaults to the marker angle. Pass
              the .mot's elbow_flex when available.
    pocket:   power pocket frame (from the markers); detected if not given.
    forward:  forward hand speed series; computed if not given.
    Returns Event(frame, time, elbow flexion in deg).
    """
    if flex is None:
        flex = elbow_flexion(markers, fs, side, fc)
    if forward is None:
        forward, _ = hand_forward_speed(markers, fs, side, fc)
    if anchor is None:
        anchor = throw_anchor(markers, fs, side, fc).frame

    if pocket is None:                                                   # Step 1
        pocket = max_elbow_flexion(markers, fs, side, anchor, fc=fc).frame
    lo = max(0, pocket - round(lookback * fs))                           # Step 2
    end = pocket
    while end > lo and forward[end] >= drive:
        end -= 1
    window = flex[lo:end + 1]
    minimal = window <= window.min() + tol

    need = max(1, round(sustain * fs))                                   # Step 3
    frame = lo + int(np.argmin(window))  # fallback: brief, V-shaped minimum
    for i in range(len(window) - need + 1):
        if minimal[i:i + need].all():
            frame = lo + i
            break
    return Event(frame, frame / fs, float(flex[frame]))


# ----------------------------------------------------------------------
# RELEASE METHOD
#
# What it measures: the moment the disc leaves the hand.
#
# Step 1. Forward hand speed relative to the pelvis (THROW ANCHOR METHOD,
#         Steps 1-3; along the heel line for a standstill drive).
# Step 2. From the throw anchor (THROW ANCHOR METHOD) move forward in
#         time to the first frame at which it is zero or negative, within
#         0.30 s of the anchor.
# Step 3. Release = the frame before that: the last frame the hand is still
#         moving forward relative to the pelvis.
#
# Rationale: the disc is driven forward for as long as the hand travels
# forward relative to the body. Once the arm has unfolded to its full forward
# reach the hand can only swing on around the body; it no longer pushes the
# disc along the line of the throw, and the disc separates.
#
# Why not a peak of speed: after release the unloaded arm keeps swinging, so
# hand speed and elbow straightening rate can both peak after the disc has
# gone, and by a different amount on every throw. The end of the hand's
# forward travel does not depend on what the arm does afterward.
#
# Trials without a release (the thrower swings without letting go) are
# flagged per trial from video (analyze(..., released=False)). The same
# stand-in is still computed as the end of the swing, but the release column
# is reported as not applicable and the plant search is not bounded by it.
#
# Rejected alternatives:
#   - Peak wrist speed in the lab frame: includes trunk rotation and
#     whole-body travel, and can peak in the follow-through.
#   - Fastest elbow straightening: the elbow can keep accelerating its
#     extension after the disc has gone.
#   - The earlier of those two, plus one frame: early on some throws and
#     several frames late on others.
#   - Peak forward hand speed (the throw anchor): occurs while the arm is
#     still folded, ahead of release.
#
# Known limitations:
#   - Kinematic proxy; the disc is not tracked. At 60 Hz any method is
#     limited to about +/-1 frame (17 ms).
#   - Needs the wrist to be reconstructed through release. A throwing hand
#     that leaves one camera's view near release is reconstructed poorly from
#     then on; frame the cameras so the hand stays in view through the
#     follow-through.
#   - If the hand never stops moving forward within 0.30 s of the anchor, the
#     end of that window is returned and flagged by the SEARCH WINDOW EDGE QA.
# ----------------------------------------------------------------------


def release_frame(markers, fs, side="r", anchor=None, window=0.30, fc=12.0,
                  direction=None):
    """Release. See RELEASE METHOD above.

    window:    seconds after the anchor to search                [0.30]
    direction: forward direction for a standstill drive (STANDSTILL METHOD)
    Returns Event(frame, time, hand speed in m/s at that frame).
    """
    forward, _ = hand_forward_speed(markers, fs, side, fc, direction)    # Step 1
    if anchor is None:
        anchor = throw_anchor(markers, fs, side, fc, direction=direction).frame

    hi = min(len(forward), anchor + round(window * fs) + 1)              # Step 2
    stopped = np.flatnonzero(forward[anchor + 1:hi] <= 0)
    frame = anchor + int(stopped[0]) if stopped.size else hi - 1         # Step 3
    return Event(frame, frame / fs, float(wrist_speed(markers, fs, side, fc)[frame]))


# ----------------------------------------------------------------------
# STANDSTILL METHOD
#
# What it handles: a drive thrown from a standstill, with no run-up. The
# pelvis then moves only a few centimeters before the throw, so its travel
# defines no direction: the approach direction (THROW ANCHOR METHOD) and the
# drive line (DRIVE LINE METHOD in throw_metrics.py) become noise, and with
# no final stride there is no plant step to find.
#
# Step 1. Detection: the pelvis center's mean horizontal speed over the
#         0.5 s before peak wrist speed (3D speed of the wrist-marker
#         midpoint in the lab frame), leaving out the last 0.1 s. Below
#         `threshold` (0.5 m/s) the drive is a standstill drive.
# Step 2. Forward direction: the horizontal line from the trail heel to the
#         plant heel (left to right for a right-hander) at the power pocket.
#         It replaces the approach direction wherever the hand's forward
#         speed is used: the anchor (and through it the power pocket),
#         release, and the end of the reach back search. The pocket is found
#         from the anchor, and the heel line is taken at the pocket, so the
#         two are found together: first with the heel line at peak wrist
#         speed, then again with it at the pocket found, until the pocket
#         stops moving (at most five passes).
#
# Why pelvis speed for detection: it measures the run-up directly, needs no
# key frame or direction, and is far apart in the two kinds of drive -- a
# run-up carries the pelvis at walking-to-running speed into the throw,
# while a standing thrower only shifts weight. Foot lift is not used: a
# thrower who barely lifts the plant foot on a run-up lifts it no more than
# a standing thrower shifting weight.
#
# Why 0.5 s before peak wrist speed, leaving out the last 0.1 s: long enough
# to cover the last stride of a run-up, short enough to fit recordings that
# start shortly before the throw; the last 0.1 s is left out because the
# pelvis rotates and lunges into the throw on both kinds of drive.
#
# Why the heel line: a standing backhand thrower sets the feet side-on, along
# the line of the throw, and keeps them there until release, so the line
# through the heels points along the throw and changes little between the
# pocket and release. It is used only to judge whether the hand is moving
# forward -- for the anchor, pocket, release and the end of the reach back
# search -- where a few degrees of error barely change the result.
#
# Rejected alternatives for the standstill forward direction:
#   - Pelvis travel over any window: a few centimeters of weight shift; its
#     direction varies widely from drive to drive.
#   - Hand velocity at release or at peak speed: the hand moves on a curve, so
#     its direction at any one moment points well off the line of the throw.
#   - Shoulder line at reach back: the shoulders are what several metrics
#     measure against the drive line, so the line cannot come from them.
#
# Reporting for standstill drives is in STANDSTILL DRIVES (throw_metrics.py).
# ----------------------------------------------------------------------


def standstill_speed(markers, fs, side="r", fc=12.0, before=0.5, skip=0.1):
    """Step 1 of STANDSTILL METHOD: mean horizontal pelvis speed (m/s) over
    the `before` s before peak wrist speed, leaving out the last `skip` s."""
    pelvis = _pelvis_center(markers, fs, fc)
    fastest = int(np.argmax(wrist_speed(markers, fs, side, fc)))
    lo = max(0, fastest - round(before * fs))
    hi = max(lo + 1, fastest - round(skip * fs))
    horizontal = np.gradient(pelvis[:, [0, 2]], 1.0 / fs, axis=0)
    return float(np.linalg.norm(horizontal, axis=1)[lo:hi].mean())


STANDSTILL_THRESHOLD = 0.5  # m/s; STANDSTILL METHOD, Step 1


def is_standstill(markers, fs, side="r", fc=12.0, threshold=STANDSTILL_THRESHOLD):
    """True for a standstill drive (STANDSTILL METHOD, Step 1)."""
    return standstill_speed(markers, fs, side, fc) < threshold


def heel_line(markers, fs, side, frame, fc=12.0):
    """Horizontal unit vector from the trail heel to the plant heel at `frame`."""
    p, q = ("r", "L") if side == "r" else ("L", "r")
    v = (lowpass(markers[f"{p}_calc_study"], fs, fc)[frame]
         - lowpass(markers[f"{q}_calc_study"], fs, fc)[frame])
    v[1] = 0.0
    return v / np.linalg.norm(v)


def standstill_forward(markers, fs, side="r", fc=12.0, passes=5):
    """Step 2 of STANDSTILL METHOD. Returns (direction, anchor Event, pocket Event)."""
    ref = int(np.argmax(wrist_speed(markers, fs, side, fc)))
    for _ in range(passes):
        direction = heel_line(markers, fs, side, ref, fc)
        anchor = throw_anchor(markers, fs, side, fc, direction=direction)
        pocket = max_elbow_flexion(markers, fs, side, anchor.frame, fc=fc)
        if pocket.frame == ref:
            break
        ref = pocket.frame
    return direction, anchor, pocket


# ----------------------------------------------------------------------
# PLANT METHOD -- FULL LOAD ONTO THE PLANT FOOT
#
# What it measures: the moment the thrower is fully loaded onto the plant
# foot -- the brace is set. This is the plant key frame; the drive line, the
# plant-heel metrics and every plant-step metric (including Plant to Pull
# Timing) depend on it.
#
# Why not heel strike: the plant is a bracing motion, so the meaningful
# moment is when the foot takes the body's weight, not first contact.
#
# Foot height: the mean height of the plant foot's heel marker and its fifth
# metatarsal (outer forefoot) marker -- one number for how far the whole foot
# is off the ground, whichever part of it lands first.
#
# Step 1. Final stride peak: the top of the plant foot's last descent to the
#         ground before the power pocket, followed on the foot's lowest
#         point -- the lowest of its heel, toe and fifth metatarsal markers
#         in each frame.
#         (a) Ground reference: the lowest point's minimum height from 0.1 s
#             before the power pocket to the end of the search (release, or
#             0.3 s after the pocket when there is no release). The foot is
#             "on the ground" within `contact` (3 cm) of it.
#         (b) In the 1.0 s before the power pocket, take the last
#             on-the-ground spell that begins by the power pocket, and climb
#             back from its start while the lowest point keeps rising: the
#             top of that climb is the final stride peak. With no such
#             spell, the climb starts from the lowest point in the window.
#         Searching forward from here means the plant cannot land on a
#         run-up step.
# Step 2. Loaded level: between that peak and the end of the search, take
#         the frames in which the foot is on the ground -- foot height within
#         `contact` (3 cm) of its lowest in that span. The loaded level is
#         the mean foot height over those frames.
# Step 3. Plant = first frame after the stride peak at which foot height is
#         within `tol` (2.5 mm) of the loaded level: the foot has arrived at
#         the height it holds while loaded.
# Step 4. Plant after release: the search up to release finds no plant
#         when no landing begins in the window (the foot is already on the
#         ground at the window's first frame, so the last on-the-ground
#         spell started before the window), when the foot is still
#         descending at release (see QA), or when the trail foot steps past
#         the plant foot between the landing found and release (the trail
#         heel moves ahead of the plant heel along the pelvis's direction of
#         travel over the 0.5 s before release). In the last case the
#         landing found was a run-up step: the thrower stepped through onto
#         the trail foot, and the plant foot comes down again later. In all
#         three no landing of the plant foot is found before release, so its
#         final landing is sought after release: Steps 1-3 are repeated with
#         the search extended 0.5 s past its end, and the final landing may
#         begin after the pocket. The landing is reported, and flagged as
#         after release; the metrics pipeline (NO VALID PLANT in
#         throw_metrics.py) then reports the trial as having no valid plant.
#
# Why heel and forefoot together: throwers land differently. A heel-first
# landing brings the heel down while the forefoot is still in the air; a
# forefoot-first landing does the reverse, and the heel can hover for several
# frames before it follows. Either marker alone times one style correctly and
# the other late. Their mean comes down only when the whole foot does.
#
# Why the mean on-ground height and not the lowest: a planted foot is not
# still. During the brace both markers commonly sink a further centimeter or
# two just before release, as the foot rolls and the shoe compresses. The
# lowest point then lies in that late sink, and "arrival at the lowest level"
# waits for it, well after the foot took the body's weight. The mean height
# over the whole time on the ground is the level the foot typically holds;
# a sink that lasts a few frames moves it by only a few millimeters.
#
# Why "arrives within 2.5 mm" and not the first frame on the ground: the
# 3 cm on-the-ground band is entered while the foot is still coming down.
# Arrival at the loaded level is the end of that descent. It lies where the
# signal is steep, so it is stable under small changes in noise or filtering.
#
# Why the search ends at release: nobody braces after the disc is gone. A
# thrower who pivots on the plant foot through release rotates the foot, and
# its markers can keep moving during that pivot. The search goes past
# release only when no plant is found by release (Step 4); there is then no
# brace before release for a later pivot to disturb.
#
# Why a trail foot stepping past means a run-up step: in a drive the final
# stride carries the plant foot ahead of the trail foot, and the trail foot
# stays behind it until after release. A trail foot that passes the plant
# foot before release has taken another step, so the plant foot's landing
# found before it belongs to the run-up. The pelvis's direction of travel
# just before release gives "ahead" without depending on the drive line,
# which is itself built from the plant.
#
# Why "no landing begins" is judged on the on-the-ground spell and not on
# the stride peak: a recording can start partway down the final descent.
# The climb back from the landing then stops at the recording's first frame,
# so the stride peak sits on the window's first frame even though the
# landing itself lies inside the window. Only a foot already on the ground
# at the window's first frame means the landing came before it.
#
# Why 0.5 s past the end for a plant after release: enough for the plant
# foot to finish the stride it was in at release; a landing later than that
# is a recovery step, not part of the throw.
#
# Why the ground reference starts 0.1 s before the pocket: OpenCap's
# vertical coordinate can shift by several centimeters within a recording,
# so the run-up steps can sit lower than the final landing. With the
# minimum taken over the whole 1.0 s, a final landing on the ball of the
# foot or still settling at release can then sit more than 3 cm above it,
# never count as "on the ground", and the stride peak falls back to the
# start of the window. The span from shortly before the pocket to the end
# of the search contains the brace on the plant foot (or, for a plant after
# release, the landing itself) and excludes the run-up steps; the 0.1 s
# margin keeps a brace that is already set just before the pocket inside it.
#
# Why the foot's lowest point for the stride peak: whichever part of the foot
# touches down, the lowest point reaches the ground. A thrower who lands the
# final step on the ball of the foot can keep the heel several centimeters
# above the height it had on earlier steps. Judged on the heel alone, that
# landing is never "on the ground", and the search falls back to an earlier
# step of the run-up.
#
# Why the LAST descent and not the highest heel point: some approaches lift
# the plant foot twice -- a first move forward, a pause or partial descent
# that never reaches the ground, then a second lift and the drive to plant.
# The highest point is then the first lift, and the search after it falls on
# the partial descent, with the foot still in the air.
#
# Why "spells that begin by the power pocket": after a failed brace the foot
# can lift and land again; that re-plant begins after the pocket and must
# not count as the plant. Step 4 drops this limit: it runs only when no
# plant is found by release, so there is no earlier brace to protect.
#
# Why 3 cm for "on the ground": well above marker noise on a planted foot,
# and well below the height of a foot in the air during a stride.
#
# QA (stored in Plant.method): a foot still descending faster than 0.3 m/s
# over the last 0.05 s of the search has not settled, so no loaded level
# exists yet. Up to release this triggers Step 4; if the foot is still
# descending at the end of the extended search, the plant is flagged for
# video review. A plant found after release is reported as such.
#
# Needs no floor reference: the foot is compared only with itself over a
# fraction of a second, so the method works on any recording, including
# recordings trimmed to the throw.
#
# Rejected alternatives:
#   - Heel strike: first contact, not the bracing moment.
#   - A heel-strike cross-check (heel returning to standing height): it needs
#     a floor reference, and none is reliable -- OpenCap's vertical
#     coordinate can shift by several centimeters within a recording, so
#     neither a neutral trial nor the trial's own opening stance matches the
#     floor at the moment of the throw.
#   - Heel height alone: late for a forefoot-first landing (see above).
#   - Arrival at the lowest level reached before release: waits for the late
#     sink during the brace (see above).
#   - Lowest point itself: ill-conditioned on a settled foot, and dependent
#     on the window length.
#   - Highest heel point in the 1.0 s before the pocket as the stride peak:
#     fails on a two-lift approach (see above).
#   - Stride peak on the heel alone: misses a final step landed on the ball
#     of the foot (see above).
#   - Peak plant-knee flexion: the knee is most flexed during the swing,
#     before contact.
#   - Peak vertical ground force estimated from pelvis acceleration
#     (GRF ~ m(a + g)): double differentiation amplifies marker noise too
#     much to time the peak reliably.
#   - Lowest pelvis point: whole-body rather than "onto that foot".
#
# Known limitations:
#   - A kinematic proxy for load; no force data validates it. Visual check:
#     the frame the plant foot is flat and weighted.
#   - Foot height comes from OpenCap's predicted heel and forefoot markers.
#   - A foot that never approaches the ground at all would still produce a
#     "loaded level".
# ----------------------------------------------------------------------

Plant = namedtuple("Plant", ["frame", "time", "value", "method", "stride_peak"])


def _final_stride_peak(height, pocket, end, fs, lookback=1.0, contact=0.03, latest=None):
    """Step 1 of PLANT METHOD: top of the foot's last descent to the ground.

    height: the foot's lowest point (lowest of its heel, toe and fifth
            metatarsal markers) in each frame.
    end:    last frame of the search.
    latest: last frame an on-the-ground spell may begin; the pocket if None.

    Returns (peak frame, landed): `landed` is False when no landing begins in
    the window -- the last on-the-ground spell starts at its first frame, or
    there is none (Step 4).
    """
    lo = max(0, pocket - round(lookback * fs))
    seg = height[lo:end + 1]
    ground = height[max(lo, pocket - round(0.1 * fs)):end + 1].min()        # (a)
    on_ground = seg <= ground + contact
    starts = np.flatnonzero(on_ground & ~np.r_[False, on_ground[:-1]])     # (b)
    starts = starts[starts <= (pocket if latest is None else latest) - lo]
    landed = bool(starts.size) and starts[-1] > 0
    i = int(starts[-1]) if starts.size else int(np.argmin(seg))
    while i > 0 and seg[i - 1] >= seg[i]:     # climb back up the final descent
        i -= 1
    return lo + i, landed


def foot_full_load(height, fs, peak, end, tol=0.0025, contact=0.03):
    """Steps 2-3 of PLANT METHOD on a foot-height series, searched from the
    stride peak to frame `end`.

    Returns (frame, still_descending_at_the_end_of_the_search).
    """
    if end <= peak:
        raise ValueError("the search ends before the final stride peak")
    span = height[peak:end + 1]
    level = span[span <= span.min() + contact].mean()                   # Step 2
    frame = peak + int(np.flatnonzero(span <= level + tol)[0])          # Step 3
    k = min(len(span) - 1, max(1, round(0.05 * fs)))
    return frame, (span[-1 - k] - span[-1]) * fs / k > 0.3


def _trail_foot_passes(markers, fs, side, start, end, fc=12.0):
    """Step 4 of PLANT METHOD: True if the trail heel moves ahead of the plant
    heel between frames `start` and `end`, along the pelvis's horizontal
    direction of travel over the 0.5 s before `end`."""
    if start >= end:
        return False
    p, q = ("r", "L") if side == "r" else ("L", "r")
    pelvis = _pelvis_center(markers, fs, fc)
    travel = pelvis[end] - pelvis[max(0, end - round(0.5 * fs))]
    travel[1] = 0.0
    norm = np.linalg.norm(travel)
    if norm == 0:
        return False
    lead = (lowpass(markers[f"{p}_calc_study"], fs, fc)
            - lowpass(markers[f"{q}_calc_study"], fs, fc))[start:end + 1] @ (travel / norm)
    return bool(lead.min() < 0)


def plant_full_load(markers, fs, side="r", pocket=None, lookback=1.0, tol=0.0025,
                    fc=12.0, release=None):
    """Plant key frame: full load onto the plant foot. See PLANT METHOD above.

    Parameters (defaults in brackets):
      pocket           power pocket frame; detected if not given
      lookback         seconds before the pocket to find the stride peak [1.0]
      tol              how close to the loaded level counts as arrived [0.0025 m]
      release          release frame, where the search ends unless no plant
                       is found by then (Step 4); 0.3 s after the pocket if
                       not given [None]

    Returns Plant(frame, time, value, method, stride_peak); value is the foot
    height at the plant, method the QA verdict.
    """
    p = "r" if side == "r" else "L"
    heel = lowpass(markers[f"{p}_calc_study"], fs, fc)[:, 1]
    meta = lowpass(markers[f"{p}_5meta_study"], fs, fc)[:, 1]
    toe = lowpass(markers[f"{p}_toe_study"], fs, fc)[:, 1]
    foot = (heel + meta) / 2.0
    lowest = np.minimum.reduce([heel, meta, toe])
    if pocket is None:
        pocket = max_elbow_flexion(markers, fs, side, fc=fc).frame

    end = release if release is not None else min(len(heel) - 1, pocket + round(0.3 * fs))
    peak, landed = _final_stride_peak(lowest, pocket, end, fs, lookback)   # Step 1
    frame, descending = foot_full_load(foot, fs, peak, end, tol)           # Steps 2-3

    if (descending or not landed                                           # Step 4
            or _trail_foot_passes(markers, fs, side, frame, end, fc)):
        end = min(len(heel) - 1, end + round(0.5 * fs))
        peak, _ = _final_stride_peak(lowest, pocket, end, fs, lookback, latest=end)
        frame, descending = foot_full_load(foot, fs, peak, end, tol)

    method = "full load"
    if descending:
        method = "REVIEW VIDEO: the foot was still descending at the end of the search"
    elif release is not None and frame > release:
        method = "full load, after release (the plant foot landed after the disc left the hand)"

    return Plant(frame, frame / fs, float(foot[frame]), method, peak)


# ----------------------------------------------------------------------


def report(path, side="r"):
    """Run the key-frame detectors and print a table (marker-only diagnostic)."""
    time, fs, markers = load_trc(path)
    flex = elbow_flexion(markers, fs, side)

    anchor = throw_anchor(markers, fs, side)
    pocket = max_elbow_flexion(markers, fs, side, anchor.frame)
    reach = min_elbow_flexion(markers, fs, side, anchor.frame, pocket=pocket.frame)
    release = release_frame(markers, fs, side, anchor.frame)
    plant = plant_full_load(markers, fs, side, pocket.frame, release=release.frame)

    print(f"{path}   {len(time)} frames @ {fs:g} Hz   side={side}")
    print(f"{'event':<26}{'frame':>7}{'time (s)':>11}{'value':>10}")
    print("-" * 54)
    for label, ev, unit in [
        ("reach back", reach, "deg flex"),
        ("plant (full load)", plant, "m foot Y"),
        ("power pocket", pocket, "deg flex"),
        ("[anchor] peak fwd hand spd", anchor, "m/s"),
        ("release", release, "m/s hand"),
    ]:
        print(f"{label:<26}{ev.frame:>7}{time[ev.frame]:>11.3f}{ev.value:>10.2f}  {unit}")

    ok = reach.frame < min(plant.frame, pocket.frame)
    print("\nordering (reach back before plant and pocket):",
          "OK" if ok else "*** OUT OF SEQUENCE ***")
    print(f"power pocket relative to plant: "
          f"{(time[pocket.frame] - time[plant.frame]) * 1000:+.0f} ms"
          "  (negative = pocket first, a form issue)")
    print(f"global flexion min/max: {flex.min():.1f} deg @ frame {flex.argmin()} / "
          f"{flex.max():.1f} deg @ frame {flex.argmax()}")
    print("  ^ whole-recording extremes need not be the throw's key frames -- "
          "this is why every search is windowed")


def sensitivity(path, side="r"):
    """How far do the detected frames move as the filter cutoff varies?

    Run this on every trial. If an event shifts by more than a frame or two
    across this grid, it is not a robust event and any timing metric built
    on it inherits that instability.
    """
    _, fs, markers = load_trc(path)
    print(f"{'fc (Hz)':>8}{'reach':>8}{'plant':>8}{'pocket':>8}")
    print("-" * 32)
    for fc in (8.0, 10.0, 12.0, 15.0, 20.0):
        anchor = throw_anchor(markers, fs, side, fc).frame
        pocket = max_elbow_flexion(markers, fs, side, anchor, fc=fc)
        reach = min_elbow_flexion(markers, fs, side, anchor, fc=fc, pocket=pocket.frame)
        release = release_frame(markers, fs, side, anchor, fc=fc).frame
        plant = plant_full_load(markers, fs, side, pocket.frame, fc=fc, release=release)
        print(f"{fc:>8.0f}{reach.frame:>8}{plant.frame:>8}{pocket.frame:>8}"
              f"   {plant.method}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        sys.exit("usage: python throw_events.py TRIAL.trc [r|L]")
    report(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "r")
