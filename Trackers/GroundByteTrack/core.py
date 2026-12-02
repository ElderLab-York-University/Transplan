"""Hybrid image-IoU + ground-plane ByteTrack-style multi-object tracker.

Active tracks match primarily by image-space IoU (preventing adjacent-lane and
far-field depth-jitter ID swaps), while lost tracks re-associate via a ground-
plane constant-velocity Kalman filter with size, motion-direction, and frame-exit
guards. Bottom-edge occlusion detection prevents truncated `y2` boxes from
corrupting ground velocity during partial occlusions. Every emitted row
corresponds to an observed detection rather than an extrapolated image box.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class GroundDetection:
    xy: np.ndarray             # ground-plane metres, shape (2,)
    box: np.ndarray            # original image-space xyxy, shape (4,)
    score: float
    cls: int = -1
    bottom_occluded: bool = False
    side_occluded: bool = False


@dataclass
class GroundTrack:
    track_id: int
    state: np.ndarray          # [x_m, y_m, vx_m/s, vy_m/s]
    covariance: np.ndarray
    cls: int
    hits: int
    last_frame: int
    box: np.ndarray
    score: float
    confirmed: bool
    status: str = "active"
    box_vel: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))  # (vx_px, vy1_px) per frame
    last_xy: Optional[np.ndarray] = None
    unoccluded_box: Optional[np.ndarray] = None
    last_unoccluded_frame: int = -1
    last_bottom_occluded: bool = False
    ground_unreliable: bool = False


@dataclass
class GroundByteTrackConfig:
    high_thresh: float = 0.5
    low_thresh: float = 0.1
    new_track_thresh: float = 0.6
    match_distance_m: float = 3.0
    second_match_distance_m: float = 2.0
    track_buffer: int = 90
    min_hits: int = 1
    measurement_std_m: float = 1.2
    acceleration_std_mps2: float = 3.0
    initial_speed_std_mps: float = 10.0
    class_aware: bool = True
    iou_match_thresh: float = 0.25
    active_iou_thresh: float = 0.30
    second_iou_thresh: float = 0.30
    active_max_age: int = 3
    iou_max_age: int = 15
    occlusion_noise_mult: float = 12.0
    border_margin_px: float = 14.0
    border_exit_frames: int = 3

    def __post_init__(self):
        if not 0 <= self.low_thresh < self.high_thresh <= self.new_track_thresh <= 1:
            raise ValueError("Require 0 <= GPLowThresh < GPHighThresh <= GPNewTrackThresh <= 1")
        if min(self.match_distance_m, self.second_match_distance_m,
               self.measurement_std_m, self.acceleration_std_mps2,
               self.initial_speed_std_mps) <= 0:
            raise ValueError("Distance and noise parameters must be positive")
        if self.track_buffer < 0 or self.min_hits < 1:
            raise ValueError("GPTrackBuffer must be nonnegative; GPMinHits >= 1")


def _box_iou_and_ios(a: np.ndarray, b: np.ndarray) -> tuple:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0, 0.0
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - inter
    min_area = min(area_a, area_b)
    iou = inter / union if union > 0.0 else 0.0
    ios = inter / min_area if min_area > 0.0 else 0.0
    return iou, ios


def _box_size_compatible(
    ref_box: np.ndarray,
    det_box: np.ndarray,
    ref_was_unoccluded: bool = True,
    det_occluded: bool = False,
    max_w_ratio: float = 2.5,
    max_h_ratio: float = 2.2,
    max_area_ratio: float = 5.5,
) -> bool:
    wa = max(1.0, float(ref_box[2] - ref_box[0]))
    ha = max(1.0, float(ref_box[3] - ref_box[1]))
    wb = max(1.0, float(det_box[2] - det_box[0]))
    hb = max(1.0, float(det_box[3] - det_box[1]))

    # If the track was only ever seen as a bottom-occluded roof sliver, ignore height/area ratio.
    if not ref_was_unoccluded:
        return (max(wa, wb) / min(wa, wb)) <= max_w_ratio

    # If the detection is partially occluded (emerging from a foreground vehicle's side or roof),
    # its visible width/height can be clipped smaller than the full vehicle, so only reject extreme
    # growth or tiny far-field slivers.
    if det_occluded:
        if wb > max_w_ratio * wa or hb > max_w_ratio * ha:
            return False
        if hb < 0.25 * ha:
            return False
        return True

    if max(wa, wb) / min(wa, wb) > max_w_ratio:
        return False
    if max(ha, hb) / min(ha, hb) > max_h_ratio:
        return False
    aa = wa * ha
    ab = wb * hb
    if max(aa, ab) / min(aa, ab) > max_area_ratio:
        return False
    return True


def _is_stationary(track: GroundTrack) -> bool:
    return (
        float(np.linalg.norm(track.state[2:])) < 1.5
        and float(np.linalg.norm(track.box_vel)) < 3.0
    )


def _predict_image_box(track: GroundTrack, frame: int) -> np.ndarray:
    age = max(0, frame - track.last_frame)
    if age == 0:
        return track.box
    # Geometrically damped pixel displacement so velocity does not run away during occlusions
    effective_steps = sum(0.92 ** k for k in range(min(age, 15)))
    dx = float(track.box_vel[0]) * effective_steps
    dy = float(track.box_vel[1]) * effective_steps
    return np.array(
        [track.box[0] + dx, track.box[1] + dy, track.box[2] + dx, track.box[3] + dy],
        dtype=float,
    )


def _mark_occlusions(valid_dets: list, occluders: list) -> None:
    """Flag detections whose bottom contact point or side edge is occluded by a closer box."""
    for det in valid_dets:
        det.bottom_occluded = False
        det.side_occluded = False
        x1_i, y1_i, x2_i, y2_i = det.box
        w_i = max(1.0, float(x2_i - x1_i))
        h_i = max(1.0, float(y2_i - y1_i))
        cx_i = 0.5 * float(x1_i + x2_i)
        y_gap_min = max(4.0, 0.08 * h_i)
        top_margin = max(6.0, 0.10 * h_i)
        side_margin = max(8.0, 0.08 * w_i)

        for occ in occluders:
            if occ is det:
                continue
            x1_j, y1_j, x2_j, y2_j = occ.box
            if y2_j <= y2_i + y_gap_min:
                continue
            if y2_i < y1_j - top_margin:
                continue
            # Bottom-occluded: bottom-center falls inside a closer foreground box (or >=65% of the
            # bottom edge is covered), so y2 is likely truncated upward by the foreground object.
            horiz_overlap = max(0.0, min(float(x2_i), float(x2_j)) - max(float(x1_i), float(x1_j)))
            if (x1_j <= cx_i <= x2_j) or (horiz_overlap >= 0.65 * w_i):
                det.bottom_occluded = True
            # Side-occluded: part of the box overlaps/touches the closer foreground box, but the
            # bottom contact point sits outside it on the road.
            elif (
                horiz_overlap > 0.0
                or abs(float(x2_i) - float(x1_j)) <= side_margin
                or abs(float(x1_i) - float(x2_j)) <= side_margin
            ):
                det.side_occluded = True


class GroundByteTracker:
    """Hybrid image-IoU + ground-plane ByteTrack-style multi-object tracker.

    update() must be called once per frame, including frames without detections.
    Detection scores below low_thresh are ignored. Only confirmed active tracks
    matched to a detection *this frame* are returned.
    """

    def __init__(self, config: GroundByteTrackConfig, fps: float = 30.0, image_size: Optional[tuple] = None):
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be positive")
        self.config = config
        self.dt = 1.0 / fps
        self.image_size = image_size  # Optional (width, height) for frame-exit pruning
        self.tracks: list[GroundTrack] = []
        self._last_frame: Optional[int] = None
        self._next_id = 1
        self._h = np.zeros((2, 4), dtype=float)
        self._h[0, 0] = self._h[1, 1] = 1.0
        self._r = np.eye(2) * config.measurement_std_m ** 2
        self._r_occluded = np.eye(2) * (config.measurement_std_m * config.occlusion_noise_mult) ** 2

    def _has_exited_frame(self, track: GroundTrack, frame: int) -> bool:
        if self.image_size is None:
            return False
        age = frame - track.last_frame
        if age < self.config.border_exit_frames:
            return False
        w_img, h_img = float(self.image_size[0]), float(self.image_size[1])
        m = self.config.border_margin_px
        x1, y1, x2, y2 = track.box
        vx, vy = float(track.box_vel[0]), float(track.box_vel[1])
        # Retire tracks that disappeared right at an edge while moving outward
        if x1 <= m and vx < -1.0:
            return True
        if x2 >= w_img - m and vx > 1.0:
            return True
        if y2 >= h_img - m and vy > 0.5:
            return True
        if y1 <= m and vy < -1.0:
            return True
        # Also retire if the predicted image box has completely left the frame
        pb = _predict_image_box(track, frame)
        if pb[2] <= 0.0 or pb[0] >= w_img or pb[3] <= 0.0 or pb[1] >= h_img:
            return True
        return False

    def _predict(self, track: GroundTrack, delta_frames: int) -> None:
        dt = self.dt * delta_frames
        f = np.eye(4)
        f[0, 2] = f[1, 3] = dt
        # White-noise acceleration model: Q = (G G^T) sigma_a^2.
        g = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        q = (self.config.acceleration_std_mps2 ** 2) * (g @ g.T)
        track.state = f @ track.state
        track.covariance = f @ track.covariance @ f.T + q

    def _update_box_kinematics(self, track: GroundTrack, det_box: np.ndarray, frame: int) -> None:
        dt_frames = frame - track.last_frame
        if 0 < dt_frames <= self.config.iou_max_age:
            prev_cx = 0.5 * float(track.box[0] + track.box[2])
            curr_cx = 0.5 * float(det_box[0] + det_box[2])
            # Track top edge (y1) rather than center-y because bottom occlusion crops y2, not y1
            inst_vx = (curr_cx - prev_cx) / dt_frames
            inst_vy1 = float(det_box[1] - track.box[1]) / dt_frames
            alpha = 0.45 if dt_frames == 1 else 0.25
            track.box_vel[0] = (1.0 - alpha) * track.box_vel[0] + alpha * inst_vx
            track.box_vel[1] = (1.0 - alpha) * track.box_vel[1] + alpha * inst_vy1
        elif dt_frames > self.config.iou_max_age:
            track.box_vel[:] = 0.0

    def _correct(
        self,
        track: GroundTrack,
        det: GroundDetection,
        frame: int,
        matched_by_iou: bool = False,
    ) -> None:
        meas = np.asarray(det.xy, dtype=float)
        det_box = np.asarray(det.box, dtype=float)
        cfg = self.config
        dt_frames = max(1, frame - track.last_frame)
        box_h = max(1.0, float(det_box[3] - det_box[1]))
        # Perspective scaling: grazing-angle y2 pixel noise in small far-field boxes maps
        # to proportionally larger ground-plane depth error.
        dist_noise_mult = min(3.5, max(1.0, 80.0 / box_h))

        if not det.bottom_occluded:
            innovation = meas - self._h @ track.state
            dist = float(np.linalg.norm(innovation))
            can_reanchor = track.ground_unreliable or (
                matched_by_iou
                and (track.last_bottom_occluded or dt_frames > cfg.active_max_age)
                and dist > cfg.match_distance_m
            )
            if can_reanchor:
                # Re-anchor ground position cleanly after occlusion without injecting a velocity spike
                track.state[0] = meas[0]
                track.state[1] = meas[1]
                if track.ground_unreliable:
                    track.state[2:] = 0.0
                else:
                    track.state[2:] *= 0.5
                pos_std = cfg.measurement_std_m * dist_noise_mult
                track.covariance = np.diag([
                    pos_std ** 2, pos_std ** 2,
                    cfg.initial_speed_std_mps ** 2, cfg.initial_speed_std_mps ** 2,
                ])
                track.ground_unreliable = False
                track.last_xy = meas.copy()
            else:
                # On a short-gap IoU match, a multi-meter single-frame jump is perspective/y2 jitter
                # (even 30 m/s is only 2.0 m/frame at 15 fps); heavily damp R so velocity never spikes.
                max_plausible_step = max(3.0, 32.0 * self.dt * dt_frames)
                is_glitch = matched_by_iou and dt_frames <= cfg.active_max_age and dist > max_plausible_step
                noise_mult = cfg.occlusion_noise_mult if is_glitch else dist_noise_mult
                r_eff = self._r * (noise_mult ** 2)
                s = self._h @ track.covariance @ self._h.T + r_eff
                k = np.linalg.solve(s, self._h @ track.covariance).T
                track.state = track.state + k @ innovation
                ikh = np.eye(4) - k @ self._h
                track.covariance = ikh @ track.covariance @ ikh.T + k @ r_eff @ k.T
                track.last_xy = track.state[:2].copy() if is_glitch else meas.copy()
        else:
            # Bottom edge is occluded by a foreground object: use heavily inflated noise so
            # truncated y2 never corrupts ground velocity while the track coasts smoothly.
            innovation = meas - self._h @ track.state
            s = self._h @ track.covariance @ self._h.T + self._r_occluded
            k = np.linalg.solve(s, self._h @ track.covariance).T
            track.state = track.state + k @ innovation
            ikh = np.eye(4) - k @ self._h
            track.covariance = ikh @ track.covariance @ ikh.T + k @ self._r_occluded @ k.T

        self._update_box_kinematics(track, det_box, frame)
        track.hits += 1
        track.last_frame = frame
        track.box = det_box.copy()
        track.score = det.score
        track.last_bottom_occluded = det.bottom_occluded
        if not det.bottom_occluded:
            track.last_unoccluded_frame = frame
            if not det.side_occluded:
                track.unoccluded_box = det_box.copy()
        if track.cls < 0 and det.cls >= 0:
            track.cls = det.cls
        track.confirmed = track.hits >= cfg.min_hits
        track.status = "active"

    def _new(self, det: GroundDetection, frame: int) -> GroundTrack:
        x, y = map(float, det.xy)
        cfg = self.config
        det_box = np.asarray(det.box, dtype=float).copy()
        box_h = max(1.0, float(det_box[3] - det_box[1]))
        dist_noise_mult = min(3.5, max(1.0, 80.0 / box_h))
        pos_std = cfg.measurement_std_m * (
            cfg.occlusion_noise_mult if det.bottom_occluded else dist_noise_mult
        )
        initial_cov = np.diag([
            pos_std ** 2, pos_std ** 2,
            cfg.initial_speed_std_mps ** 2, cfg.initial_speed_std_mps ** 2,
        ])
        track = GroundTrack(
            track_id=self._next_id,
            state=np.array([x, y, 0.0, 0.0]),
            covariance=initial_cov,
            cls=int(det.cls), hits=1, last_frame=frame,
            box=det_box, score=float(det.score),
            confirmed=cfg.min_hits <= 1,
            last_xy=None if det.bottom_occluded else np.array([x, y], dtype=float),
            unoccluded_box=None if (det.bottom_occluded or det.side_occluded) else det_box.copy(),
            last_unoccluded_frame=-1 if det.bottom_occluded else frame,
            last_bottom_occluded=det.bottom_occluded,
            ground_unreliable=det.bottom_occluded,
        )
        self._next_id += 1
        self.tracks.append(track)
        return track

    def _class_compatible(self, track: GroundTrack, det: GroundDetection) -> bool:
        if not self.config.class_aware:
            return True
        return track.cls < 0 or det.cls < 0 or det.cls == track.cls

    def _associate_iou(
        self,
        pool: list[GroundTrack],
        dets: list[GroundDetection],
        frame: int,
        min_iou: float,
        max_age: Optional[int] = None,
        allow_occlusion_ios: bool = True,
        allow_stationary_long_iou: bool = False,
    ):
        if not pool or not dets:
            return [], list(range(len(pool))), list(range(len(dets)))
        age_limit = self.config.iou_max_age if max_age is None else max_age
        n_t, n_d = len(pool), len(dets)
        costs = np.full((n_t, n_d), 1.0e12, dtype=float)
        valid = np.zeros((n_t, n_d), dtype=bool)

        for i, track in enumerate(pool):
            age = frame - track.last_frame
            long_stationary = False
            if age > age_limit:
                if allow_stationary_long_iou and _is_stationary(track):
                    long_stationary = True
                else:
                    continue
            if long_stationary:
                pred_box = track.unoccluded_box if track.unoccluded_box is not None else track.box
                eff_min_iou = max(min_iou, 0.45)
            else:
                pred_box = _predict_image_box(track, frame)
                eff_min_iou = min_iou
            pred_w = max(1.0, float(pred_box[2] - pred_box[0]))
            pred_h = max(1.0, float(pred_box[3] - pred_box[1]))
            for j, det in enumerate(dets):
                if not self._class_compatible(track, det):
                    continue
                iou, ios = _box_iou_and_ios(pred_box, det.box)
                overlap_score = 0.0
                if iou >= eff_min_iou:
                    overlap_score = iou
                elif (
                    not long_stationary
                    and allow_occlusion_ios
                    and (det.bottom_occluded or track.last_bottom_occluded)
                    and iou >= 0.12
                    and ios >= 0.45
                ):
                    det_w = max(1.0, float(det.box[2] - det.box[0]))
                    det_h = max(1.0, float(det.box[3] - det.box[1]))
                    w_ratio = max(pred_w, det_w) / min(pred_w, det_w)
                    top_diff = abs(float(pred_box[1] - det.box[1]))
                    if w_ratio <= 2.2 and top_diff <= 0.55 * max(pred_h, det_h):
                        overlap_score = max(iou, 0.7 * ios)

                if overlap_score > 0.0:
                    tie_break = 0.0
                    if not det.bottom_occluded and not track.ground_unreliable:
                        gdist = float(np.linalg.norm(track.state[:2] - det.xy))
                        tie_break = 0.05 * min(1.0, gdist / max(1.0, self.config.match_distance_m))
                    valid[i, j] = True
                    costs[i, j] = (1.0 - overlap_score) + tie_break

        ri, ci = linear_sum_assignment(costs)
        matches = [(int(i), int(j)) for i, j in zip(ri, ci) if valid[i, j]]
        matched_tracks = {i for i, _ in matches}
        matched_dets = {j for _, j in matches}
        return (matches, [i for i in range(n_t) if i not in matched_tracks],
                [j for j in range(n_d) if j not in matched_dets])

    def _associate_ground(
        self,
        pool: list[GroundTrack],
        dets: list[GroundDetection],
        max_dist: float,
        frame: Optional[int] = None,
    ):
        if not pool or not dets:
            return [], list(range(len(pool))), list(range(len(dets)))
        predicted = np.array([t.state[:2] for t in pool], dtype=float)
        measured = np.array([d.xy for d in dets], dtype=float)
        costs = np.linalg.norm(predicted[:, None, :] - measured[None, :, :], axis=2)
        valid = np.zeros_like(costs, dtype=bool)
        max_moving_age = max(15, int(round(2.0 / self.dt)))

        for i, track in enumerate(pool):
            if track.ground_unreliable:
                continue
            age = 1 if frame is None else max(1, frame - track.last_frame)
            ground_age = (
                age
                if frame is None or track.last_unoccluded_frame < 0
                else max(age, frame - track.last_unoccluded_frame)
            )
            speed = float(np.linalg.norm(track.state[2:]))
            stationary = _is_stationary(track)

            # Moving tracks become unreliable after >2s of blind coasting; stationary tracks
            # remain eligible across track_buffer with a tight lane-safe radius.
            if not stationary and age > max_moving_age:
                continue

            if stationary:
                eff_gate = min(max_dist, 2.2)
            else:
                speed_scale = min(1.0, speed / 6.0)
                eff_gate = min(max_dist, 2.2 + (0.15 + 0.25 * speed_scale) * ground_age)

            v_hat = track.state[2:] / speed if speed >= 2.5 else None
            ref_box = track.unoccluded_box if track.unoccluded_box is not None else track.box
            ref_unocc = track.unoccluded_box is not None
            ref_w = max(1.0, float(ref_box[2] - ref_box[0]))
            ref_cx = 0.5 * float(ref_box[0] + ref_box[2])
            last_cx = 0.5 * float(track.box[0] + track.box[2])

            for j, det in enumerate(dets):
                # Do not let a freshly unoccluded (or stationary) active track jump onto an
                # unrelated bottom-occluded detection without IoU overlap; lost tracks (age >= 2)
                # or moving already-occluded tracks may re-associate on the ground plane.
                if (
                    det.bottom_occluded
                    and age < 2
                    and not (track.last_bottom_occluded and speed >= 2.5)
                ) or costs[i, j] > eff_gate:
                    continue
                if not self._class_compatible(track, det):
                    continue
                if not _box_size_compatible(
                    ref_box,
                    det.box,
                    ref_was_unoccluded=ref_unocc,
                    det_occluded=det.side_occluded or det.bottom_occluded,
                ):
                    continue

                det_w = max(1.0, float(det.box[2] - det.box[0]))
                det_cx = 0.5 * float(det.box[0] + det.box[2])

                # A stopped vehicle cannot teleport sideways into an adjacent lane.
                if stationary and abs(det_cx - ref_cx) > 0.75 * max(ref_w, det_w):
                    continue

                # A track with clear horizontal image velocity cannot teleport backwards
                # opposite its image motion while lost.
                if age >= 2 and abs(float(track.box_vel[0])) >= 3.0:
                    dx_px = det_cx - last_cx
                    if dx_px * float(track.box_vel[0]) < 0.0 and abs(dx_px) > max(ref_w, det_w):
                        continue

                if track.last_xy is not None and age >= 2:
                    # Reject extreme blind-coasting teleports across the intersection.
                    if float(np.linalg.norm(det.xy - track.last_xy)) > 25.0:
                        continue
                    if v_hat is not None:
                        along = float(np.dot(det.xy - track.last_xy, v_hat))
                        if along < -2.0:
                            continue
                valid[i, j] = True

        matrix = np.where(valid, costs, 1.0e12)
        ri, ci = linear_sum_assignment(matrix)
        matches = [(int(i), int(j)) for i, j in zip(ri, ci) if valid[i, j]]
        matched_tracks = {i for i, _ in matches}
        matched_dets = {j for _, j in matches}
        return (matches, [i for i in range(len(pool)) if i not in matched_tracks],
                [j for j in range(len(dets)) if j not in matched_dets])

    def _associate(self, pool: list[GroundTrack], dets: list[GroundDetection],
                   max_dist: float):
        """Backwards-compatible alias for ground-plane association."""
        return self._associate_ground(pool, dets, max_dist, frame=self._last_frame)

    def update(self, detections: list[GroundDetection], frame: int) -> list[GroundTrack]:
        frame = int(frame)
        if self._last_frame is not None and frame <= self._last_frame:
            raise ValueError("Frame numbers must strictly increase")
        delta_frames = 1 if self._last_frame is None else frame - self._last_frame
        self._last_frame = frame
        cfg = self.config

        # Expire old tracks and tracks that have clearly exited the camera frame.
        self.tracks = [
            t for t in self.tracks
            if frame - t.last_frame <= cfg.track_buffer and not self._has_exited_frame(t, frame)
        ]
        for track in self.tracks:
            self._predict(track, delta_frames)
            if track.status == "active":
                track.status = "lost"

        # Do not let invalid, low-score or malformed detections enter association.
        valid_dets = [d for d in detections if
                      np.isfinite(d.score) and np.isfinite(d.xy).all() and
                      np.isfinite(d.box).all() and d.score >= cfg.low_thresh]
        high = [d for d in valid_dets if d.score >= cfg.high_thresh]
        low = [d for d in valid_dets if d.score < cfg.high_thresh]
        _mark_occlusions(valid_dets, high)

        confirmed = [t for t in self.tracks if t.confirmed]
        unconfirmed = [t for t in self.tracks if not t.confirmed]
        matched_output = []

        # Stage 1a: Image-IoU-first matching for recently active confirmed tracks.
        active_conf = [t for t in confirmed if frame - t.last_frame <= cfg.active_max_age]
        lost_conf = [t for t in confirmed if frame - t.last_frame > cfg.active_max_age]

        a_matches, rem_act_idx, rem_h1_idx = self._associate_iou(
            active_conf, high, frame, cfg.active_iou_thresh, max_age=cfg.active_max_age
        )
        for i, j in a_matches:
            t = active_conf[i]
            det = high[j]
            self._correct(t, det, frame, matched_by_iou=True)
            matched_output.append(t)

        rem_confirmed = [active_conf[i] for i in rem_act_idx] + lost_conf
        rem_high = [high[j] for j in rem_h1_idx]

        # Stage 1b: Ground-plane Kalman re-association for unmatched / longer-lost tracks.
        g_matches, rem_c2_idx, rem_h2_idx = self._associate_ground(
            rem_confirmed, rem_high, cfg.match_distance_m, frame=frame
        )
        for i, j in g_matches:
            t = rem_confirmed[i]
            self._correct(t, rem_high[j], frame, matched_by_iou=False)
            matched_output.append(t)

        rem_confirmed2 = [rem_confirmed[i] for i in rem_c2_idx]
        rem_high2 = [rem_high[j] for j in rem_h2_idx]

        # Stage 1c: Broader image-IoU fallback for short-lost / re-emerging tracks
        # (and stationary tracks re-appearing in the exact same spot after longer occlusions).
        f_matches, rem_c3_idx, rem_h3_idx = self._associate_iou(
            rem_confirmed2,
            rem_high2,
            frame,
            cfg.iou_match_thresh,
            max_age=cfg.iou_max_age,
            allow_stationary_long_iou=True,
        )
        for i, j in f_matches:
            t = rem_confirmed2[i]
            self._correct(t, rem_high2[j], frame, matched_by_iou=True)
            matched_output.append(t)

        unmatched_confirmed = [rem_confirmed2[i] for i in rem_c3_idx]
        remaining_high = [rem_high2[j] for j in rem_h3_idx]

        # Stage 2: Low-score recovery for previously ACTIVE unmatched tracks (IoU first, then ground).
        second_pool = [t for t in unmatched_confirmed if t.last_frame == frame - 1]
        s2_iou, rem_s2_t, rem_s2_d = self._associate_iou(
            second_pool, low, frame, cfg.second_iou_thresh, max_age=1
        )
        for i, j in s2_iou:
            t = second_pool[i]
            self._correct(t, low[j], frame, matched_by_iou=True)
            matched_output.append(t)

        rem_s2_pool = [second_pool[i] for i in rem_s2_t]
        rem_low = [low[j] for j in rem_s2_d]
        s2_g, _, _ = self._associate_ground(
            rem_s2_pool, rem_low, cfg.second_match_distance_m, frame=frame
        )
        for i, j in s2_g:
            t = rem_s2_pool[i]
            self._correct(t, rem_low[j], frame, matched_by_iou=False)
            matched_output.append(t)

        # Stage 3: Confirm pending (unconfirmed) tracks (IoU first, then ground).
        p_iou, rem_p1_idx, rem_hp1_idx = self._associate_iou(
            unconfirmed, remaining_high, frame, cfg.iou_match_thresh, max_age=cfg.active_max_age
        )
        for i, j in p_iou:
            t = unconfirmed[i]
            self._correct(t, remaining_high[j], frame, matched_by_iou=False)
            if t.confirmed:
                matched_output.append(t)

        rem_pending = [unconfirmed[i] for i in rem_p1_idx]
        rem_high3 = [remaining_high[j] for j in rem_hp1_idx]
        p_g, rem_p2_idx, rem_hp2_idx = self._associate_ground(
            rem_pending, rem_high3, cfg.match_distance_m, frame=frame
        )
        for i, j in p_g:
            t = rem_pending[i]
            self._correct(t, rem_high3[j], frame, matched_by_iou=False)
            if t.confirmed:
                matched_output.append(t)

        # ByteTrack drops unmatched unconfirmed tracks immediately.
        pending_to_drop = {rem_pending[i].track_id for i in rem_p2_idx}
        for j in rem_hp2_idx:
            det = rem_high3[j]
            if det.score >= cfg.new_track_thresh:
                t = self._new(det, frame)
                if t.confirmed:
                    matched_output.append(t)

        self.tracks = [t for t in self.tracks
                       if t.track_id not in pending_to_drop and
                       frame - t.last_frame <= cfg.track_buffer]
        return matched_output
