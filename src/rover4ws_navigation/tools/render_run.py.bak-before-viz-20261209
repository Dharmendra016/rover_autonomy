#!/usr/bin/env python3
"""
Turn a run folder written by run_recorder into:
  run.mp4      "what the rover sees and thinks" video (MPEG-4, plays in VLC / most players)
  route.png    after-run map: driven path coloured by time, planned routes dashed,
               obstacles the rover saw in grey, places where it was held up in red
  summary.txt / summary.json

    python3 render_run.py ~/rover_runs/runs/latest [--fps 5] [--no-video]

Video layout (1280 x 720):
  +-----------------------------------+--------------------+
  | camera + drivable (green) /       | top-down map,      |
  | obstacle (red-brown) + detections | heading up         |
  +-------------+-------------+-------+--------------------+
  | raw camera  | depth (m)   | HUD                        |
  +-------------+-------------+----------------------------+
"""
import argparse
import bisect
import json
import math
import os

import cv2
import numpy as np

LIMITER = {0: 'free', 1: 'BRAKING: free space', 2: 'SLOW: person', 3: 'STOP: map/pose stale', 4: 'goal approach'}
C_FREE, C_OCC, C_UNK = (150, 200, 150), (40, 60, 150), (45, 45, 45)       # BGR
FOOT = (0.44, 0.36)


def load(run, name):
    p = os.path.join(run, name)
    if not os.path.exists(p):
        return []
    out = []
    with open(p) as f:
        for ln in f:
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                pass
    return out


class Series:
    """rows sorted by 't'; at(t) = latest row with t' <= t (or the first)."""
    def __init__(self, rows):
        self.rows = sorted(rows, key=lambda r: r['t'])
        self.ts = [r['t'] for r in self.rows]

    def at(self, t, max_age=None):
        if not self.rows:
            return None
        i = bisect.bisect_right(self.ts, t) - 1
        if i < 0:
            return None
        if max_age is not None and t - self.ts[i] > max_age:
            return None
        return self.rows[i]


def put(img, text, org, scale=0.5, col=(255, 255, 255), th=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def fit(img, w, h):
    if img is None:
        out = np.full((h, w, 3), 30, np.uint8)
        put(out, 'no image', (w // 2 - 40, h // 2))
        return out
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


class Renderer:
    def __init__(self, run):
        self.run = run
        self.tel = Series(load(run, 'telemetry.jsonl'))
        self.frames = Series([r for r in load(run, 'frames.jsonl')])
        self.maps = Series(load(run, 'maps.jsonl'))
        self.fans = Series(load(run, 'freespace.jsonl'))
        self.plans = Series(load(run, 'plans.jsonl'))
        self.objs = {r['key']: r['objects'] for r in load(run, 'objects.jsonl')}
        self.events = load(run, 'events.jsonl')
        self.map_cache = (None, None)
        ts = self.tel.ts or self.frames.ts
        self.t0, self.t1 = (ts[0], ts[-1]) if ts else (0, 0)
        goals = [e for e in self.events if e['event'] == 'nav_goal']
        self.nav_active = []           # (t_start, t_end) while a goal was executing
        open_t = None
        for e in goals:
            if e['status'] in ('accepted', 'executing') and open_t is None:
                open_t = e['t']
            elif e['status'] in ('succeeded', 'canceled', 'aborted') and open_t is not None:
                self.nav_active.append((open_t, e['t']))
                open_t = None
        if open_t is not None:
            self.nav_active.append((open_t, self.t1))
        self.trail = [(r['t'], r['pose']) for r in self.tel.rows if r.get('pose')]

    def active(self, t):
        return any(a <= t <= b for a, b in self.nav_active)

    def img(self, rel, flags=cv2.IMREAD_COLOR):
        if not rel:
            return None
        p = os.path.join(self.run, rel)
        return cv2.imread(p, flags) if os.path.exists(p) else None

    # ------------------------------------------------------------------ panels
    def camera_panel(self, fr, w, h):
        cam = self.img(fr.get('cam')) if fr else None
        if cam is None:
            return fit(None, w, h), None
        raw = cam.copy()
        lbl = self.img(fr['cam'].replace('_cam.jpg', '_lbl.png'), cv2.IMREAD_UNCHANGED)
        if lbl is not None:
            L = cv2.resize(lbl, (cam.shape[1], cam.shape[0]), interpolation=cv2.INTER_NEAREST)
            over = cam.copy()
            over[L == 1] = (60, 200, 60)
            over[L == 2] = (40, 60, 170)
            m = (L > 0)[..., None]
            cam = np.where(m, cv2.addWeighted(cam, 0.55, over, 0.45, 0), cam)
        for o in self.objs.get(fr.get('key'), []):
            if o.get('box'):
                x1, y1, x2, y2 = o['box']
                person = o['cls'] in ('person', 'dog', 'cat', 'horse', 'cow', 'bicycle', 'motorcycle', 'car')
                col = (0, 140, 255) if person else (0, 220, 220)
                cv2.rectangle(cam, (x1, y1), (x2, y2), col, 2)
                d = math.hypot(o['xyz'][0], o['xyz'][1])
                put(cam, f"{o['cls']} {d:.1f} m", (x1 + 2, max(14, y1 - 4)), 0.5, col)
        nv = (self.tel.at(fr['t']) or {}).get('navs') if fr.get('t') else None
        if nv and nv.get('h') is not None:
            # chosen direction as an arrow from the bottom centre (pinhole f=330 on 640x360)
            H_, W_ = cam.shape[:2]
            hr = math.radians(nv['h'])
            col = {'DRIVE': (60, 255, 60), 'TURN': (0, 220, 255), 'BACKUP': (255, 160, 60)}.get(nv.get('mode'), (200, 200, 200))
            base = (W_ // 2, H_ - 8)
            if abs(hr) < math.radians(42):
                tip = (int(W_ / 2 - 330.0 * math.tan(hr) * W_ / 640.0), int(H_ * 0.62))
            else:
                tip = (int(W_ / 2 - math.copysign(W_ * 0.45, hr)), H_ - 40)
            cv2.arrowedLine(cam, base, tip, (0, 0, 0), 9, tipLength=0.18)
            cv2.arrowedLine(cam, base, tip, col, 5, tipLength=0.18)
            put(cam, f"{nv.get('mode', '')}: {nv.get('why', '')}", (8, H_ - 14), 0.55, col, 2)
        return fit(cam, w, h), raw

    def depth_panel(self, fr, w, h, max_m=4.0):
        d = self.img(fr.get('depth') if fr else None, cv2.IMREAD_UNCHANGED)
        if d is None:
            return fit(None, w, h)
        z = d.astype(np.float32) / 1000.0
        col = cv2.applyColorMap((np.clip(z / max_m, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        col[z <= 0] = 0
        out = fit(col, w, h)
        put(out, f'depth 0-{max_m:.0f} m', (8, 20), 0.5)
        return out

    def map_img(self, row):
        if self.map_cache[0] == row['file']:
            return self.map_cache[1]
        g = self.img(row['file'], cv2.IMREAD_UNCHANGED)
        if g is None:
            return None
        col = np.empty(g.shape + (3,), np.uint8)
        col[:] = C_UNK
        col[g == 0] = C_FREE
        col[(g >= 50) & (g <= 100)] = C_OCC
        self.map_cache = (row['file'], col)
        return col

    def map_panel(self, t, P, view=8.0):
        out = np.full((P, P, 3), C_UNK, np.uint8)
        tel = self.tel.at(t)
        pose = tel.get('pose') if tel else None
        if not pose:
            put(out, 'no pose yet', (P // 2 - 50, P // 2))
            return out
        rx, ry, ryaw = pose
        k = P / view
        cx, cy = P / 2, P * 0.72
        c, s = math.cos(ryaw), math.sin(ryaw)

        def to_px(x, y):
            dx, dy = x - rx, y - ry
            fwd, left = c * dx + s * dy, -s * dx + c * dy
            return cx - left * k, cy - fwd * k

        def poly(pts):
            return np.array([to_px(x, y) for x, y in pts], np.float32).reshape(-1, 1, 2)

        mrow = self.maps.at(t)
        if mrow:
            g = self.map_img(mrow)
            if g is not None:
                res, (ox, oy) = mrow['res'], mrow['origin']
                # pixel (i, j) -> odom (ox + (i + .5) res, oy + (j + .5) res) -> panel
                # affine from three pixel -> panel correspondences
                src = np.float32([[0, 0], [1, 0], [0, 1]])
                dst = np.float32([to_px(ox + (i + 0.5) * res, oy + (j + 0.5) * res) for i, j in src])
                M = cv2.getAffineTransform(src, dst)
                out = cv2.warpAffine(g, M, (P, P), flags=cv2.INTER_NEAREST, borderValue=C_UNK)
        # 1 m grid rings around the rover
        for r in (1, 2, 3, 4):
            cv2.circle(out, (int(cx), int(cy)), int(r * k), (70, 70, 70), 1, cv2.LINE_AA)
            put(out, f'{r} m', (int(cx + r * k * 0.7), int(cy - r * k * 0.7)), 0.35, (160, 160, 160))
        fan = self.fans.at(t, max_age=1.0)
        if fan and fan.get('poly') and fan.get('pose'):
            fx, fy, fyaw = fan['pose']
            fc, fs = math.cos(fyaw), math.sin(fyaw)
            pts = [(fx + fc * x - fs * y, fy + fs * x + fc * y) for x, y in fan['poly']]
            cv2.polylines(out, [poly(pts).astype(np.int32)], True, (90, 255, 90), 1, cv2.LINE_AA)
        trail = [p for tt, p in self.trail if tt <= t]
        if len(trail) > 1:
            cv2.polylines(out, [poly([(p[0], p[1]) for p in trail[-600:]]).astype(np.int32)], False,
                          (0, 220, 255), 2, cv2.LINE_AA)
        plan = self.plans.at(t, max_age=3.0)
        if plan and len(plan['pts']) > 1:
            pp = poly(plan['pts']).astype(np.int32)
            cv2.polylines(out, [pp], False, (255, 200, 0), 2, cv2.LINE_AA)
            gx, gy = pp[-1, 0]
            cv2.drawMarker(out, (int(gx), int(gy)), (255, 0, 255), cv2.MARKER_STAR, 18, 2)
        # governor: free distance along the current arc
        gov = tel.get('gov')
        if gov and gov[0] > 0:
            y_end = cy - (FOOT[0] + gov[0]) * k
            cv2.line(out, (int(cx), int(cy - FOOT[0] * k)), (int(cx), int(y_end)), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.line(out, (int(cx - 8), int(y_end)), (int(cx + 8), int(y_end)), (255, 255, 255), 2)
        for o in self.objs.get((self.frames.at(t) or {}).get('key'), []):
            ox_, oy_ = o['xyz'][0], o['xyz'][1]
            px = (rx + c * ox_ - s * oy_, ry + s * ox_ + c * oy_)
            cv2.circle(out, tuple(int(v) for v in to_px(*px)), 6, (0, 140, 255), -1)
        nv = tel.get('navs')
        if nv and nv.get('h') is not None:
            hr = math.radians(nv['h'])
            L = max(0.5, min(nv.get('f') or 1.5, 3.0)) * k
            cv2.arrowedLine(out, (int(cx), int(cy)), (int(cx - L * math.sin(hr)), int(cy - L * math.cos(hr))),
                            (60, 255, 60), 4, tipLength=0.2)
        fl, fw = FOOT
        cv2.rectangle(out, (int(cx - fw * k), int(cy - fl * k)), (int(cx + fw * k), int(cy + fl * k)), (255, 255, 255), 2)
        cv2.arrowedLine(out, (int(cx), int(cy)), (int(cx), int(cy - fl * k)), (255, 255, 255), 2, tipLength=0.4)
        put(out, 'MAP (heading up)  green=known free  red=obstacle  grey=unknown', (6, 16), 0.4)
        put(out, 'yellow=driven  blue=plan  green line=camera free-space', (6, 32), 0.4)
        return out

    def hud(self, t, w, h):
        out = np.full((h, w, 3), 18, np.uint8)
        tel = self.tel.at(t) or {}
        rows = []
        mode = 'AUTONOMOUS' if self.active(t) else 'IDLE'
        saf = tel.get('safety', '-')
        if saf not in ('GO', '-'):
            mode = saf
        dt = t - self.t0
        rows.append((f'T+{int(dt // 60):02d}:{dt % 60:04.1f}', (255, 255, 255), 0.8))
        rows.append((f'Mode: {mode}', (90, 255, 90) if mode == 'AUTONOMOUS' else (0, 200, 255), 0.6))
        v = tel.get('v', [0, 0])
        pose = tel.get('pose') or [0, 0, 0]
        rows.append((f'Speed {v[0]:+.2f} m/s   turn {math.degrees(v[1]):+.0f} deg/s', (255, 255, 255), 0.5))
        rows.append((f'Hdg {math.degrees(pose[2]) % 360:05.1f}   pos {pose[0]:+.1f}, {pose[1]:+.1f} m', (255, 255, 255), 0.5))
        nav = tel.get('nav')
        if nav and self.active(t):
            rows.append((f"To go {nav['to_go']:.1f} m   recoveries {nav['recov']}", (255, 255, 255), 0.5))
        gov = tel.get('gov')
        if gov:
            lim = LIMITER.get(int(gov[5]), '?')
            rows.append((f'Governor: {lim}', (90, 255, 90) if gov[5] == 0 else (0, 180, 255), 0.5))
            if gov[0] >= 0:
                rows.append((f'  free ahead {gov[0]:.2f} m -> v_safe {gov[1]:.2f}', (200, 200, 200), 0.45))
            rows.append((f'  asked {gov[3]:+.2f}  sent {gov[4]:+.2f} m/s', (200, 200, 200), 0.45))
        nv = tel.get('navs')
        if nv:
            col = {'DRIVE': (90, 255, 90), 'TURN': (0, 220, 255), 'BACKUP': (255, 160, 60)}.get(nv.get('mode'), (200, 200, 200))
            rows.append((f"Navigator: {nv.get('mode', '-')}  {nv.get('why', '')}", col, 0.5))
            rows.append((f"  direction {nv.get('h', '-')} deg (goal side {nv.get('alpha', '-')} deg), free {nv.get('f', '-')} m",
                         (200, 200, 200), 0.45))
        drv = tel.get('drive')
        if drv and len(drv) >= 7:
            rows.append((f'Motors: w asked {drv[1]:+.2f} gyro {drv[2]:+.2f} rad/s  PWM {int(drv[4])}/{int(drv[5])}',
                         (200, 200, 200), 0.45))
        imu = tel.get('imu')
        if imu:
            rows.append((f'IMU yaw rate {imu[0]:+.3f}  roll {imu[1]:+.1f}  pitch {imu[2]:+.1f}', (200, 200, 200), 0.45))
        fitv = tel.get('fit')
        if fitv and len(fitv) >= 6:
            rows.append((f'floor fit {fitv[2]:.2f}  cam tilt corr {math.degrees(fitv[4]):+.1f} deg', (200, 200, 200), 0.45))
        y = 28
        for text, col, sc in rows:
            put(out, text, (10, y), sc, col)
            y += int(34 * sc + 6)
        return out

    # ------------------------------------------------------------------ outputs
    def video(self, path, fps):
        W, H = 1280, 720
        # MP4 (mp4v): OpenCV's FFmpeg on the Jetson has no VP9 encoder, but VideoWriter('VP90')
        # still reported isOpened() and wrote 0-byte run.webm files (2026-12-03)
        path = os.path.splitext(path)[0] + '.mp4'
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
        n = 0
        t = self.t0
        while t <= self.t1:
            fr = self.frames.at(t, max_age=2.0)
            frame = np.zeros((H, W, 3), np.uint8)
            main, raw = self.camera_panel(fr, 800, 450)
            frame[:450, :800] = main
            frame[:450, 800:] = cv2.resize(self.map_panel(t, 480), (480, 450))
            frame[450:, :320] = fit(raw, 320, 270) if raw is not None else fit(None, 320, 270)
            frame[450:, 320:640] = self.depth_panel(fr, 320, 270)
            frame[450:, 640:] = self.hud(t, 640, 270)
            put(frame, 'DRIVABLE GROUND (green) / OBSTACLE (red)', (8, 20), 0.5)
            if not self.frames.rows:
                frame[:450, :800] = 30
                frame[450:, :640] = 30
                put(frame, 'simulation / no camera recorded', (230, 225), 0.7, (200, 200, 200), 1)
            elif fr is None:
                put(frame, 'camera stale', (330, 225), 0.8, (0, 0, 255), 2)
            put(frame, 'CAMERA', (8, 468), 0.45)
            vw.write(frame)
            n += 1
            t += 1.0 / fps
        vw.release()
        return path, n

    def route_png(self, path, S=900):
        tr = [(t, p) for t, p in self.trail]
        if len(tr) < 2:
            return None
        xs = [p[0] for _, p in tr]
        ys = [p[1] for _, p in tr]
        occ_pts = []
        for m in self.maps.rows[::4]:            # obstacles seen during the run
            g = self.img(m['file'], cv2.IMREAD_UNCHANGED)
            if g is None:
                continue
            j, i = np.nonzero((g >= 50) & (g <= 100))
            occ_pts.append(np.c_[m['origin'][0] + (i + 0.5) * m['res'], m['origin'][1] + (j + 0.5) * m['res']])
        occ = np.unique(np.round(np.vstack(occ_pts) / 0.05).astype(int), axis=0) * 0.05 if occ_pts else np.zeros((0, 2))
        plans = self.plans.rows
        allx = xs + [q[0] for r in plans for q in r['pts']]
        ally = ys + [q[1] for r in plans for q in r['pts']]
        x0, x1 = min(allx) - 1.5, max(allx) + 1.5
        y0, y1 = min(ally) - 1.5, max(ally) + 1.5
        span = max(x1 - x0, y1 - y0)
        k = (S - 80) / span
        img = np.full((S, S, 3), 255, np.uint8)

        def px(x, y):    # x forward(start) to the right? keep map convention: x right, y up
            return int(40 + (x - x0) * k), int(S - 40 - (y - y0) * k)

        for x, y in occ:
            if x0 <= x <= x0 + span and y0 <= y <= y0 + span:
                cv2.rectangle(img, px(x, y), px(x + 0.05, y + 0.05), (150, 150, 150), -1)
        def dashed(pts_m, col, th, dash=0.15):
            # walk the polyline in metres, drawing every other `dash` segment
            P = np.array(pts_m, float)
            seg = np.hypot(*np.diff(P, axis=0).T)
            s_all = np.r_[0, np.cumsum(seg)]
            if s_all[-1] <= 0:
                return
            ss = np.arange(0, s_all[-1], dash)
            Q = np.c_[np.interp(ss, s_all, P[:, 0]), np.interp(ss, s_all, P[:, 1])]
            for a in range(0, len(Q) - 1, 2):
                cv2.line(img, px(*Q[a]), px(*Q[a + 1]), col, th, cv2.LINE_AA)

        # planned routes: a sample over the run (light), the first one (dark)
        for r in plans[::max(1, len(plans) // 8)]:
            dashed(r['pts'], (240, 200, 150), 1)
        if plans:
            dashed(plans[0]['pts'], (200, 110, 30), 2)
        tmin, tmax = tr[0][0], tr[-1][0]
        for (ta, pa), (_, pb) in zip(tr, tr[1:]):
            c = cv2.applyColorMap(np.uint8([[int(255 * (ta - tmin) / max(1e-6, tmax - tmin))]]), cv2.COLORMAP_VIRIDIS)[0, 0]
            cv2.line(img, px(pa[0], pa[1]), px(pb[0], pb[1]), tuple(int(v) for v in c), 3, cv2.LINE_AA)
        for hx, hy in self.held_spots():
            cv2.circle(img, px(hx, hy), 7, (0, 0, 230), 2)
        if plans:
            cv2.drawMarker(img, px(*plans[-1]['pts'][-1]), (255, 0, 255), cv2.MARKER_STAR, 22, 2)
        cv2.circle(img, px(xs[0], ys[0]), 6, (0, 160, 0), -1)
        # 1 m scale bar
        cv2.line(img, (40, S - 20), (40 + int(k), S - 20), (0, 0, 0), 2)
        put(img, '1 m', (44 + int(k), S - 15), 0.45, (0, 0, 0))
        legend = ['driven path: colour = time (purple start -> yellow end)',
                  'blue dashed dark: first plan, light: later replans', 'grey: obstacles the rover saw', 'red circles: held up (stopped > 1 s during a goal)',
                  'green dot: start   magenta star: goal']
        for i, l in enumerate(legend):
            cv2.putText(img, l, (10, 18 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(path, img)
        return path

    def held_spots(self, v_stop=0.03, min_s=1.0):
        spots, start = [], None
        for r in self.tel.rows:
            v = abs((r.get('v') or [0, 0])[0])
            w = abs((r.get('v') or [0, 0])[1])
            held = self.active(r['t']) and v < v_stop and w < 0.1 and r.get('pose')
            if held and start is None:
                start = r
            elif not held and start is not None:
                if r['t'] - start['t'] >= min_s:
                    spots.append(start['pose'][:2])
                start = None
        return spots

    def summary(self):
        rows = self.tel.rows
        S = {'run': os.path.basename(os.path.realpath(self.run)), 'duration_s': round(self.t1 - self.t0, 1)}
        dist = 0.0
        for a, b in zip(self.trail, self.trail[1:]):
            dist += math.hypot(b[1][0] - a[1][0], b[1][1] - a[1][1])
        S['distance_m'] = round(dist, 2)
        act = [r for r in rows if self.active(r['t'])]
        vs = [abs((r.get('v') or [0])[0]) for r in act]
        S['goals'] = [e['status'] for e in self.events if e['event'] == 'nav_goal' and e['status'] in ('succeeded', 'aborted', 'canceled')]
        S['autonomous_s'] = round(sum(b - a for a, b in self.nav_active), 1)
        if vs:
            S['mean_speed_during_goals'] = round(sum(vs) / len(vs), 3)
            S['max_speed'] = round(max(vs), 3)
        S['held_up_spots'] = len(self.held_spots())
        lim = {}
        for r in act:
            if r.get('gov'):
                name = LIMITER.get(int(r['gov'][5]), '?')
                lim[name] = lim.get(name, 0) + 1
        tot = max(1, sum(lim.values()))
        S['governor_share'] = {k: f'{100 * v / tot:.0f}%' for k, v in sorted(lim.items(), key=lambda kv: -kv[1])}
        S['safety_events'] = [e['state'] for e in self.events if e['event'] == 'safety']
        S['camera_frames'] = len(self.frames.rows)
        if len(self.frames.ts) > 1:
            gaps = np.diff(self.frames.ts)
            S['perception_hz'] = round(1.0 / float(np.median(gaps)), 1)
            S['perception_gaps_over_1s'] = int((gaps > 1.0).sum())
        rec = [r.get('nav', {}).get('recov', 0) for r in act]
        S['recoveries'] = max(rec) if rec else 0
        return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run', nargs='?', default=os.path.expanduser('~/rover_runs/runs/latest'))
    ap.add_argument('--fps', type=float, default=5.0)
    ap.add_argument('--no-video', action='store_true')
    a = ap.parse_args()
    run = os.path.realpath(a.run)
    R = Renderer(run)
    if not R.tel.rows and not R.frames.rows:
        print(f'{run}: nothing recorded')
        return
    S = R.summary()
    with open(os.path.join(run, 'summary.json'), 'w') as f:
        json.dump(S, f, indent=1)
    with open(os.path.join(run, 'summary.txt'), 'w') as f:
        for k, v in S.items():
            f.write(f'{k}: {v}\n')
    print('\n'.join(f'{k}: {v}' for k, v in S.items()))
    rp = R.route_png(os.path.join(run, 'route.png'))
    if rp:
        print('route map:', rp)
    if not a.no_video:
        vp, n = R.video(os.path.join(run, 'run.mp4'), a.fps)
        print(f'video: {vp} ({n} frames, {n / a.fps:.0f} s)')


if __name__ == '__main__':
    main()
