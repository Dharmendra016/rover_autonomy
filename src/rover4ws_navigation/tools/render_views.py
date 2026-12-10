#!/usr/bin/env python3
"""
Analysis / presentation videos of one navigation run (2026-12-09), from the folder run_recorder
wrote (~/rover_runs/runs/<time>). One video per view, plus all views in one:

  videos/1_camera.mp4      what the rover's camera saw
  videos/2_drivable.mp4    drivable (green) / not drivable (red) per pixel, people/vehicles boxed
  videos/3_map_goal.mp4    the occupancy map it built (top-down, north up), the goal, its track
  videos/4_planning.mp4    global path (A*, Nav2 Smac 2D) + the local planner's candidates and
                           its choice: pvc_navigator's 72 scored headings + tried arcs, or MPPI's
                           sampled rollouts + optimal trajectory when the run used planner:=mppi
  videos/5_combined.mp4    the four views 2 x 2 (1920 x 1080)
  videos/README.txt        what the colours mean

H.264 MP4 (plays in PowerPoint, browsers, phones) when GStreamer's openh264enc is available,
otherwise MPEG-4 Part 2 (VLC).

  python3 render_views.py ~/rover_runs/runs/latest            # only while goals were active
  python3 render_views.py RUN --all                           # the whole run
  python3 render_views.py RUN --fps 10 --views camera,planning,combined
"""
import argparse
import math
import os
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from render_run import FOOT, Renderer, Series, load, put  # noqa: E402

W, H = 1280, 720
C_UNK = (45, 45, 45)
C_DRIVEN = (110, 170, 110)
C_SEEN = (150, 205, 150)
C_OCC = (50, 50, 200)
MODE_COL = {'DRIVE': (90, 255, 90), 'TURN': (0, 220, 255), 'BACKUP': (255, 160, 60), 'WAIT': (80, 80, 255)}
VIEWS = ['camera', 'drivable', 'map', 'planning', 'combined']
FILES = {'camera': '1_camera.mp4', 'drivable': '2_drivable.mp4', 'map': '3_map_goal.mp4',
         'planning': '4_planning.mp4', 'combined': '5_combined.mp4'}


def title_bar(img, text, sub=None, stats=None):
    cv2.rectangle(img, (0, 0), (img.shape[1], 34 if sub is None else 56), (15, 15, 15), -1)
    put(img, text, (12, 25), 0.75, (255, 255, 255), 2)
    if sub:
        put(img, sub, (12, 48), 0.5, (190, 190, 190))
    if stats:
        put_right(img, stats, img.shape[1] - 10, 24, 0.5, (120, 230, 255))


def put_right(img, text, x_right, y, sc, col):
    w = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, sc, 1)[0][0]
    put(img, text, (x_right - w, y), sc, col)


def ramp(x):
    """0..1 -> BGR (dark blue -> cyan -> yellow), for candidate scores."""
    x = float(np.clip(x, 0, 1))
    c = cv2.applyColorMap(np.uint8([[int(40 + 215 * x)]]), cv2.COLORMAP_VIRIDIS)[0, 0]
    return int(c[0]), int(c[1]), int(c[2])


class Views(Renderer):
    def __init__(self, run):
        super().__init__(run)
        self.cands = Series(load(run, 'candidates.jsonl'))
        self.mppi = Series(load(run, 'mppi.jsonl'))
        self.navpath = Series(load(run, 'navpath.jsonl'))
        self.local = 'MPPI' if self.mppi.rows else 'direction selection'
        self.fps = 10.0
        self.map_cache2 = (None, None)
        # goal per active segment: navigator's goal (odom) or the end of the global path
        self.segments = []
        for k, (a, b) in enumerate(self.nav_active):
            st = next((e['status'] for e in self.events if e['event'] == 'nav_goal' and abs(e['t'] - b) < 0.05
                       and e['status'] in ('succeeded', 'aborted', 'canceled')), 'running at the end')
            self.segments.append((a, b, st))

    # ------------------------------------------------------------------ helpers
    def goal_at(self, t):
        c = self.cands.at(t, max_age=5.0)
        if c and c.get('goal'):
            return tuple(c['goal'])
        p = self.plans.at(t, max_age=5.0)
        if p and p['pts'] and self.active(t):
            return tuple(p['pts'][-1])
        return None

    def color_map(self, row):
        if self.map_cache2[0] == row['file']:
            return self.map_cache2[1]
        g = self.img(row['file'], cv2.IMREAD_UNCHANGED)
        if g is None:
            return None
        col = np.empty(g.shape + (3,), np.uint8)
        col[:] = C_UNK
        col[g == 0] = C_DRIVEN
        col[(g > 0) & (g < 50)] = C_SEEN
        col[(g >= 50) & (g <= 100)] = C_OCC
        self.map_cache2 = (row['file'], col)
        return col

    def status_line(self, t):
        tel = self.tel.at(t) or {}
        nv = tel.get('navs') or {}
        v = tel.get('v', [0, 0])
        dt = t - self.t0
        seg = next((k for k, (a, b, _) in enumerate(self.segments) if a - 3 <= t <= b + 3), None)
        g = f'goal {seg + 1}' if seg is not None else 'no goal'
        saf = tel.get('safety', '')
        s = f'T+{int(dt // 60):02d}:{dt % 60:04.1f}  {g}  {nv.get("mode", "-")}: {nv.get("why", "") or ""}'
        s2 = f'speed {v[0]:+.2f} m/s  turn {math.degrees(v[1]):+.0f} deg/s' + (f'  SAFETY {saf}' if saf not in ('', 'GO') else '')
        return s, s2, MODE_COL.get(nv.get('mode'), (220, 220, 220))

    def stats(self, t, fps):
        """'camera 15 fps | perception 7.3 fps (0.45 s) | map 10 Hz | planner 10 Hz | CPU 60% GPU 40% 52C'"""
        tel = self.tel.at(t) or {}
        hz, sysd = tel.get('hz'), tel.get('sys') or {}
        parts = []
        if hz:
            if hz.get('cam'):
                parts.append(f"camera {hz['cam']:.0f} fps")
            pl = f" ({hz['perc_lat']:.2f} s late)" if hz.get('perc_lat') is not None else ''
            if hz.get('perc') or hz.get('cam'):          # (the simulator has no camera / depth)
                parts.append(f"perception {hz.get('perc', 0):.1f} fps{pl}")
            parts.append(f"map {hz.get('map', 0):.0f} Hz")
            if hz.get('nav'):
                parts.append(f"planner {hz['nav']:.0f} Hz")
        else:                                  # older recordings: perception rate from saved frames
            n = sum(1 for x in self.frames.ts[max(0, self._idx(self.frames.ts, t - 2.0)):self._idx(self.frames.ts, t)])
            parts.append(f'perception {n / 2.0:.1f} fps')
        if sysd:
            parts.append(' '.join(f'{k.upper()} {v}%' if k != 'temp' else f'{v}C' for k, v in sysd.items()))
        parts.append(f'video {fps:g} fps')
        return '  |  '.join(parts)

    def stats_panel(self, img, t, lx):
        y = H - 50 - 20 * 6
        put(img, 'RATES', (lx, y), 0.5, (120, 230, 255))
        for part in self.stats(t, self.fps).split('  |  '):
            y += 20
            put(img, '  ' + part, (lx, y), 0.47, (120, 230, 255))

    @staticmethod
    def _idx(ts, t):
        import bisect
        return bisect.bisect_right(ts, t)

    def footer(self, img, t):
        s, s2, col = self.status_line(t)
        h = img.shape[0]
        cv2.rectangle(img, (0, h - 30), (img.shape[1], h), (15, 15, 15), -1)
        put(img, s, (10, h - 9), 0.55, col)
        put(img, s2, (img.shape[1] - 470, h - 9), 0.5, (220, 220, 220))

    def frame_at(self, t):
        return self.frames.at(t, max_age=2.0)

    def no_camera(self, img, fr):
        if not self.frames.rows:
            put(img, 'no camera in this recording (simulation)', (W // 2 - 260, H // 2), 0.8, (200, 200, 200), 2)
        elif fr is None:
            put(img, 'camera stale (no new image)', (W // 2 - 200, H // 2), 0.9, (0, 0, 255), 2)

    # ------------------------------------------------------------------ 1 camera
    def v_camera(self, t):
        fr = self.frame_at(t)
        cam = self.img(fr.get('cam')) if fr else None
        img = np.full((H, W, 3), 25, np.uint8)
        if cam is not None:
            img = cv2.resize(cam, (W, H), interpolation=cv2.INTER_LINEAR)
            if t - fr['t'] > 0.6:
                put(img, f'camera {t - fr["t"]:.1f} s old', (W - 260, 80), 0.7, (0, 0, 255), 2)
        self.no_camera(img, fr)
        title_bar(img, '1  CAMERA  -  what the rover sees', stats=self.stats(t, self.fps))
        self.footer(img, t)
        return img

    # ------------------------------------------------------------------ 2 drivable
    @staticmethod
    def smooth_labels(lbl, cam):
        """2026-12-09: labels are a 160x90 grid; nearest-neighbour upscaling to the video made 12-px blocks
        ("pixelated, separation not clear"). Soft masks -> close small holes -> linear upscale -> guided
        filter with the camera image (boundaries snap to real edges) -> soft alpha + crisp 0.5 contour."""
        k = np.ones((3, 3), np.uint8)
        masks = []
        for c in (1, 2):
            m = cv2.morphologyEx((lbl == c).astype(np.uint8), cv2.MORPH_CLOSE, k).astype(np.float32)
            m = cv2.resize(m, (cam.shape[1], cam.shape[0]), interpolation=cv2.INTER_LINEAR)
            masks.append(m)
        I = cv2.cvtColor(cam, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        r, eps = max(4, cam.shape[1] // 120), 2e-3
        box = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1))
        mI, vI = box(I), box(I * I) - box(I) ** 2
        out = []
        for p in masks:
            mp = box(p)
            a = (box(I * p) - mI * mp) / (vI + eps)
            b = mp - a * mI
            out.append(np.clip(box(a) * I + box(b), 0.0, 1.0))
        return out

    def v_drivable(self, t):
        fr = self.frame_at(t)
        cam = self.img(fr.get('cam')) if fr else None
        img = np.full((H, W, 3), 25, np.uint8)
        if cam is not None:
            cam = cv2.resize(cam, (W, H), interpolation=cv2.INTER_LINEAR)
            img = cam.copy()
            lbl = self.img(fr['cam'].replace('_cam.jpg', '_lbl.png'), cv2.IMREAD_UNCHANGED)
            if lbl is not None:
                g, o = self.smooth_labels(lbl, cam)
                camf = cam.astype(np.float32)
                tint = camf.copy()
                ag, ao = (0.5 * g)[..., None], (0.55 * o)[..., None]
                tint = tint * (1 - ag) + np.array((40, 210, 40), np.float32) * ag
                tint = tint * (1 - ao) + np.array((40, 40, 235), np.float32) * ao
                img = np.clip(tint, 0, 255).astype(np.uint8)
                for m, col in ((g, (60, 255, 60)), (o, (60, 60, 255))):          # crisp boundary lines
                    cs, _ = cv2.findContours((m > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(img, [c for c in cs if cv2.contourArea(c) > 400], -1, col, 2, cv2.LINE_AA)
                n = max(1, int((lbl > 0).sum()))
                put(img, f'drivable {100 * (lbl == 1).sum() / n:.0f} %   obstacle {100 * (lbl == 2).sum() / n:.0f} %'
                    '   (of pixels with depth)', (12, 82), 0.55)
            else:
                put(img, 'no drivable labels recorded for this frame', (12, 82), 0.55, (0, 200, 255))
            sx, sy = W / 640.0, H / 360.0
            for o in self.objs.get(fr.get('key'), []):
                if o.get('box'):
                    x1, y1, x2, y2 = o['box']
                    p1, p2 = (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy))
                    cv2.rectangle(img, p1, p2, (0, 160, 255), 3)
                    d = math.hypot(o['xyz'][0], o['xyz'][1])
                    put(img, f"{o['cls']} {d:.1f} m", (p1[0] + 3, max(70, p1[1] - 6)), 0.65, (0, 160, 255), 2)
            d = self.img(fr.get('depth'), cv2.IMREAD_UNCHANGED)
            if d is not None:
                z = d.astype(np.float32) / 1000.0
                col = cv2.applyColorMap((np.clip(z / 4.0, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
                col[z <= 0] = 0
                iw, ih = W // 4, H // 4
                img[40:40 + ih, W - iw - 8:W - 8] = cv2.resize(col, (iw, ih))
                put(img, 'depth 0-4 m', (W - iw, 40 + ih + 18), 0.45)
        self.no_camera(img, fr)
        title_bar(img, '2  DRIVABLE / NOT DRIVABLE',
                  'green = drivable ground   red = obstacle   no colour = no depth   orange box = person / vehicle (YOLO)',
                  stats=self.stats(t, self.fps))
        self.footer(img, t)
        return img

    # ------------------------------------------------------------------ 3 map + goal (north up)
    def v_map(self, t, view=10.0):
        img = np.full((H, W, 3), C_UNK, np.uint8)
        tel = self.tel.at(t) or {}
        pose = tel.get('pose')
        P = H                                   # square map area on the left, legend on the right
        if pose:
            k = P / view
            cx, cy = pose[0], pose[1]

            def pxf(x, y):
                return P / 2 + (x - cx) * k, P / 2 - (y - cy) * k

            def px(x, y):
                u, v = pxf(x, y)
                return int(round(u)), int(round(v))
            mrow = self.maps.at(t)
            g = self.color_map(mrow) if mrow else None
            if g is not None:
                res, (ox, oy) = mrow['res'], mrow['origin']
                src = np.float32([[0, 0], [1, 0], [0, 1]])
                dst = np.float32([pxf(ox + (i + 0.5) * res, oy + (j + 0.5) * res) for i, j in src])
                M = cv2.getAffineTransform(src, dst)
                img[:, :P] = cv2.warpAffine(g, M, (P, P), flags=cv2.INTER_NEAREST, borderValue=C_UNK)
            # 1 m grid
            for gx in range(int(math.floor(cx - view / 2)), int(math.ceil(cx + view / 2)) + 1):
                x_, _ = px(gx, 0)
                cv2.line(img, (x_, 0), (x_, P), (70, 70, 70), 1)
            for gy in range(int(math.floor(cy - view / 2)), int(math.ceil(cy + view / 2)) + 1):
                _, y_ = px(0, gy)
                cv2.line(img, (0, y_), (P, y_), (70, 70, 70), 1)
            fan = self.fans.at(t, max_age=1.0)
            if fan and fan.get('poly') and fan.get('pose'):
                fx, fy, fyaw = fan['pose']
                fc, fs = math.cos(fyaw), math.sin(fyaw)
                pts = np.array([px(fx + fc * x - fs * y, fy + fs * x + fc * y) for x, y in fan['poly']], np.int32)
                cv2.polylines(img, [pts], True, (120, 255, 120), 1, cv2.LINE_AA)
            trail = [p for tt, p in self.trail if tt <= t][-3000:]
            if len(trail) > 1:
                cv2.polylines(img, [np.array([px(p[0], p[1]) for p in trail], np.int32)], False, (0, 220, 255), 2, cv2.LINE_AA)
            # people / vehicles seen now
            fr = self.frames.at(t, max_age=1.0)
            c, s = math.cos(pose[2]), math.sin(pose[2])
            for o in self.objs.get((fr or {}).get('key'), []):
                ox_, oy_ = o['xyz'][0], o['xyz'][1]
                cv2.circle(img, px(pose[0] + c * ox_ - s * oy_, pose[1] + s * ox_ + c * oy_), 9, (0, 160, 255), -1)
            # rover footprint
            fl, fw = FOOT
            corners = [(fl, fw), (fl, -fw), (-fl, -fw), (-fl, fw)]
            poly = np.array([px(pose[0] + c * a - s * b, pose[1] + s * a + c * b) for a, b in corners], np.int32)
            cv2.fillPoly(img, [poly], (230, 230, 230))
            cv2.polylines(img, [poly], True, (0, 0, 0), 2)
            cv2.arrowedLine(img, px(pose[0], pose[1]), px(pose[0] + c * 0.7, pose[1] + s * 0.7), (0, 0, 0), 3, tipLength=0.35)
            # start + goal
            if self.trail:
                sx_, sy_ = self.trail[0][1][:2]
                cv2.drawMarker(img, px(sx_, sy_), (255, 255, 255), cv2.MARKER_TILTED_CROSS, 18, 2)
            goal = self.goal_at(t)
            if goal:
                gp = px(*goal)
                dgo = math.hypot(goal[0] - pose[0], goal[1] - pose[1])
                if 0 <= gp[0] < P and 0 <= gp[1] < P:
                    cv2.circle(img, gp, 14, (255, 0, 255), 3)
                    cv2.drawMarker(img, gp, (255, 0, 255), cv2.MARKER_STAR, 26, 2)
                    put(img, f'GOAL {dgo:.1f} m', (gp[0] + 16, gp[1] - 10), 0.6, (255, 0, 255), 2)
                else:   # off the view: arrow at the edge
                    a = math.atan2(goal[1] - pose[1], goal[0] - pose[0])
                    e = (int(P / 2 + math.cos(a) * (P / 2 - 30)), int(P / 2 - math.sin(a) * (P / 2 - 30)))
                    cv2.arrowedLine(img, (int(P / 2 + math.cos(a) * (P / 2 - 110)), int(P / 2 - math.sin(a) * (P / 2 - 110))),
                                    e, (255, 0, 255), 4, tipLength=0.3)
                    put(img, f'GOAL {dgo:.1f} m', (e[0] - 60, e[1] + (25 if e[1] < P / 2 else -15)), 0.6, (255, 0, 255), 2)
        else:
            put(img, 'no pose yet', (P // 2 - 60, P // 2), 0.8)
        # legend
        lx = P + 20
        img[:, P:] = 22
        rows = [('3  OCCUPANCY MAP + GOAL', (255, 255, 255), 0.75, 2), ('top-down, north up, 1 m grid', (190, 190, 190), 0.5, 1),
                ('', None, 0.5, 1)]
        for txt, col, sc, th in rows:
            if col:
                put(img, txt, (lx, 40 + 30 * rows.index((txt, col, sc, th))), sc, col, th)
        items = [(C_DRIVEN, 'driven over (certain)'), (C_SEEN, 'seen free by the camera'), (C_OCC, 'obstacle'),
                 (C_UNK, 'unknown (never assumed free)'), ((0, 220, 255), 'track driven'),
                 ((120, 255, 120), 'camera free-space now'), ((0, 160, 255), 'person / vehicle'),
                 ((255, 0, 255), 'goal'), ((255, 255, 255), 'start')]
        y = 140
        for col, txt in items:
            cv2.rectangle(img, (lx, y - 14), (lx + 26, y + 4), col, -1)
            cv2.rectangle(img, (lx, y - 14), (lx + 26, y + 4), (120, 120, 120), 1)
            put(img, txt, (lx + 38, y), 0.55)
            y += 34
        if pose:
            put(img, f'pos {pose[0]:+.1f}, {pose[1]:+.1f} m   heading {math.degrees(pose[2]) % 360:.0f} deg', (lx, y + 20), 0.55)
            goal = self.goal_at(t)
            if goal:
                put(img, f'goal {goal[0]:+.1f}, {goal[1]:+.1f} m   ({math.hypot(goal[0] - pose[0], goal[1] - pose[1]):.1f} m to go)',
                    (lx, y + 50), 0.55, (255, 0, 255))
            nv = (self.tel.at(t) or {}).get('navs') or {}
            if str(nv.get('padding', '')).startswith('off'):
                put(img, 'map has an obstacle cell touching the body', (lx, y + 80), 0.5, (80, 80, 255))
        self.stats_panel(img, t, lx)
        self.footer(img, t)
        return img

    # ------------------------------------------------------------------ 4 planning (heading up)
    def v_planning(self, t, view=6.0):
        P = H
        img = np.full((H, W, 3), C_UNK, np.uint8)
        tel = self.tel.at(t) or {}
        pose = tel.get('pose')
        cand = self.cands.at(t, max_age=0.6)
        mp = self.mppi.at(t, max_age=0.6)
        info = []
        if pose:
            rx, ry, ryaw = pose
            k = P / view
            ox0, oy0 = P / 2, P * 0.66
            c, s = math.cos(ryaw), math.sin(ryaw)

            def pxf(x, y):
                dx, dy = x - rx, y - ry
                f, l = c * dx + s * dy, -s * dx + c * dy
                return ox0 - l * k, oy0 - f * k

            def px(x, y):
                u, v = pxf(x, y)
                return int(round(u)), int(round(v))
            mrow = self.maps.at(t)
            g = self.color_map(mrow) if mrow else None
            if g is not None:
                res, (mx, my) = mrow['res'], mrow['origin']
                src = np.float32([[0, 0], [1, 0], [0, 1]])
                dst = np.float32([pxf(mx + (i + 0.5) * res, my + (j + 0.5) * res) for i, j in src])
                img[:, :P] = cv2.warpAffine(g, cv2.getAffineTransform(src, dst), (P, P), flags=cv2.INTER_NEAREST,
                                            borderValue=C_UNK)
                img[:, :P] = cv2.addWeighted(img[:, :P], 0.75, np.full_like(img[:, :P], 20), 0.25, 0)
            for r in (1, 2, 3):
                cv2.circle(img, (int(ox0), int(oy0)), int(r * k), (85, 85, 85), 1, cv2.LINE_AA)
                put(img, f'{r} m', (int(ox0 + r * k * 0.72), int(oy0 - r * k * 0.70)), 0.4, (170, 170, 170))
            # global A* path
            plan = self.plans.at(t, max_age=3.0)
            if plan and len(plan['pts']) > 1:
                cv2.polylines(img, [np.array([px(x, y) for x, y in plan['pts']], np.int32)], False, (255, 170, 30), 4, cv2.LINE_AA)
                cv2.drawMarker(img, px(*plan['pts'][-1]), (255, 0, 255), cv2.MARKER_STAR, 26, 2)
            goal = self.goal_at(t)
            if goal:
                gp = px(*goal)
                if 0 <= gp[0] < P and 0 <= gp[1] < P:
                    cv2.circle(img, gp, 14, (255, 0, 255), 3)
            # local planner: MPPI rollouts
            if mp:
                for x, y in mp['cand']:
                    q = px(x, y)
                    if 0 <= q[0] < P and 0 <= q[1] < P:
                        img[max(0, q[1] - 1):q[1] + 1, max(0, q[0] - 1):q[0] + 1] = (200, 200, 200)
                if len(mp['opt']) > 1:
                    cv2.polylines(img, [np.array([px(x, y) for x, y in mp['opt']], np.int32)], False, (60, 255, 60), 5, cv2.LINE_AA)
                info += [('LOCAL: MPPI (Nav2)', (255, 255, 255)),
                         (f'  {len(mp["cand"])} sampled rollout points shown (grey)', (200, 200, 200)),
                         ('  green = optimal (weighted) trajectory', (60, 255, 60))]
            # local planner: pvc_navigator direction selection
            if cand and cand.get('pose'):
                cx_, cy_, cyaw = cand['pose']
                if cand.get('f'):
                    f = np.array(cand['f'])
                    sc = np.array(cand['score'])
                    feas = np.array([ch == '1' for ch in cand['feas']])
                    hs = cand['h0'] + cand['step'] * np.arange(len(f))
                    lo, hi = (sc[feas].min(), sc[feas].max()) if feas.any() else (0, 1)
                    order = np.argsort(sc)
                    for i in order:                        # best drawn last (on top)
                        a = cyaw + hs[i]
                        L = max(0.15, min(f[i], 3.0))
                        e = px(cx_ + L * math.cos(a), cy_ + L * math.sin(a))
                        if feas[i]:
                            cv2.line(img, px(cx_, cy_), e, ramp((sc[i] - lo) / max(1e-6, hi - lo)), 2, cv2.LINE_AA)
                        else:
                            cv2.line(img, px(cx_, cy_), e, (60, 60, 230), 1, cv2.LINE_AA)
                            cv2.circle(img, e, 3, (60, 60, 230), -1)
                    top = [i for i in order[::-1] if feas[i]][:3]
                    info += [('LOCAL: direction selection (pvc_navigator)', (255, 255, 255)),
                             (f'  {len(f)} headings scored: {int(feas.sum())} possible, {int((~feas).sum())} blocked', (200, 200, 200)),
                             ('  line length = free corridor for the whole body', (200, 200, 200)),
                             ('  colour = score (yellow best)   red = blocked', (200, 200, 200))]
                    for r_, i in enumerate(top):
                        info.append((f'  #{r_ + 1}: {math.degrees(hs[i]):+4.0f} deg  free {f[i]:.1f} m  score {sc[i]:+.2f}',
                                     ramp((sc[i] - lo) / max(1e-6, hi - lo))))
                arcs = cand.get('arcs') or []
                for kap, sfree, v in arcs:
                    pts = self.arc_pts(cx_, cy_, cyaw, kap, max(0.1, min(sfree, 2.5)))
                    cv2.polylines(img, [np.array([px(x, y) for x, y in pts], np.int32)], False,
                                  (235, 235, 235) if v > 0 else (110, 110, 140), 1, cv2.LINE_AA)
                if arcs:
                    info.append((f'  {len(arcs)} arcs tried (white = drivable, dim = too short)', (200, 200, 200)))
                if cand.get('arc'):
                    kap, sfree, v, src = cand['arc']
                    pts = self.arc_pts(cx_, cy_, cyaw, kap, max(0.15, min(sfree, 2.5)))
                    cv2.polylines(img, [np.array([px(x, y) for x, y in pts], np.int32)], False, (0, 0, 0), 9, cv2.LINE_AA)
                    cv2.polylines(img, [np.array([px(x, y) for x, y in pts], np.int32)], False, (60, 255, 60), 5, cv2.LINE_AA)
                    info.append((f'  CHOSEN arc: radius {"straight" if abs(kap) < 1e-3 else f"{1 / abs(kap):.1f} m"}'
                                 f' {"left" if kap > 1e-3 else "right" if kap < -1e-3 else ""}, {v:.2f} m/s'
                                 f' ({"following A* path" if src == "path" else "best heading"})', (60, 255, 60)))
                if cand.get('carrot'):
                    cv2.circle(img, px(*cand['carrot']), 9, (0, 140, 255), -1)
                    cv2.circle(img, px(*cand['carrot']), 9, (0, 0, 0), 2)
                if cand.get('h') is not None and cand.get('mode') in ('TURN', 'DRIVE'):
                    a = cyaw + math.radians(cand['h'])
                    tip = px(cx_ + 1.3 * math.cos(a), cy_ + 1.3 * math.sin(a))
                    cv2.arrowedLine(img, px(cx_, cy_), tip, (0, 0, 0), 9, tipLength=0.25)
                    cv2.arrowedLine(img, px(cx_, cy_), tip, MODE_COL.get(cand['mode'], (255, 255, 255)), 5, tipLength=0.25)
            elif not mp:
                nv = tel.get('navs') or {}
                if nv.get('h') is not None:
                    hr = math.radians(nv['h'])
                    L = max(0.5, min(nv.get('f') or 1.5, 3.0)) * k
                    cv2.arrowedLine(img, (int(ox0), int(oy0)), (int(ox0 - L * math.sin(hr)), int(oy0 - L * math.cos(hr))),
                                    (60, 255, 60), 5, tipLength=0.2)
                info.append(('(no candidate data in this recording -', (160, 160, 160)))
                info.append((' recorded from 2026-12-09 on)', (160, 160, 160)))
            fl, fw = FOOT
            cv2.rectangle(img, (int(ox0 - fw * k), int(oy0 - fl * k)), (int(ox0 + fw * k), int(oy0 + fl * k)), (255, 255, 255), 2)
        else:
            put(img, 'no pose yet', (P // 2 - 60, P // 2), 0.8)
        # text panel
        img[:, P:] = 22
        lx, y = P + 18, 36
        put(img, '4  PATH PLANNING', (lx, y), 0.75, (255, 255, 255), 2)
        y += 26
        put(img, 'heading up, rover = white box', (lx, y), 0.48, (190, 190, 190))
        y += 34
        put(img, 'GLOBAL: A* on the occupancy map', (lx, y), 0.55, (255, 170, 30))
        y += 22
        put(img, '  (Nav2 Smac Planner 2D, 5 cm grid, replans 2 Hz)', (lx, y), 0.45, (200, 200, 200))
        y += 22
        put(img, '  blue line = global path   magenta = goal', (lx, y), 0.45, (255, 170, 30))
        y += 22
        put(img, '  orange dot = point it steers toward', (lx, y), 0.45, (200, 200, 200))
        y += 32
        for txt, col in info:
            put(img, txt, (lx, y), 0.47 if txt.startswith('  ') else 0.55, col)
            y += 22 if txt.startswith('  ') else 26
        nv = (cand or {}) if cand else (tel.get('navs') or {})
        if nv.get('mode'):
            y += 12
            put(img, f"DECISION: {nv.get('mode')}", (lx, y), 0.65, MODE_COL.get(nv.get('mode'), (255, 255, 255)), 2)
            y += 26
            put(img, f"  {nv.get('why') or ''}", (lx, y), 0.5, (230, 230, 230))
            y += 22
            if nv.get('v') is not None:
                put(img, f"  command v {nv.get('v'):+.2f} m/s  w {nv.get('w'):+.2f} rad/s", (lx, y), 0.47, (200, 200, 200))
        self.stats_panel(img, t, lx)
        self.footer(img, t)
        return img

    @staticmethod
    def arc_pts(x0, y0, yaw, kappa, length):
        s = np.arange(0.0, length + 1e-6, 0.05)
        if abs(kappa) < 1e-4:
            bx, by = s, np.zeros_like(s)
        else:
            bx, by = np.sin(kappa * s) / kappa, (1 - np.cos(kappa * s)) / kappa
        c, sn = math.cos(yaw), math.sin(yaw)
        return list(zip(x0 + c * bx - sn * by, y0 + sn * bx + c * by))

    # ------------------------------------------------------------------ 5 combined
    def combined(self, views, t):
        out = np.zeros((1080, 1920, 3), np.uint8)
        qw, qh = 960, 520
        for (r, c_), key in zip(((0, 0), (0, 1), (1, 0), (1, 1)), ('camera', 'drivable', 'map', 'planning')):
            out[40 + r * qh:40 + (r + 1) * qh, c_ * qw:(c_ + 1) * qw] = cv2.resize(views[key], (qw, qh), interpolation=cv2.INTER_AREA)
        s, s2, col = self.status_line(t)
        put(out, 'PVC rover autonomous navigation  |  ' + s, (12, 27), 0.7, col, 2)
        put_right(out, self.stats(t, self.fps), 1910, 27, 0.5, (120, 230, 255))
        cv2.line(out, (960, 40), (960, 1080), (0, 0, 0), 3)
        cv2.line(out, (0, 560), (1920, 560), (0, 0, 0), 3)
        return out

    def card(self, size, k, seg):
        a, b, st = seg
        img = np.full((size[1], size[0], 3), 20, np.uint8)
        sc = size[0] / 1280
        goal = self.goal_at(min(b, a + 1.0))
        put(img, f'Goal {k + 1}', (int(60 * sc), int(size[1] * 0.42)), 1.6 * sc, (255, 255, 255), 3)
        g = f'target {goal[0]:+.1f}, {goal[1]:+.1f} m (odom)   ' if goal else ''
        put(img, f'{g}{st} after {b - a:.1f} s', (int(60 * sc), int(size[1] * 0.55)), 0.9 * sc, (200, 200, 200), 2)
        return img


class Writer:
    def __init__(self, path, fps, size):
        self.path, self.size = path, size
        self.tmp = path + '.mp4v.mp4'
        self.vw = cv2.VideoWriter(self.tmp, cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
        self.n = 0

    def write(self, img):
        if img.shape[1] != self.size[0] or img.shape[0] != self.size[1]:
            img = cv2.resize(img, self.size)
        self.vw.write(img)
        self.n += 1

    def close(self, h264=True):
        self.vw.release()
        if h264 and shutil.which('gst-launch-1.0'):
            br = 4000000 if self.size[0] > 1400 else 2000000
            cmd = ['gst-launch-1.0', '-q', 'filesrc', f'location={self.tmp}', '!', 'qtdemux', '!', 'avdec_mpeg4', '!',
                   'videoconvert', '!', 'video/x-raw,format=I420', '!', 'openh264enc', f'bitrate={br}', 'complexity=0', '!',
                   'h264parse', '!', 'mp4mux', '!', 'filesink', f'location={self.path}']
            r = subprocess.run(cmd, capture_output=True, timeout=3600)
            if r.returncode == 0 and os.path.exists(self.path) and os.path.getsize(self.path) > 1000:
                os.remove(self.tmp)
                return 'H.264'
        os.replace(self.tmp, self.path)
        return 'MPEG-4'


README = """Videos of run {run}  (made {made} by render_views.py)

1_camera.mp4     the camera image the rover navigated with (AMB82, undistorted, ~7 fps)
2_drivable.mp4   perception per pixel: GREEN drivable ground, RED obstacle (anything sticking out
                 of the floor by > 7 cm, or a hole), no colour = no depth. Orange boxes: people /
                 vehicles found by YOLO, with their distance. Inset: metric depth 0-4 m.
3_map_goal.mp4   the occupancy map the rover built from that, top-down, north up, 1 m grid.
                 Dark green = ground the rover has driven over, light green = seen free by the
                 camera, red = obstacle, grey = unknown (never assumed free). Yellow line = track
                 driven, magenta star = goal, white cross = start.
4_planning.mp4   heading up. BLUE line = global path, planned with A* (Nav2 Smac Planner 2D)
                 on the occupancy map, re-planned twice a second. Local planner:
                   direction selection (pvc_navigator, default): every 0.1 s it scores 72
                   headings around the rover - line length = how far the WHOLE body could drive
                   straight that way, colour = score (yellow = best; closer to the path / goal,
                   longer free, less turning), RED = blocked. Thin white curves = the arcs it tried,
                   thick GREEN = the arc it drives. Orange dot = the point on the path it steers to.
                   MPPI (planner:=mppi): grey dots = sampled rollouts, green = optimal trajectory.
                 Right side: the decision (DRIVE / TURN on the spot / BACKUP / WAIT) and why.
5_combined.mp4   the four views together (1920 x 1080).

Only the time while a goal was active is shown (unless rendered with --all); a title card
separates the goals. Times are T+ since the start of the recording.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run', nargs='?', default=os.path.expanduser('~/rover_runs/runs/latest'))
    ap.add_argument('--fps', type=float, default=10.0)
    ap.add_argument('--all', action='store_true', help='whole run, not only while goals were active')
    ap.add_argument('--views', default=','.join(VIEWS))
    ap.add_argument('--no-h264', action='store_true')
    ap.add_argument('--max-minutes', type=float, default=30.0, help='cap on video length')
    ap.add_argument('--out', default='videos', help='output folder inside the run (default videos)')
    a = ap.parse_args()
    run = os.path.realpath(os.path.expanduser(a.run))
    want = [v.strip() for v in a.views.split(',') if v.strip()]
    V = Views(run)
    V.fps = a.fps
    if not V.tel.rows:
        sys.exit(f'{run}: no telemetry.jsonl - not a run folder?')
    out = os.path.join(run, a.out)
    os.makedirs(out, exist_ok=True)
    if a.all or not V.segments:
        segs = [(V.t0, V.t1, 'whole run')]
    else:
        segs = []
        for s0, s1, st in V.segments:          # 3 s before / after each goal, merged when overlapping
            s0, s1 = max(V.t0, s0 - 3.0), min(V.t1, s1 + 3.0)
            segs.append((s0, s1, st))
    total = sum(b - a_ for a_, b, _ in segs)
    if total > a.max_minutes * 60:
        print(f'note: {total / 60:.1f} min of navigation, only the first {a.max_minutes:.0f} min are rendered')
    writers = {v: Writer(os.path.join(out, FILES[v]), a.fps, (1920, 1080) if v == 'combined' else (W, H)) for v in want}
    t_start, n, budget = time.time(), 0, a.max_minutes * 60
    for k, (s0, s1, st) in enumerate(segs):
        if budget <= 0:
            break
        if st != 'whole run':                  # title card: "Goal k ... succeeded after x s"
            for v, w in writers.items():
                card = V.card(w.size, k, V.segments[k])
                for _ in range(int(a.fps * 1.5)):
                    w.write(card)
        t = s0
        while t <= s1 and budget > 0:
            views = {}
            if 'camera' in want or 'combined' in want:
                views['camera'] = V.v_camera(t)
            if 'drivable' in want or 'combined' in want:
                views['drivable'] = V.v_drivable(t)
            if 'map' in want or 'combined' in want:
                views['map'] = V.v_map(t)
            if 'planning' in want or 'combined' in want:
                views['planning'] = V.v_planning(t)
            for v, w in writers.items():
                w.write(V.combined(views, t) if v == 'combined' else views[v])
            t += 1.0 / a.fps
            budget -= 1.0 / a.fps
            n += 1
            if n % 200 == 0:
                print(f'  {n} frames ({n / a.fps:.0f} s of video) in {time.time() - t_start:.0f} s', flush=True)
    print(f'rendered {n} frames ({n / a.fps:.0f} s) in {time.time() - t_start:.0f} s; encoding ...', flush=True)
    for v, w in writers.items():
        codec = w.close(not a.no_h264)
        print(f'  {w.path}  {os.path.getsize(w.path) / 1e6:.1f} MB  {codec}')
    with open(os.path.join(out, 'README.txt'), 'w') as f:
        f.write(README.format(run=os.path.basename(run), made=time.strftime('%Y-%m-%d %H:%M')))
    print(f'done: {out}')


if __name__ == '__main__':
    main()
