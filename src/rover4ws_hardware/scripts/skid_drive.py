"""
Skid-steer drive model of the PVC rover, shared by esp32_bridge.py (real motors) and pvc_sim.py
(simulated motors), so the simulator tests the same mixing code that drives the real rover.

Measured on the real rover (telemetry of 2026-12-03, gyro vs. commanded PWM, both sides driven):

    side speed   u = (|PWM| - 90) / 285 m/s          (straight-line calibration of 2026-11-19)
    yaw rate     w = YAW_GAIN * (|u_r - u_l| - YAW_DEADBAND),  YAW_GAIN ~0.39, YAW_DEADBAND ~0.065
                 spin at PWM +-165 -> 0.17-0.19 rad/s, at +-220 -> ~0.3-0.4 rad/s,
                 arc 199/133 -> 0.06 rad/s, arc 96/169 -> 0.08 rad/s
    one side at PWM 0, the other driven ("pivot"): no yaw at all (the stopped side brakes)

So the old mix (v -+ w * 1.0 / 2) produced 10-30 % of the commanded yaw rate in arcs, and at
max_pwm 220 the rover can turn at most ~0.33 rad/s on the spot and ~0.33 - 0.78 |v| while
driving. `max_yaw_rate(v)` gives that envelope; planners must stay inside it.

DriveMixer:  (v, w [, measured yaw rate]) -> (PWM left, PWM right)
  1. closed loop on the gyro: w_ff = w + kp * err + ki * integral(err)   (if the gyro is fresh)
  2. inverse yaw model: side difference d = w_ff / gain + deadband * tanh(w_ff / 0.03)
  3. turning has priority over speed: if a side would exceed max_pwm, |v| is reduced first
  4. never leave one side stopped while the other drives (that does not turn, it stalls):
     the slow side crawls at move_min_pwm in the direction of travel
  5. PWM with dead-band compensation; counter-rotating sides get at least turn_min_pwm
SkidPlant:   (PWM left, PWM right) -> (v, w) the real rover would do (for the simulator)
"""
import math

YAW_GAIN = 0.39          # rad/s of yaw per m/s of side-speed difference
YAW_DEADBAND = 0.065     # m/s of side-speed difference lost to tyre scrub before yaw starts
MIN_PWM, PWM_PER_MPS, MAX_PWM = 90, 285.0, 255   # 255: full thrust (2026-12-04, with the firmware soft start)


def side_top(max_pwm=MAX_PWM, min_pwm=MIN_PWM, k=PWM_PER_MPS):
    return (max_pwm - min_pwm) / k                    # fastest side speed, m/s (0.456)


def max_yaw_rate(v, gain=YAW_GAIN, deadband=YAW_DEADBAND, top=None, margin=0.85):
    """Highest yaw rate (rad/s) the rover can actually do while driving at |v| m/s
    (with `margin` for slip / surface). 0.28 rad/s on the spot, ~0.15 at 0.2 m/s."""
    top = side_top() if top is None else top
    return max(0.0, margin * gain * (2.0 * (top - abs(v)) - deadband))


def max_speed_for_curvature(kappa, gain=YAW_GAIN, deadband=YAW_DEADBAND, top=None, margin=0.85):
    """Highest |v| at which the curvature kappa (1/m) is still feasible: |kappa| v <= max_yaw_rate(v)."""
    top = side_top() if top is None else top
    k = abs(kappa)
    a = margin * gain
    # k v = a (2 top - 2 v - deadband)  ->  v = a (2 top - deadband) / (k + 2 a)
    return max(0.0, a * (2.0 * top - deadband) / (k + 2.0 * a))


class DriveMixer:
    def __init__(self, min_pwm=MIN_PWM, pwm_per_mps=PWM_PER_MPS, max_pwm=MAX_PWM, move_min_pwm=115,
                 turn_min_pwm=165, min_speed=0.03, yaw_gain=YAW_GAIN, yaw_deadband=YAW_DEADBAND,
                 kp=0.6, ki=1.2, i_max=0.35, w_ff_max=1.2, gyro_timeout=0.25,
                 kp_drive=0.25, ki_drive=0.3, err_deadzone=0.04, drive_v=0.06, keep_v=0.6,
                 spin_w_min=0.05, spin_max_pwm=None):
        self.min_pwm, self.k, self.max_pwm = min_pwm, pwm_per_mps, max_pwm
        self.move_min_pwm, self.turn_min_pwm, self.min_speed = move_min_pwm, turn_min_pwm, min_speed
        self.gain, self.deadband = yaw_gain, yaw_deadband
        self.kp, self.ki, self.i_max, self.w_ff_max = kp, ki, i_max, w_ff_max
        self.gyro_timeout = gyro_timeout
        self.kp_drive, self.ki_drive, self.err_deadzone = kp_drive, ki_drive, err_deadzone
        self.drive_v, self.keep_v, self.spin_w_min = drive_v, keep_v, spin_w_min
        self.spin_max_pwm = max_pwm if spin_max_pwm is None else spin_max_pwm
        self.was_driving = False
        self.integral = 0.0
        self.last = (0.0, 0.0)            # model (v, w) of the last output (for /cmd_odom)
        self.closed_loop = False

    @property
    def top(self):
        return (self.max_pwm - self.min_pwm) / self.k

    def reset(self):
        self.integral = 0.0

    def mix(self, v, w, gyro=None, gyro_age=None, dt=0.05):
        """-> (pwm_left, pwm_right). gyro: measured (low-passed) yaw rate (rad/s), gyro_age: its age (s).

        Two separate modes (real rover 2026-12-04: one mode for both made the gyro loop turn small
        heading corrections into full spins in alternating directions while driving forward,
        PWM +220/-220 several times a second: jerky, slow, and the motor current reset the ESP32):
          driving (|v| >= drive_v): both sides ALWAYS turn in the direction of travel; the gyro
              loop only trims the side difference (low gain, dead zone); speed is kept >= keep_v.
          spot turn (|v| < drive_v): both sides counter-rotate in the COMMANDED direction; the
              loop can make the turn faster or slower but never reverse it.
        """
        if abs(v) < 1e-3 and abs(w) < 1e-3:
            self.reset()
            self.last = (0.0, 0.0)
            return 0, 0
        driving = abs(v) >= self.drive_v
        if not driving and abs(w) < self.spin_w_min:
            self.reset()                                   # too little to be worth a spot turn
            self.last = (0.0, 0.0)
            return 0, 0
        self.closed_loop = gyro is not None and gyro_age is not None and gyro_age < self.gyro_timeout
        kp, ki = (self.kp_drive, self.ki_drive) if driving else (self.kp, self.ki)
        w_ff = w
        if self.closed_loop:
            err = w - gyro
            err = 0.0 if abs(err) < self.err_deadzone else err - math.copysign(self.err_deadzone, err)
            if self.integral * w < 0 or driving != self.was_driving:
                self.integral = 0.0                        # new direction / new mode: restart
            self.integral = max(-self.i_max, min(self.i_max, self.integral + ki * err * dt))
            w_ff = w + kp * err + self.integral
        else:
            self.integral = 0.0
        self.was_driving = driving
        w_ff = max(-self.w_ff_max, min(self.w_ff_max, w_ff))
        top = self.top
        crawl = (self.move_min_pwm - self.min_pwm) / self.k

        if driving:
            s = math.copysign(1.0, v)
            # dead-band offset only for a real commanded curve, and from the COMMAND (not the
            # noisy loop output), so gyro noise cannot flip the arc direction
            d = w_ff / self.gain
            if abs(w) >= 0.05:
                d += self.deadband * math.tanh(w / 0.08)
            a = min(abs(v), top)
            vv = max(min(a, self.keep_v * a + crawl), min(a, top - abs(d) / 2.0))
            vv = max(vv, crawl + 0.01)
            d_lim = 2.0 * max(0.0, min(top - vv, vv - crawl))   # slow side >= crawl, fast <= top
            d = max(-d_lim, min(d_lim, d))
            sl, sr = s * vv - d / 2.0, s * vv + d / 2.0
            spinning = False
        else:
            sgn = math.copysign(1.0, w)
            d = w_ff / self.gain + self.deadband * sgn
            if d * sgn < 0:
                d = 0.0                                    # the loop may slow the turn, not reverse it
            half = max(abs(d) / 2.0, self.min_speed)
            half = min(half, top)
            sl, sr = -sgn * half, sgn * half
            spinning = True

        def pwm(x):
            if abs(x) < self.min_speed and not spinning:
                return 0
            mag = max(self.min_pwm + self.k * abs(x), self.move_min_pwm)
            cap = self.max_pwm
            if spinning:
                mag = max(mag, self.turn_min_pwm)
                cap = min(cap, self.spin_max_pwm)
            return int(math.copysign(min(mag, cap), x))
        pl, pr = pwm(sl), pwm(sr)
        self.last = SkidPlant.model(pl, pr, self.min_pwm, self.k, self.gain, self.deadband)
        return pl, pr


class SkidPlant:
    """PWM -> body velocity of the real rover (simulation). `gain`/`deadband` may be randomised
    per run to stand for different surfaces."""

    def __init__(self, gain=YAW_GAIN, deadband=YAW_DEADBAND, spin_break_pwm=158, move_break_pwm=104,
                 min_pwm=MIN_PWM, k=PWM_PER_MPS):
        self.gain, self.deadband = gain, deadband
        self.spin_break, self.move_break = spin_break_pwm, move_break_pwm
        self.min_pwm, self.k = min_pwm, k

    @staticmethod
    def model(pl, pr, min_pwm=MIN_PWM, k=PWM_PER_MPS, gain=YAW_GAIN, deadband=YAW_DEADBAND):
        """Ideal (no stiction) model (v, w) for a PWM pair - also what /cmd_odom reports."""
        ul = math.copysign(max(abs(pl) - min_pwm, 0) / k, pl) if pl else 0.0
        ur = math.copysign(max(abs(pr) - min_pwm, 0) / k, pr) if pr else 0.0
        if (pl == 0) != (pr == 0):
            return 0.15 * (ul + ur), 0.0                      # pivot: stalls
        d = ur - ul
        return (ul + ur) / 2.0, math.copysign(max(0.0, abs(d) - deadband) * gain, d)

    def __call__(self, pl, pr):
        spinning = pl * pr < 0
        brk = self.spin_break if spinning else self.move_break
        if spinning and min(abs(pl), abs(pr)) < brk:
            return 0.0, 0.0                                   # cannot break free
        if not spinning and max(abs(pl), abs(pr)) < brk:
            return 0.0, 0.0
        return self.model(pl, pr, self.min_pwm, self.k, self.gain, self.deadband)
