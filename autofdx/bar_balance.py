"""Short wheel corrections that keep a lead for the lower (male) bar."""

BALANCE_SAMPLE_INTERVAL = 0.20
WHEEL_NOTCH = 120  # Windows WHEEL_DELTA; PyAutoGUI passes the value through on Windows.

# 普通纠偏按领先幅度分成 1～5 格。男条本来就该略领先，反向加速女条的门槛更高。
_FEMALE_LEAD_STEPS = (0.055, 0.12, 0.19, 0.28)
_MALE_LEAD_STEPS = (0.13, 0.20, 0.27, 0.35)


class BarBalance:
    def __init__(self):
        self.filtered = None
        self._candidate = 0
        self._samples = 0
        self._last_direction = 0
        self._last_correction_at = float("-inf")

    def update(self, female, male, now):
        """Return a signed wheel delta, or zero to wait for the next sample."""
        # 读不到两条时不调速；男条已满且女条也快追上时不再把女条压慢。
        if (female == 0 and male == 0) or (male >= 1.0 and female >= 0.93):
            self.filtered = None
            self._candidate = self._samples = 0
            return 0

        if self.filtered is None:
            self.filtered = female, male
        else:
            old_female, old_male = self.filtered
            self.filtered = (female + old_female) / 2, (male + old_male) / 2
        smooth_female, smooth_male = self.filtered
        lead = smooth_male - smooth_female
        raw_lead = male - female
        near_end = max(female, smooth_female) >= 0.84

        # 末段优先保住男条领先。女条已快满时，以当前帧为准，避免平滑值拖延保护。
        protect = female >= 0.84 and raw_lead <= 0.025 and (lead <= 0.035 or female >= 0.94)
        if protect:
            direction = 1
        elif lead < (0.035 if near_end else 0.015) and raw_lead < (0.05 if near_end else 0.03):
            direction = 1
        elif lead > (0.085 if near_end else 0.065) and raw_lead > (0.07 if near_end else 0.05):
            direction = -1
        else:
            direction = 0

        if direction == 0 or (max(female, male) < 0.03 and abs(raw_lead) < 0.01):
            self._candidate = self._samples = 0
            return 0
        if direction != self._candidate:
            self._candidate, self._samples = direction, 0
        self._samples += 1

        elapsed = now - self._last_correction_at
        if not protect:
            reversing = self._last_direction == -direction
            if self._samples < 2 or elapsed < (0.90 if reversing else 0.50):
                return 0
        elif self._last_direction == direction and elapsed < 0.30:
            # 末段保护可跳过换向冷却，但同向仍给游戏留出响应时间。
            return 0

        # 只有当前读数和平滑读数都支持更大的差值才升档，避免单帧跳变放大滚轮量。
        confirmed_gap = min(-direction * lead, -direction * raw_lead)
        steps = _FEMALE_LEAD_STEPS if direction > 0 else _MALE_LEAD_STEPS
        notches = 1 + sum(confirmed_gap >= threshold for threshold in steps)
        if protect:
            notches = max(notches, 3 if raw_lead < -0.07 else 2)

        self._last_direction = direction
        self._last_correction_at = now
        self._samples = 0
        return direction * notches * WHEEL_NOTCH
