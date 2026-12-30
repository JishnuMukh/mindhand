"""Learn how deliberate each gesture has to be, from the user's own corrections.

Every gesture starts with the same hold time. If an action is reversed soon
after it fired (mute then unmute, pause then play), the first one was probably
a mistake, so that gesture must be held longer next time. Each time an action
is left alone, its hold time drifts back towards the default.

A reversal counts whether it is made with a gesture or, for mute and unmute,
in any other way (keyboard, menu bar), because the system mute state is seen.

In rehearsal the user works normally and makes no gestures on purpose, so
everything that would have fired is a mistake by definition.
"""

from __future__ import annotations

import json
import logging
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .config import LearningConfig, TimingConfig
from .engine import ActionType

log = logging.getLogger(__name__)

REVERSED_BY = {
    ActionType.MUTE: ActionType.UNMUTE,
    ActionType.UNMUTE: ActionType.MUTE,
    ActionType.PLAY_PAUSE: ActionType.PLAY_PAUSE,
}


@dataclass
class _Trial:
    """An action that fired recently and has not been judged yet."""
    action: ActionType
    at: float
    took_effect: bool = False   # the system mute state was seen to follow it


class HoldTuner:
    def __init__(self, timing: TimingConfig, cfg: LearningConfig, path: Path | None = None,
                 rehearsing: bool = False) -> None:
        self.cfg = cfg
        self.path = path
        self.rehearsing = rehearsing
        self.mistakes: Counter[ActionType] = Counter()
        self._base = {a: timing.hold_s for a in REVERSED_BY}
        self._base[ActionType.SET_VOLUME] = timing.volume_engage_s
        self._hold = dict(self._base)
        self._trial: _Trial | None = None
        self._load()

    # ------------------------------------------------------------------ queries
    def hold(self, action: ActionType) -> float:
        return self._hold[action]

    def is_learned(self, action: ActionType) -> bool:
        return self._hold[action] > self._base[action] + 0.01

    # ------------------------------------------------------------------- events
    def on_fire(self, action: ActionType, now: float, muted: bool | None) -> ActionType | None:
        """Record that ``action`` fired; return the action it corrected, if any."""
        if self.rehearsing:
            self._penalise(action)
            return action
        if action not in REVERSED_BY:
            return None
        self.observe(now, muted)
        trial, self._trial = self._trial, None
        if trial is not None and REVERSED_BY[trial.action] is action:
            self._penalise(trial.action)
            return trial.action          # the correction itself is not on trial
        already = (action is ActionType.MUTE and muted is True) or (
            action is ActionType.UNMUTE and muted is False)
        if not already:                  # a no-op cannot be a mistake worth learning from
            self._trial = _Trial(action, now)
        return None

    def observe(self, now: float, muted: bool | None) -> ActionType | None:
        """Call every frame: spots outside corrections and settles old trials."""
        trial = self._trial
        if trial is None:
            return None
        if now - trial.at > self.cfg.regret_window_s:
            self._trial = None
            self._reward(trial.action)
            return None
        if muted is None or trial.action is ActionType.PLAY_PAUSE:
            return None
        if muted == (trial.action is ActionType.MUTE):
            trial.took_effect = True
        elif trial.took_effect:
            self._trial = None
            self._penalise(trial.action)
            return trial.action
        return None

    def forget_trial(self) -> None:
        """The last action did nothing (e.g. no player running), so do not judge it."""
        self._trial = None

    # ----------------------------------------------------------------- learning
    def _penalise(self, action: ActionType) -> None:
        self.mistakes[action] += 1
        cap = self._base[action] * self.cfg.max_factor
        self._set(action, min(cap, self._hold[action] * self.cfg.mistake_factor))
        log.info("learned: %s now needs a %.2f s hold", action.value, self._hold[action])

    def _reward(self, action: ActionType) -> None:
        base = self._base[action]
        extra = (self._hold[action] - base) * self.cfg.success_decay
        self._set(action, base + (extra if extra > 0.01 else 0.0))

    def _set(self, action: ActionType, hold: float) -> None:
        if hold != self._hold[action]:
            self._hold[action] = hold
            self._save()

    # -------------------------------------------------------------- persistence
    def _load(self) -> None:
        if self.path is None or not self.path.is_file():
            return
        try:
            saved = json.loads(self.path.read_text())
            for action, base in self._base.items():
                value = float(saved.get(action.value, base))
                if value == value:       # not NaN
                    self._hold[action] = min(base * self.cfg.max_factor, max(base, value))
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            log.warning("ignoring unreadable %s: %s", self.path, exc)

    def _save(self) -> None:
        if self.path is None:
            return
        data = {a.value: round(h, 3) for a, h in self._hold.items() if self.is_learned(a)}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2) + "\n")
            os.replace(tmp, self.path)
        except OSError as exc:
            log.warning("could not save what was learned: %s", exc)
            self.path = None             # warn once, keep learning in memory
