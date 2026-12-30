"""Learning from corrections, rehearsal and the facing gate (synthetic input only)."""

import json
import math

import numpy as np
import pytest

from gesture_controller.app import main, parse_args, rehearsal_report
from gesture_controller.attention import FacingGate, yaw_from_matrix
from gesture_controller.config import FacingConfig, LearningConfig, TimingConfig, VolumeConfig
from gesture_controller.engine import ActionType, GestureEngine
from gesture_controller.intent import HoldTuner
from tests.test_engine import BACK, DT, FIST, PALM, PEACE, at_level, kinds

MUTE, UNMUTE, PLAY, VOL = (ActionType.MUTE, ActionType.UNMUTE, ActionType.PLAY_PAUSE,
                           ActionType.SET_VOLUME)
BASE = TimingConfig().hold_s


class Sim:
    """Engine plus a pretend Mac whose mute state follows the actions."""

    def __init__(self, path=None, rehearsing=False):
        self.tuner = HoldTuner(TimingConfig(), LearningConfig(), path, rehearsing)
        self.engine = GestureEngine(TimingConfig(), VolumeConfig(), self.tuner)
        self.t, self.muted, self.actions, self.corrected = 0.0, False, [], []

    def show(self, feat, seconds, facing=True):
        for _ in range(round(seconds / DT)):
            out = self.engine.update(feat, self.t, 50.0, self.muted, facing)
            for kind in kinds(out.actions):
                self.actions.append(kind)
                self.muted = {MUTE: True, UNMUTE: False}.get(kind, self.muted)
            if out.corrected:
                self.corrected.append(out.corrected)
            self.t += DT
        return self


def test_quick_reversal_makes_only_the_mistaken_gesture_slower():
    s = Sim().show(PALM, 0.5).show(None, 0.8).show(BACK, 0.5)
    assert s.actions == [MUTE, UNMUTE] and s.corrected == [MUTE]
    assert s.tuner.hold(MUTE) == pytest.approx(BASE * 1.5)
    assert s.tuner.hold(UNMUTE) == s.tuner.hold(PLAY) == BASE


def test_learned_hold_is_what_the_gesture_really_needs():
    s = Sim().show(PALM, 0.5).show(None, 0.8).show(BACK, 0.5).show(None, 6)
    s.actions.clear()
    s.show(PALM, 0.37).show(None, 1)      # enough before, too short now
    assert s.actions == []
    s.show(PALM, 0.6)
    assert s.actions == [MUTE]


def test_undoing_with_the_keyboard_counts_too():
    s = Sim().show(PALM, 0.5).show(None, 0.5)
    s.muted = False                       # the user pressed the mute key
    s.show(None, 0.2)
    assert s.corrected == [MUTE]


def test_slow_mute_state_is_not_mistaken_for_a_correction():
    tuner = HoldTuner(TimingConfig(), LearningConfig())
    tuner.on_fire(MUTE, 0.0, False)
    assert tuner.observe(0.1, False) is None      # the Mac has not reacted yet
    assert tuner.observe(0.3, True) is None
    assert tuner.hold(MUTE) == BASE


def test_late_reversal_is_normal_use():
    s = Sim().show(PALM, 0.5).show(None, 5).show(BACK, 0.5)
    assert s.actions == [MUTE, UNMUTE] and s.corrected == []
    assert s.tuner.hold(MUTE) == BASE


def test_play_pause_reversed_by_itself_and_the_fix_is_not_blamed():
    s = Sim().show(PEACE, 0.5).show(None, 1.6).show(PEACE, 0.7).show(None, 1.6).show(PEACE, 0.7)
    assert s.actions == [PLAY] * 3
    assert s.corrected == [PLAY]


def test_action_that_did_nothing_is_not_judged():
    s = Sim().show(PEACE, 0.5)
    s.tuner.forget_trial()                # e.g. no player was running
    s.show(None, 1.6).show(PEACE, 0.5)
    assert s.corrected == []
    s = Sim()
    s.muted = True
    s.show(PALM, 0.5).show(None, 0.8).show(BACK, 0.5)     # palm while already muted
    assert s.corrected == []


def test_hold_is_capped_and_relaxes_with_successful_use():
    tuner = HoldTuner(TimingConfig(), LearningConfig())
    for i in range(10):
        tuner.on_fire(PLAY, i * 2.0, None)
    assert tuner.hold(PLAY) == pytest.approx(BASE * 3)
    t, last = 100.0, tuner.hold(PLAY)
    for _ in range(40):
        tuner.on_fire(PLAY, t, None)
        tuner.observe(t + 5, None)
        assert tuner.hold(PLAY) <= last
        t, last = t + 10, tuner.hold(PLAY)
    assert tuner.hold(PLAY) == BASE


def test_learning_survives_a_restart_and_bad_files_are_ignored(tmp_path):
    path = tmp_path / "user_data" / "learned.json"
    Sim(path).show(PALM, 0.5).show(None, 0.8).show(BACK, 0.5)
    assert Sim(path).tuner.hold(MUTE) == pytest.approx(BASE * 1.5)
    path.write_text(json.dumps({"mute": 99, "unmute": -1, "play_pause": float("nan")}))
    tuner = Sim(path).tuner
    assert tuner.hold(MUTE) == pytest.approx(BASE * 3)
    assert tuner.hold(UNMUTE) == tuner.hold(PLAY) == BASE
    for junk in ("{not json", "[]", '{"mute": null}'):
        path.write_text(junk)
        assert Sim(path).tuner.hold(MUTE) == BASE


def test_rehearsal_tunes_out_everything_that_fires():
    s = Sim(rehearsing=True)
    s.show(PEACE, 0.4).show(None, 2)      # hand happened to look like a peace sign
    s.show(at_level(40), 0.3).show(FIST, 1)
    assert s.tuner.hold(PLAY) == pytest.approx(BASE * 1.5)
    assert s.tuner.is_learned(VOL)
    s.show(PEACE, 0.4)
    assert s.actions == [PLAY]            # the same accident no longer fires
    report = rehearsal_report(s.tuner, s.engine, 60)
    assert "2 accidental" in report and "Play/Pause: 1" in report


def test_facing_away_blocks_and_turning_back_needs_a_fresh_hold():
    s = Sim().show(PALM, 0.2).show(PALM, 2, facing=False)
    assert s.actions == []
    s.show(PALM, 0.2)
    assert s.actions == []
    s.show(PALM, 0.2)
    assert s.actions == [MUTE]


def test_turning_away_does_not_interrupt_a_volume_change():
    s = Sim().show(at_level(40), 0.5)
    assert s.engine.volume_mode
    s.show(at_level(40), 0.5, facing=False)
    assert s.engine.volume_mode


def test_gate_hysteresis_occlusion_and_fail_open():
    gate = FacingGate(FacingConfig())
    assert gate.update(None, 0)                   # never saw a face: accept gestures
    assert gate.update(35, 1) and gate.update(-35, 2)
    assert not gate.update(-45, 3)
    assert not gate.update(35, 4)                 # not clearly back yet
    assert not gate.update(None, 10)              # profile lost: still away
    assert gate.update(None, 30)                  # but never locked out for good
    assert gate.update(0, 31) and gate.update(None, 32)   # hand covers the face: still facing


@pytest.mark.parametrize("deg", [-60, -20, 0, 45])
def test_yaw_from_matrix(deg):
    a = math.radians(deg)
    m = np.eye(4)
    m[:3, :3] = 10 * np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0],
                               [-math.sin(a), 0, math.cos(a)]])
    assert yaw_from_matrix(m) == pytest.approx(deg)


def test_command_line():
    cfg = parse_args([])
    assert cfg.learning.enabled and not cfg.facing.enabled and not cfg.rehearse
    cfg = parse_args(["--rehearse", "2", "--facing"])
    assert cfg.rehearse and cfg.dry_run and cfg.max_seconds == 120 and cfg.facing.enabled
    assert cfg.learning.path is not None          # rehearsal results are kept
    assert parse_args(["--dry-run"]).learning.path is None
    for bad in (["--rehearse", "0"], ["--rehearse", "1", "--no-learn"]):
        with pytest.raises(SystemExit):
            main(bad)
