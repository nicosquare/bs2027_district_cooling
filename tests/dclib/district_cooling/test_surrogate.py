from __future__ import annotations

import numpy as np
import pytest

from dclib.district_cooling import (
    EVENT_FEATURE_NAMES,
    FEATURE_NAMES,
    SurrogateInputs,
    fit_surrogate,
    mpc,
    replay,
    surrogate_dataset,
    surrogate_features,
    surrogate_policy,
)

from .test_controllers import HOURS, LOAD, TOU, make_plant

WINDOW = (HOURS >= 12) & (HOURS < 18)


def inputs(**kw) -> SurrogateInputs:
    return SurrogateInputs(LOAD, 1.0, TOU, HOURS, WINDOW, capacity_rth=200.0, **kw)


class Replayer:
    """A 'model' that returns the teacher's flows in order and keeps the features it was given."""

    def __init__(self, flows):
        self.flows, self.seen = list(flows), []

    def predict(self, x):
        self.seen.append(x[0].copy())
        return np.array([self.flows[len(self.seen) - 1]])


def test_online_features_match_the_training_rows() -> None:
    # a policy that replays the teacher's flows sees exactly the features of the training rows
    plant, period = make_plant(), np.where(np.arange(48) < 6, -1, 0)
    x_in = inputs(billing_period=period)
    teacher = replay(plant, LOAD[:24], 1.0, mpc(plant, LOAD, 1.0, TOU, horizon_h=12, demand_charge_per_kw=5.0,
                                                 billing_period=period), 50.0)
    features, flows = surrogate_dataset(teacher, x_in, 50.0)
    assert features.shape == (24, len(FEATURE_NAMES)) and np.allclose(flows, teacher.tank_rt)
    model = Replayer(flows)
    again = replay(plant, LOAD[:24], 1.0, surrogate_policy(model, x_in), 50.0)
    assert np.allclose(again.tank_rt, teacher.tank_rt)
    assert np.allclose(np.vstack(model.seen), features)
    # unbilled hours have no peak; the window peak starts at the first window hour
    names = list(FEATURE_NAMES)
    assert features[:7, names.index("peak_so_far_kw")].max() == 0.0
    assert features[12, names.index("window_peak_so_far_kw")] == 0.0 < features[13, names.index("window_peak_so_far_kw")]
    assert features[10, names.index("hours_to_window")] == 2 and features[12, names.index("in_window")] == 1.0


def test_a_fitted_tree_imitates_a_time_of_use_plan() -> None:
    pytest.importorskip("sklearn")
    plant = make_plant()
    teacher = replay(plant, LOAD, 1.0, mpc(plant, LOAD, 1.0, TOU, horizon_h=24), 0.0)
    features, flows = surrogate_dataset(teacher, inputs(), 0.0)
    model = fit_surrogate(features, flows, min_samples_leaf=2)
    learned = replay(plant, LOAD, 1.0, surrogate_policy(model, inputs()), 0.0)
    cost = lambda tr: float(TOU @ tr.total_kw)  # noqa: E731
    none = replay(plant, LOAD, 1.0, np.zeros(48), 0.0)
    # in-sample the tree fits the flows; closed loop it saves money (48 rows: a mechanics check, not a benchmark)
    assert np.corrcoef(model.predict(features), flows)[0, 1] > 0.95
    assert cost(none) - cost(learned) > 0.3 * (cost(none) - cost(teacher))


def test_billing_period_must_match_the_load() -> None:
    with pytest.raises(ValueError):
        inputs(billing_period=np.zeros(3))


def event_inputs(cut=30.0, known_from=6):
    event = (np.arange(48) >= 18) & (np.arange(48) < 22)
    return inputs(event_cut_kw=np.where(event, cut, 0.0), event_known_from=np.where(event, known_from, 10**6)), event


def test_event_features_appear_only_once_the_event_is_announced() -> None:
    x_in, _ = event_inputs()
    names = list(x_in.feature_names)
    assert names[-len(EVENT_FEATURE_NAMES):] == list(EVENT_FEATURE_NAMES) and list(inputs().feature_names) == list(FEATURE_NAMES)
    f = lambda t: dict(zip(names, surrogate_features(x_in, t, 0.0, 0.0, 0.0)))  # noqa: E731
    assert (f(5)["hours_to_event"], f(5)["event_cut_kw"]) == (48, 0.0)
    assert (f(6)["hours_to_event"], f(6)["in_event"], f(6)["event_cut_kw"]) == (12, 0.0, 30.0)
    assert (f(19)["hours_to_event"], f(19)["in_event"]) == (0, 1.0)
    assert f(22)["hours_to_event"] == 48


def test_event_rows_match_online_features_under_a_capped_teacher() -> None:
    plant = make_plant()
    x_in, event = event_inputs()
    base = replay(plant, LOAD, 1.0, np.zeros(48), 0.0).total_kw
    cap = np.where(event, base - 30.0, np.inf)
    teacher = replay(plant, LOAD[:24], 1.0, mpc(plant, LOAD, 1.0, TOU, horizon_h=12, power_cap_kw=cap), 0.0)
    features, flows = surrogate_dataset(teacher, x_in, 0.0)
    assert features.shape == (24, len(FEATURE_NAMES) + len(EVENT_FEATURE_NAMES))
    model = Replayer(flows)
    replay(plant, LOAD[:24], 1.0, surrogate_policy(model, x_in), 0.0)
    assert np.allclose(np.vstack(model.seen), features)


def test_events_need_both_cut_and_announcement() -> None:
    with pytest.raises(ValueError):
        inputs(event_cut_kw=np.zeros(48))
