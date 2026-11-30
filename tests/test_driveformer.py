import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from metatraffic3d.driving.transformer import HIST, HORIZON, STRIDE, history_index, make_driveformer  # noqa: E402


def test_history_ages_are_real_time_gaps():
    idx, ages = history_index(0)
    assert list(idx) == [0] * HIST and np.allclose(ages, 0)  # episode start: repeat the first frame
    idx, ages = history_index(20)
    assert list(idx) == [20 - k * STRIDE for k in range(HIST - 1, -1, -1)]
    assert np.allclose(ages, [0.6, 0.4, 0.2, 0.0])


def test_driveformer_outputs_and_gradients():
    m = make_driveformer(n_cams=4)
    b = 3
    img = torch.randn(b, HIST, 4, 15, 512)
    ages = torch.tensor(np.stack([history_index(t)[1] for t in (0, 3, 30)]), dtype=torch.float32)
    states = torch.randn(b, HIST, 12)
    cmd = torch.zeros(b, 7)
    cmd[:, 1] = 1
    mean, gear, chunk, value = m(img, ages, states, cmd)
    assert mean.shape == (b, 3) and gear.shape == (b, 7) and chunk.shape == (b, HORIZON, 3) and value.shape == (b,)
    assert (mean[:, 0].abs() <= 1).all() and (mean[:, 1:] >= 0).all() and (mean[:, 1:] <= 1).all()
    (mean.sum() + chunk.sum() + value.sum() + gear.sum()).backward()
    assert m.time_proj.weight.grad is not None  # time embedding is used


def test_time_matters():
    torch.manual_seed(0)
    m = make_driveformer(n_cams=1).eval()
    img = torch.randn(1, HIST, 1, 15, 512)
    states, cmd = torch.randn(1, HIST, 12), torch.zeros(1, 7)
    a = m(img, torch.tensor([[0.6, 0.4, 0.2, 0.0]]), states, cmd)[0]
    b = m(img, torch.tensor([[0.0, 0.0, 0.0, 0.0]]), states, cmd)[0]
    assert not torch.allclose(a, b)  # the same frames at different ages give different outputs


def test_pca_keeps_the_dominant_directions_and_matches_torch():
    from metatraffic3d.driving.transformer import PCA

    rng = np.random.default_rng(0)
    basis = np.linalg.qr(rng.normal(size=(512, 8)))[0].T  # 8 orthonormal directions
    x = rng.normal(size=(2000, 8)) * np.arange(8, 0, -1) @ basis + 0.01 * rng.normal(size=(2000, 512)) + 3.0
    pca = PCA.fit(x, 8)
    assert pca.comp.shape == (8, 512) and pca.explained > 0.99
    z = pca(x[:5].astype(np.float32))
    back = z @ pca.comp + pca.mean
    assert np.abs(back - x[:5]).max() < 0.1  # 8 components reconstruct the data
    zt = pca(torch.as_tensor(x[:5], dtype=torch.float16))
    assert np.allclose(zt.numpy(), z, atol=0.05)
    m = make_driveformer(n_cams=2, feat_dim=8)  # the model takes the compressed width
    out = m(torch.randn(1, HIST, 2, 15, 8), torch.zeros(1, HIST), torch.zeros(1, HIST, 12), torch.zeros(1, 7))
    assert out[0].shape == (1, 3)


def test_checkpointed_training_pass_matches_plain_pass():
    torch.manual_seed(0)
    m = make_driveformer(n_cams=2, feat_dim=16).train()
    for mod in m.modules():  # no dropout, so both paths are deterministic
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
        if isinstance(mod, torch.nn.MultiheadAttention):
            mod.dropout = 0.0
    args = (torch.randn(2, HIST, 2, 15, 16), torch.rand(2, HIST), torch.randn(2, HIST, 12), torch.zeros(2, 7))
    out = m(*args)  # training + grad: checkpointed layers
    with torch.no_grad():
        ref = m(*args)  # plain encoder
    for a, b in zip(out, ref):
        assert torch.allclose(a, b, atol=1e-5)
    out[0].sum().backward()
    assert m.encoder.layers[0].linear1.weight.grad is not None


def test_pedal_loss_recovers_from_a_saturated_brake():
    from metatraffic3d.driving.policy import bc_loss

    logits = torch.tensor([[0.0, -30.0]], requires_grad=True)  # brake squashed deep into sigmoid's flat end
    mean = torch.stack([torch.zeros(1), torch.sigmoid(logits[:, 0]), torch.sigmoid(logits[:, 1])], dim=1)
    target = torch.tensor([[0.0, 0.0, 1.0]])
    gear_logits, gear = torch.zeros(1, 7), torch.tensor([3])
    bc_loss(mean, gear_logits, target, gear)[0].backward(retain_graph=True)
    assert abs(float(logits.grad[0, 1])) < 1e-9  # L1 on the sigmoid output: no signal at all
    logits.grad = None
    bc_loss(mean, gear_logits, target, gear, pedal_logits=logits)[0].backward()
    assert float(logits.grad[0, 1]) < -0.5  # cross-entropy on the logit: full-strength push to brake


def test_focus_weight_counts_in_the_steering_loss_but_not_in_its_metric():
    from metatraffic3d.driving.policy import bc_loss

    mean = torch.tensor([[0.0, 0.5, 0.0], [0.0, 0.5, 0.0]])
    target = torch.tensor([[0.2, 0.5, 0.0], [0.0, 0.5, 0.0]])  # the first one leaves the preview
    gear_logits, gear = torch.zeros(2, 7), torch.tensor([3, 3])
    plain, m0 = bc_loss(mean, gear_logits, target, gear)
    focus, m1 = bc_loss(mean, gear_logits, target, gear, w_steer=torch.tensor([5.0, 1.0]))
    assert m1["steer_l1"] == pytest.approx(m0["steer_l1"])
    # only the steering term of the off-preview step grows: 2 * 0.2 * (turn weight 4) * 4 more, over 2 steps
    assert float(focus - plain) == pytest.approx(2 * 0.2 * 4 * 4 / 2, rel=1e-4)


def test_one_pedal_rule_turns_half_pressed_pedals_into_a_decision():
    from metatraffic3d.driving.policy import pick_one_pedal

    assert pick_one_pedal(np.array([0.1, 0.09, 0.07])).tolist() == pytest.approx([0.1, 0.09, 0.0])
    assert pick_one_pedal(np.array([0.0, 0.06, 0.15])).tolist() == pytest.approx([0.0, 0.0, 0.15])
    raw = np.array([0.0, 0.3, 0.0], np.float32)
    assert pick_one_pedal(raw) is not raw  # the network output is not changed in place


def test_rl_explores_around_the_run_time_action_with_one_pedal():
    pytest.importorskip("mujoco")
    from metatraffic3d.driving.policy import pick_one_pedal
    from metatraffic3d.driving.rl import action_dist, to_control

    mean = torch.tensor([[0.1, 0.30, 0.02], [-0.2, 0.05, 0.40]])
    d = action_dist(mean, torch.full((3,), -2.3))  # std 0.1
    for i in range(2):  # without noise RL drives exactly as the policy does at run time
        assert to_control(d.mean[i].numpy()).tolist() == pytest.approx(pick_one_pedal(mean[i].numpy()).tolist())
    ctl = np.array([to_control(x) for x in d.sample((2000,))[:, 0].numpy()])
    assert not ((ctl[:, 1] > 0) & (ctl[:, 2] > 0)).any()  # never both pedals
    assert (ctl[:, 2] > 0).mean() < 0.01  # noise (almost) never taps a brake whose mean is near 0


def test_rl_in_speed_mode_explores_the_speed_target_it_drives_with():
    pytest.importorskip("mujoco")
    from metatraffic3d.driving.rl import speed_dist
    from metatraffic3d.driving.transformer import target_speed

    mean = torch.tensor([[0.1, 0.3, 0.0], [-0.2, 0.0, 0.5]])
    out = torch.tensor([0.4, -1.0], requires_grad=True)
    d = speed_dist(mean, out, torch.full((3,), math.log(0.25)))
    assert d.mean.flatten().tolist() == pytest.approx([0.1, 0.4, -0.2, -1.0])  # no noise: the run-time steer and target
    assert target_speed(float(d.mean[0, 1]), 5.0) == pytest.approx(5.0 + 0.6 * 0.4 * 2.0)
    d.log_prob(d.sample()).sum().backward()
    assert out.grad is not None and out.grad.abs().sum() > 0  # the policy gradient reaches the speed head


def test_target_speed_head_and_checkpoints_from_before_it():
    from metatraffic3d.driving.transformer import load_weights

    m = make_driveformer(n_cams=2, feat_dim=16)
    m(torch.randn(3, HIST, 2, 15, 16), torch.zeros(3, HIST), torch.zeros(3, HIST, 12), torch.zeros(3, 7))
    assert m.last_speed.shape == (3,) and m.last_ctl.shape == (3, 5)
    (m.last_speed.sum() + m.last_ctl.sum()).backward()
    assert m.speed_head.weight.grad is not None and m.ctl_head.weight.grad is not None
    old = {k: v for k, v in m.state_dict().items() if not k.startswith(("speed_head", "ctl_head"))}
    fresh = make_driveformer(n_cams=2, feat_dim=16)
    load_weights(fresh, old)  # an older checkpoint loads; only the new heads start untrained
    assert torch.equal(fresh.act_head.weight, m.act_head.weight)
    with pytest.raises(AssertionError):
        load_weights(fresh, {k: v for k, v in old.items() if not k.startswith("act_head")})


def test_cruise_control_is_the_autopilots_and_keeps_pushing_from_a_standstill():
    from metatraffic3d.driving.control import SpeedControl, SpeedDriver

    def old_expert(state, v_ref, speed, pitch, a_adv, dt=0.1):  # the autopilot's pedals before control.py
        err = v_ref - speed
        grade = 9.81 * np.sin(-pitch)
        if v_ref < 0.2 and speed < 0.6:
            state[0] = 0.0
            return 0.0, 0.45
        if err < -0.4 or a_adv < -1.5:
            state[0] = 0.0
            return 0.0, float(np.clip(-a_adv / 7.0 + max(-err, 0.0) * 0.15, 0.05, 1.0))
        state[0] = float(np.clip(state[0] + err * dt, -3.0, 3.0))
        return float(np.clip(0.12 * err + 0.05 * state[0] + 0.03 * grade + 0.04 * v_ref / 10.0, 0.0, 1.0)), 0.0

    rng = np.random.default_rng(0)
    ctl, ref = SpeedControl(), [0.0]
    for _ in range(500):
        v_ref, speed, pitch, a = rng.uniform(0, 15), rng.uniform(0, 15), rng.uniform(-0.1, 0.1), rng.uniform(-8, 2.5)
        assert ctl(v_ref, speed, pitch, 0.1, accel=a) == pytest.approx(old_expert(ref, v_ref, speed, pitch, a))
    # an agent that asks for 3 m/s while standing on a slope gets more throttle every step until it moves
    ctl.reset()
    pushes = [ctl(3.0, 0.0, -0.07, 0.1)[0] for _ in range(10)]  # (until the integral is full)
    assert all(b > a for a, b in zip(pushes, pushes[1:]))
    assert ctl(0.0, 5.0, 0.0, 0.1)[1] > 0.5  # asking for a stop at speed brakes hard
    drv, state = SpeedDriver(), np.zeros(12, np.float32)
    state[0], state[4] = 8.0 / 15.0, 1.0  # 8 m/s in first gear (index 2 of R N 1-5 is state[4])
    throttle, brake, gear = drv(8.0, state)
    assert gear == 3 and brake == 0.0  # the gearbox shifts up to second


def test_speed_target_round_trip_and_why_it_is_an_acceleration():
    from metatraffic3d.driving.transformer import target_output, target_speed

    speed = torch.tensor([0.0, 2.0, 8.5, 12.0, 6.0])
    v_ref = torch.tensor([0.0, 3.0, 8.0, 12.0, 2.0])  # hold, pull away, ease off, cruise, brake
    for target in ("accel", "speed"):
        out = target_output(v_ref, speed, target)
        back = [target_speed(float(o), float(v), target) for o, v in zip(out, speed)]
        assert back == pytest.approx(v_ref.tolist(), abs=1e-5)
    # copying the speedometer is almost right as a target speed and plainly wrong as an acceleration
    copy = target_output(speed, speed, "speed")
    assert float((copy - target_output(v_ref, speed, "speed")).abs().mean()) * 10.0 < 1.5  # m/s
    assert float(target_output(v_ref, speed, "accel")[4]) * 2.0 < -6.0  # the braking it must see


def test_waiting_at_the_line_is_learned_as_a_stop_and_held_with_slack():
    """At a red light the autopilot asks for ~0.16 m/s and cruise control holds it (band 0.2 m/s).
    Learned as-is, a 0.05 m/s overshoot releases the brake and the policy creeps over the line."""
    from metatraffic3d.driving.control import HOLD, POLICY_HOLD, SpeedControl, held
    from metatraffic3d.driving.transformer import target_output, target_speed

    speed = torch.tensor([0.0, 0.3, 0.8, 0.0, 0.0])
    v_ref = torch.tensor([0.16, 0.1, 0.1, 0.9, 0.25])  # waiting, stopping, slowing, moving off, inching up
    assert held(v_ref, speed).tolist() == pytest.approx([0.0, 0.0, 0.1, 0.9, 0.25])
    out = target_output(v_ref, speed, "accel")
    assert target_speed(float(out[0]), 0.0) == 0.0  # the wait is a stop, not 0.16 m/s
    assert target_speed(float(out[3]), 0.0) == pytest.approx(0.9)  # moving off is untouched
    ctl, wide = SpeedControl(), SpeedControl(POLICY_HOLD)
    throttle, brake = ctl(0.21, 0.0, 0.0, 0.1)
    assert throttle > 0.0 and brake == 0.0  # 0.05 m/s too much: the brake lets go
    assert wide(0.21, 0.0, 0.0, 0.1) == (0.0, 0.45)
    assert wide(0.9, 0.0, 0.0, 0.1)[0] > 0.0  # it still moves off
    assert wide(0.4, 0.7, 0.0, 0.1) != (0.0, 0.45)  # and the band only holds a car that is (nearly) stopped
    assert HOLD < POLICY_HOLD < 0.8


def test_detail_tokens_start_silent_and_learn():
    """A warm start that adds detail tokens drives exactly as before until training moves them."""
    from metatraffic3d.driving.transformer import load_weights

    torch.manual_seed(0)
    old = make_driveformer(n_cams=2, feat_dim=16).eval()
    new = make_driveformer(n_cams=2, feat_dim=16, detail_dim=8).eval()
    load_weights(new, old.state_dict())
    x = (torch.randn(3, HIST, 2, 15, 16), torch.zeros(3, HIST), torch.randn(3, HIST, 12), torch.randn(3, 7))
    det = torch.rand(3, HIST, 2, 15, 8)
    assert torch.allclose(old(*x)[0], new(*x, det)[0], atol=1e-6)
    new.train()
    new(*x, det)[0].sum().backward()
    assert new.det_proj.weight.grad.abs().sum() > 0


def test_light_reader_learns_from_its_label_only():
    """The light reader's verdict goes to the policy, but only the junction-control label trains it."""
    torch.manual_seed(0)
    m = make_driveformer(n_cams=2, feat_dim=16, detail_dim=8).train()
    with torch.no_grad():
        m.light_proj.weight.normal_()  # as after training: the policy listens to the reader
    x = (torch.randn(3, HIST, 2, 15, 16), torch.zeros(3, HIST), torch.randn(3, HIST, 12), torch.randn(3, 7))
    det = torch.rand(3, HIST, 2, 15, 8)
    mean = m(*x, det)[0]
    assert m.last_ctl.shape == (3, 5)
    mean.sum().backward()
    assert all(p.grad is None or not p.grad.any() for p in m.light.parameters())  # the action loss leaves it alone
    assert m.light_proj.weight.grad.abs().sum() > 0  # but the policy learns how to use its verdict
    m.zero_grad()
    m(*x, det)
    torch.nn.functional.cross_entropy(m.last_ctl, torch.tensor([0, 3, 4])).backward()
    assert m.light[0].weight.grad.abs().sum() > 0


def test_blind_wheel_hides_the_steering_angle_only():
    """With blind_wheel the policy cannot copy the wheel angle it already has (state[9])."""
    from metatraffic3d.driving.transformer import WHEEL

    torch.manual_seed(0)
    x = [torch.randn(2, HIST, 2, 15, 16), torch.zeros(2, HIST), torch.randn(2, HIST, 12), torch.randn(2, 7)]
    other = x[2].clone()
    other[..., WHEEL] += 1.0
    for blind in (True, False):
        m = make_driveformer(n_cams=2, feat_dim=16, blind_wheel=blind).eval()
        with torch.no_grad():
            same = torch.allclose(m(*x)[0], m(x[0], x[1], other, x[3])[0])
        assert same == blind
    m = make_driveformer(n_cams=2, feat_dim=16, blind_wheel=True).eval()
    speed = x[2].clone()
    speed[..., 0] += 1.0  # the rest of the state still counts
    with torch.no_grad():
        assert not torch.allclose(m(*x)[0], m(x[0], x[1], speed, x[3])[0])
    assert "state_keep" not in m.state_dict()  # old checkpoints load into either kind


def test_route_preview_starts_silent_and_skips_recordings_without_it():
    """The route preview rides after the route command: a warm start drives as before, a command
    vector without a preview (older recordings, zeros) adds nothing, and the preview can be learned."""
    from metatraffic3d.driving.transformer import load_weights

    torch.manual_seed(0)
    old = make_driveformer(n_cams=2, feat_dim=16).eval()
    new = make_driveformer(n_cams=2, feat_dim=16, route_dim=14).eval()
    load_weights(new, old.state_dict())  # a checkpoint from before the preview
    x = [torch.randn(2, HIST, 2, 15, 16), torch.zeros(2, HIST), torch.randn(2, HIST, 12)]
    cmd = torch.cat([torch.randn(2, 7), torch.randn(2, 14)], 1)
    with torch.no_grad():
        assert torch.allclose(new(*x, cmd)[0], old(*x, cmd[:, :7])[0], atol=1e-6)
        assert torch.allclose(old(*x, cmd)[0], old(*x, cmd[:, :7])[0])  # old models ignore the preview
        new.route_proj[2].weight.normal_()
        assert not torch.allclose(new(*x, cmd)[0], old(*x, cmd[:, :7])[0], atol=1e-4)
        blank = cmd.clone()
        blank[:, 7:] = 0.0
        assert torch.allclose(new(*x, blank)[0], old(*x, cmd[:, :7])[0], atol=1e-6)
    new.train()
    new(*x, cmd)[0].sum().backward()
    assert new.route_proj[0].weight.grad.abs().sum() > 0


def test_turn_cap_reads_the_route_command():
    from metatraffic3d.driving.transformer import turn_capped

    cmd = np.zeros(7, np.float32)
    cmd[1], cmd[6] = 1.0, 0.18  # left in 18 m
    assert turn_capped(12.0, cmd, 6.0) == 6.0 and turn_capped(4.0, cmd, 6.0) == 4.0
    cmd[6] = 0.4  # left in 40 m: not yet
    assert turn_capped(12.0, cmd, 6.0) == 12.0
    cmd[1], cmd[3], cmd[6] = 0.0, 1.0, 0.1  # straight on: no cap
    assert turn_capped(12.0, cmd, 6.0) == 12.0


def test_colour_tokens_find_a_small_lamp_in_its_cell():
    from metatraffic3d.driving.transformer import DETAIL, colour_tokens

    img = np.full((2, 96, 160, 3), 90, np.uint8)  # grey street
    img[0, 20:22, 120:122] = (250, 30, 25)  # a 2 x 2 px red lamp: cell row 0, column 3, sub-cell (1, 1)
    img[1, 50:52, 10:12] = (40, 230, 120)  # a green one: row 1, column 0, sub-cell (1, 0)
    c = colour_tokens(img)
    assert c.shape == (2, 15, DETAIL) and c.dtype == np.uint8
    red = c[0].reshape(15, 4, 3)[..., 0]
    assert red.argmax() == 3 * 4 + 3 and red.max() > 200 and np.sort(red.ravel())[-2] == 0
    green = c[1].reshape(15, 4, 3)[..., 1]
    assert green.argmax() == 5 * 4 + 2 and green.max() > 100


def test_stop_output_is_new_and_older_checkpoints_still_load():
    from metatraffic3d.driving.transformer import load_weights

    m = make_driveformer(n_cams=2, feat_dim=16).eval()
    old = {k: v for k, v in m.state_dict().items() if not k.startswith("hold_head")}
    fresh = make_driveformer(n_cams=2, feat_dim=16).eval()
    load_weights(fresh, old)  # a checkpoint from before the stop output: only that head starts untrained
    b, t = 3, 4
    img, ages = torch.randn(b, t, 2, 15, 16), torch.zeros(b, t)
    with torch.no_grad():
        fresh(img, ages, torch.zeros(b, t, 12), torch.zeros(b, 7))
    assert fresh.last_hold.shape == (b,)


def test_stop_sign_means_stop_then_go():
    """Standing at a stop sign, a policy whose stop output keeps saying stop moves off after the wait,
    and is not stopped again while it pulls away; at a red light, or rolling, it never is overruled."""
    from metatraffic3d.driving.control import RELEASE_S, STOP_DOMAIN, STOP_SIGN_WAIT, StopSign

    rule = StopSign(0.1)
    n_wait = round(STOP_SIGN_WAIT / 0.1)
    assert all(rule(True, 0.0, 0.99) for _ in range(n_wait - 1))  # stopping is still a stop
    assert not rule(True, 0.0, 0.99)  # then it goes
    assert not any(rule(True, 0.6, 0.99) for _ in range(round(RELEASE_S / 0.1) - 1))  # and keeps going
    assert rule(True, 0.6, 0.99)  # (for RELEASE_S s at most)
    rule.reset()
    assert all(rule(True, 0.0, 0.99) for _ in range(n_wait - 1)) and not rule(True, 0.0, 0.99)
    rule(True, STOP_DOMAIN + 1.0, 0.99)  # (the runner ignores the stop output this fast)
    assert rule(True, 0.0, 0.99)  # pulled away, it obeys the stop output again
    assert not rule(False, 0.0, 0.99)  # a go is a go
    red = StopSign(0.1)
    assert all(red(True, 0.0, 0.02) for _ in range(300))  # a red light: wait as long as it says
    rolling = StopSign(0.1)
    assert all(rolling(True, 0.5, 0.99) for _ in range(100))  # not yet stopped: stop first
    off = StopSign(0.1, wait=0.0)
    assert all(off(True, 0.0, 0.99) for _ in range(300))


def test_full_stop_at_a_stop_sign_and_at_the_destination():
    """Within 4 m of a stop sign's line the car must get below 0.3 m/s once (then the stop output
    decides again); arriving, it stops; inside a junction or with no sign, nothing is imposed."""
    from metatraffic3d.driving.control import FullStop

    def cmd(dist, arrive=False):
        c = np.zeros(7, np.float32)
        c[5 if arrive else 2], c[6] = 1.0, dist / 100.0
        return c

    rule = FullStop()
    assert not rule(5.0, cmd(20.0), 0.99) and not rule(2.0, cmd(6.0), 0.99)  # still approaching
    assert rule(1.0, cmd(3.5), 0.99) and rule(0.5, cmd(3.0), 0.99)  # rolling up to the line: stop
    assert not rule(0.2, cmd(2.9), 0.99)  # stopped at the line: done
    assert not rule(1.0, cmd(1.0), 0.99) and not rule(2.0, cmd(0.0), 0.99)  # going on, into the junction
    assert not rule(5.0, cmd(80.0), 0.99) and rule(1.0, cmd(3.0), 0.99)  # the next street's sign: again
    rule.reset()
    assert not rule(1.0, cmd(3.0), 0.02)  # no stop sign (a green light, a red one is the stop output's)
    assert rule(3.0, cmd(3.0, arrive=True), 0.0) and not rule(3.0, cmd(30.0, arrive=True), 0.0)


def test_route_pursuit_is_the_autopilots_steering_on_the_preview():
    """Pure pursuit on the 7 preview points reproduces ExpertDriver._steer on the full path (bends of
    10-40 m radius starting beside the car, both ways, from walking pace to 50 km/h); the correction
    starts at 0."""
    from types import SimpleNamespace

    from metatraffic3d.driving.env import EGO_LENGTH, ROUTE_AHEAD, ROUTE_SCALE
    from metatraffic3d.driving.expert import ExpertDriver
    from metatraffic3d.driving.transformer import route_pursuit
    from metatraffic3d.geometry import Polyline

    biggest = 0.0
    for radius in (10.0, 20.0, 40.0):
        for side in (1.0, -1.0):
            straight = [(x, 0.0) for x in np.linspace(-15.0, 0.0, 30)]  # the bend starts beside the car
            th = np.linspace(0.0, 1.6, 120)
            arc = [(radius * np.sin(t), side * radius * (1 - np.cos(t))) for t in th[1:]]
            path = np.array(straight + arc)
            pl = Polyline(path)
            s0, _ = pl.project((EGO_LENGTH / 2, 0.0))
            route = np.concatenate([pl.point_at(s0 + d) for d in ROUTE_AHEAD]) / ROUTE_SCALE
            for v in (1.0, 6.0, 14.0):
                want = ExpertDriver._steer(None, SimpleNamespace(x=0.0, y=0.0, yaw=0.0, speed=v), path)
                got = route_pursuit(torch.tensor(route[None], dtype=torch.float32), torch.tensor([v]))
                assert float(got[0]) == pytest.approx(want, abs=0.04), (radius, side, v)
                biggest = max(biggest, abs(want))
    assert biggest > 0.3  # (real bends, not only straights)
    assert float(route_pursuit(torch.zeros(1, 14), torch.tensor([5.0]))[0]) == 0.0  # no preview: no pursuit

    torch.manual_seed(0)
    m = make_driveformer(n_cams=2, feat_dim=16, route_dim=14, route_steer=True).eval()
    torch.nn.init.zeros_(m.act_head.weight)
    torch.nn.init.zeros_(m.act_head.bias)
    b, t = 2, 4
    cmd = torch.zeros(b, 21)
    cmd[:, 7:] = torch.tensor(route, dtype=torch.float32)
    states = torch.zeros(b, t, 12)
    states[..., 0] = 6.0 / 15.0
    with torch.no_grad():
        mean = m(torch.randn(b, t, 2, 15, 16), torch.zeros(b, t), states, cmd)[0]
    assert torch.allclose(mean[:, 0], m.last_pursuit, atol=1e-3)  # a zero correction steers by pure pursuit


def test_lane_decision_moves_pure_pursuit_over_a_lane():
    """The recorded decision (the autopilot's path a lane to the side of the preview, away from
    junctions), pure pursuit on the preview moved over with the lane-change look-ahead (the
    autopilot's steering toward the next lane), and the model's own decision: only when sure, held
    with less once moving; a warm start keeps its lane."""
    from types import SimpleNamespace

    from metatraffic3d.driving.env import EGO_LENGTH, N_CMD, ROUTE_AHEAD, ROUTE_SCALE
    from metatraffic3d.driving.expert import CHANGE_LOOK, ExpertDriver
    from metatraffic3d.driving.transformer import (
        LANE_W,
        guided_look,
        lane_decision,
        lane_label,
        load_weights,
        route_pursuit,
        shift_route,
    )

    def preview(y):  # a straight path y m to the left, as env.route_preview gives it
        return np.concatenate([(EGO_LENGTH / 2 + d, y) for d in ROUTE_AHEAD]) / ROUTE_SCALE

    cmd = np.zeros((6, N_CMD + 14), np.float32)
    cmd[:, N_CMD - 1] = 0.5  # 50 m to the junction
    cmd[:, N_CMD:] = preview(0.0)
    cmd[4, N_CMD - 1] = 0.1  # 10 m: lanes end in turns there
    exp = np.stack([preview(y) for y in (3.5, -3.4, 0.6, 3.5, 3.5, 0.0)]).astype(np.float32)
    exp[5] = 0.0  # no path recorded
    assert list(lane_label(cmd, exp)) == [1, 2, 0, 1, -1, -1]

    route = torch.tensor(preview(0.0)[None], dtype=torch.float32)
    for k, side in ((1, 1.0), (2, -1.0)):
        moved, look = shift_route(route, torch.tensor([k]))
        assert float(look[0]) == CHANGE_LOOK
        path = np.array([(x, side * LANE_W) for x in np.linspace(-5.0, 60.0, 80)])
        for v in (3.0, 8.0):
            want = ExpertDriver._steer(None, SimpleNamespace(x=0.0, y=0.0, yaw=0.0, speed=v), path, CHANGE_LOOK)
            got = float(route_pursuit(moved, torch.tensor([v]), look)[0])
            assert got == pytest.approx(want, abs=0.03) and side * got > 0.1
    kept, look = shift_route(route, torch.tensor([0]))
    assert torch.equal(kept, route) and float(look[0]) == 0.0
    assert float(shift_route(torch.zeros(1, 14), torch.tensor([1]))[0].abs().sum()) == 0.0  # no preview: nothing
    # a preview in the next lane (a move the route needs): the autopilot's lane-change look-ahead, not full lock
    over = torch.tensor(preview(-LANE_W)[None], dtype=torch.float32)
    assert float(guided_look(torch.tensor([1.0]))[0]) == CHANGE_LOOK and float(guided_look(torch.tensor([0.0]))[0]) == 0.0
    path = np.array([(x, -LANE_W) for x in np.linspace(-5.0, 60.0, 80)])
    want = ExpertDriver._steer(None, SimpleNamespace(x=0.0, y=0.0, yaw=0.0, speed=0.0), path, CHANGE_LOOK)
    got = float(route_pursuit(over, torch.tensor([0.0]), guided_look(torch.tensor([1.0])))[0])
    assert got == pytest.approx(want, abs=0.03) and -0.4 < got < -0.1
    assert float(route_pursuit(over, torch.tensor([0.0]))[0]) < -0.8  # at 5 m

    sure, unsure = torch.tensor([[0.0, 3.0, 0.0]]), torch.tensor([[0.3, 0.6, 0.0]])  # p(left) 0.91, 0.45
    far, near = torch.tensor([50.0]), torch.tensor([10.0])
    assert int(lane_decision(sure, far)[0]) == 1 and int(lane_decision(sure, near)[0]) == 0
    assert int(lane_decision(unsure, far)[0]) == 0 and int(lane_decision(unsure, far, torch.tensor([1]))[0]) == 1
    split = torch.tensor([[0.0, 0.2, -0.3]])  # keep 0.34, left 0.41, right 0.25: no lane likely enough
    assert int(lane_decision(split, far)[0]) == 0
    assert int(lane_decision(split, far, move=0.5)[0]) == 1 and int(lane_decision(split, near, move=0.5)[0]) == 0
    calm = torch.tensor([[1.0, 0.0, 0.0]])  # move 0.42: below 0.5, enough to stay with a move under way
    assert int(lane_decision(calm, far, move=0.5)[0]) == 0
    assert int(lane_decision(calm, far, torch.tensor([1]), move=0.5)[0]) == 1
    no_left, no_right = torch.tensor([[0.0, 1.0]]), torch.tensor([[1.0, 0.0]])  # the map's lanes beside
    assert int(lane_decision(sure, far, beside=no_left)[0]) == 0 and int(lane_decision(sure, far, beside=no_right)[0]) == 1
    # move: only the sides the map has count to start one ...
    assert int(lane_decision(split, far, move=0.5, beside=no_left)[0]) == 0  # right alone: 0.25
    assert int(lane_decision(sure, far, move=0.5, beside=no_left)[0]) == 0  # left wished, none there
    assert int(lane_decision(split, far, move=0.5, beside=torch.zeros(1, 2))[0]) == 0
    # ... but both keep one under way going (6:2: left 0.13 + right 0.04 >= 0.15)
    dip = torch.log(torch.tensor([[0.83, 0.13, 0.04]]))
    assert int(lane_decision(dip, far, torch.tensor([1]), move=0.3, beside=no_right)[0]) == 1
    assert int(lane_decision(dip, far, torch.tensor([0]), move=0.3, beside=no_right)[0]) == 0
    assert int(lane_decision(calm, far, torch.tensor([2]), move=0.5, beside=no_left)[0]) == 2  # staying on: 0.42
    assert int(lane_decision(calm, far, torch.tensor([1]), move=0.5, beside=no_left)[0]) == 0  # the left is gone
    slow, fast = torch.tensor([0.3]), torch.tensor([5.0])  # m/s: a move starts only once the car is moving
    assert int(lane_decision(sure, far, move=0.5, speed=slow)[0]) == 0
    assert int(lane_decision(sure, far, move=0.5, speed=fast)[0]) == 1
    assert int(lane_decision(sure, far, torch.tensor([0]), move=0.5, speed=slow)[0]) == 0
    assert int(lane_decision(sure, far, torch.tensor([1]), move=0.5, speed=slow)[0]) == 1  # one under way goes on
    # fresh (no move for a while): a wish for the missing side counts towards a move to the side the map has
    yes, no = torch.tensor([True]), torch.tensor([False])
    assert int(lane_decision(sure, far, torch.tensor([0]), move=0.5, beside=no_left, fresh=yes)[0]) == 2
    assert int(lane_decision(sure, far, torch.tensor([0]), move=0.5, beside=no_left, fresh=no)[0]) == 0  # just moved
    assert int(lane_decision(sure, far, torch.tensor([0]), move=0.5, beside=torch.zeros(1, 2), fresh=yes)[0]) == 0
    assert int(lane_decision(sure, near, torch.tensor([0]), move=0.5, beside=no_left, fresh=yes)[0]) == 0
    assert int(lane_decision(calm, far, torch.tensor([0]), move=0.5, beside=no_left, fresh=yes)[0]) == 0  # 0.42

    torch.manual_seed(0)
    old = make_driveformer(n_cams=2, feat_dim=16, route_dim=14, route_steer=True).eval()
    m = make_driveformer(n_cams=2, feat_dim=16, route_dim=14, route_steer=True, lane_shift=True).eval()
    load_weights(m, old.state_dict())  # a checkpoint from before the decision
    b, t = 1, 4
    c = torch.tensor(cmd[:1])
    states = torch.zeros(b, t, 12)
    states[..., 0] = 6.0 / 15.0
    x = (torch.randn(b, t, 2, 15, 16), torch.zeros(b, t), states, c)
    with torch.no_grad():
        assert torch.allclose(m(*x)[0], old(*x)[0], atol=1e-5) and int(m.last_lane_k[0]) == 0
        torch.nn.init.zeros_(m.act_head.weight)
        torch.nn.init.zeros_(m.act_head.bias)
        m(*x, lane=torch.tensor([1]))
        moved, look = shift_route(route, torch.tensor([1]))
        assert float(m.last_pursuit[0]) == pytest.approx(float(route_pursuit(moved, torch.tensor([6.0]), look)[0]), abs=1e-5)
        m.lane_head.bias.copy_(torch.tensor([0.0, 0.0, 4.0]))  # sure: one lane right
        steer = m(*x)[0][0, 0]
        assert int(m.last_lane_k[0]) == 2 and float(steer) < -0.1


def test_stuck_holds_drop_dead_ends_but_keep_waits_at_junctions():
    from metatraffic3d.driving.train_bc import STUCK_HOLD, stuck_holds

    n = 3 * STUCK_HOLD
    v, target, dist = np.full(n, 8.0), np.full(n, 8.0), np.full(n, 80.0)
    v[100:100 + STUCK_HOLD + 50] = 0.0  # stuck mid-block: the autopilot holds for over 30 s
    target[100:100 + STUCK_HOLD + 50] = 0.0
    v[-STUCK_HOLD - 20:] = 0.0  # as long a wait, but at a red light 3 m from the line
    target[-STUCK_HOLD - 20:] = 0.0
    dist[-STUCK_HOLD - 20:] = 3.0
    v[20:60], target[20:60] = 0.0, 0.0  # a short stop far from a junction (traffic)
    target[70:80] = np.nan  # no label recorded
    out = stuck_holds(v, target, dist)
    assert out[100:100 + STUCK_HOLD + 50].all()
    assert out.sum() == STUCK_HOLD + 50
    v[300:310] = 1.2  # under DAgger the policy creeps a little while the autopilot still says stop
    assert stuck_holds(v, target, dist).sum() == STUCK_HOLD + 50


def test_unfreeze_creeps_on_mid_block_but_not_at_lights_or_junctions():
    from metatraffic3d.driving.control import (
        CREEP,
        JUNCTION_WAIT,
        STOP_DOMAIN,
        UNFREEZE_DIST,
        UNFREEZE_S,
        UNFREEZE_WAIT,
        Unfreeze,
    )

    rule = Unfreeze(0.1)
    steps = int(UNFREEZE_WAIT / 0.1)
    assert all(rule(True, 0.0, 0.1, 80.0) for _ in range(steps - 1))  # stands still, nothing to wait for ...
    assert not rule(True, 0.0, 0.1, 80.0) and rule.release > 0  # ... then the stop output is overruled
    assert not any(rule(True, 0.8, 0.1, 80.0) for _ in range(int(UNFREEZE_S / 0.1) - 2))  # crawling on
    assert rule(True, 0.8, 0.1, 80.0) or rule(True, 0.8, 0.1, 80.0)  # until the release runs out
    rule.reset()
    assert not rule(False, 0.0, 0.1, 80.0)  # never stops a car the stop output lets go
    rule.reset()
    rule(True, 0.0, 0.1, 80.0)
    assert rule(True, STOP_DOMAIN, 0.1, 80.0) and rule.still == 0.0  # moving: the clock restarts
    red = Unfreeze(0.1)  # at a red light (the reader sure of it), or near a junction: waits as long as needed
    near = Unfreeze(0.1)
    for _ in range(10 * steps):
        assert red(True, 0.0, 0.9, 80.0) and near(True, 0.0, 0.1, UNFREEZE_DIST - 1.0)
    off = Unfreeze(0.1, wait=0.0)
    assert all(off(True, 0.0, 0.1, 80.0) for _ in range(10 * steps))
    # creep: inching on below CREEP counts as standing (by default only a standstill does)
    inch, plain = Unfreeze(0.1, creep=CREEP), Unfreeze(0.1)
    assert all(inch(True, 0.3, 0.1, 80.0) for _ in range(steps - 1))
    assert not inch(True, 0.3, 0.1, 80.0) and inch.release > 0
    assert all(plain(True, 0.3, 0.1, 80.0) for _ in range(10 * steps))
    inch.reset()
    assert all(inch(True, CREEP, 0.1, 80.0) for _ in range(10 * steps))  # faster than that: still moving
    # near_wait: nearer the junction, once the reader has been sure of green (or no light) that long
    near = Unfreeze(0.1, near_wait=JUNCTION_WAIT)
    for _ in range(int(30.0 / 0.1)):
        assert near(True, 0.0, 0.9, 2.4)  # a red: waits as long as it lasts
    go = int(JUNCTION_WAIT / 0.1)
    assert all(near(True, 0.0, 0.1, 2.4) for _ in range(go - 1))  # green: the autopilot rarely stands longer
    assert not near(True, 0.0, 0.1, 2.4) and near.release > 0
    near.reset()
    for k in range(go + 10):  # amber or red again on the way: the clock restarts
        assert near(True, 0.0, 0.9 if k == go // 2 else 0.1, 2.4)
