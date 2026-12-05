import torch

from wam import WAMDiT, ddim_step, v_to_x0_eps, wam_sample


def tiny_config(**overrides):
    config = dict(
        d_model=64,
        heads=4,
        no_dit_blocks=2,
        in_channels_z=4,
        patch_size=2,
        seq_len=16,
        history_len=3,
        frame_chunk=2,
        action_chunk=4,
        no_actions=6,
        obs_len=6,
        text_dim=8,
        dropout=0.0,
    )
    config.update(overrides)
    return config


def tiny_inputs(model, batch=2, device="cpu"):
    B = batch
    frames = torch.randn(B, model.frame_chunk * 4, 8, 8, device=device)
    actions = torch.randn(B, model.action_chunk, 6, device=device)
    next_states = torch.randn(B, model.frame_chunk, 6, device=device)
    t_obs = torch.randint(0, 10, (B,), device=device)
    t_act = torch.randint(0, 10, (B,), device=device)
    text = torch.randn(B, 8, device=device)
    history = torch.randn(B, 3, 4, 8, 8, device=device)
    past_actions = torch.randn(B, 2, 6, device=device)
    state = torch.randn(B, 6, device=device)
    return frames, actions, next_states, t_obs, t_act, text, history, past_actions, state


def test_wam_forward_shapes():
    torch.manual_seed(0)
    model = WAMDiT(**tiny_config()).eval()
    frames, actions, next_states, t_obs, t_act, text, history, past_actions, state = tiny_inputs(model)

    out_frames, out_actions, out_states = model(
        frames, actions, next_states, t_obs, t_act, text, history, past_actions, state
    )
    assert out_frames.shape == frames.shape
    assert out_actions.shape == actions.shape
    assert out_states.shape == next_states.shape


def test_wam_sample_modes():
    torch.manual_seed(0)
    model = WAMDiT(**tiny_config()).eval()
    B = 2
    alpha_bars = torch.linspace(0.99, 0.01, 10)
    text = torch.randn(B, 8)
    history = torch.randn(B, 3, 4, 8, 8)
    past_actions = torch.randn(B, 2, 6)
    state = torch.randn(B, 6)
    frame_shape = (B, 4, 8, 8)
    action_shape = (B, 4, 6)

    given_actions = torch.randn(B, 4, 6)
    frames, actions, states = wam_sample(
        model, frame_shape, action_shape, 6, alpha_bars, 3, "world", text, history, past_actions, state,
        actions=given_actions,
    )
    assert frames.shape == (B, 8, 8, 8)
    assert actions is None
    assert states.shape == (B, 2, 6)

    frames, actions, states = wam_sample(
        model, frame_shape, action_shape, 6, alpha_bars, 3, "policy", text, history, past_actions, state
    )
    assert frames is None
    assert actions.shape == (B, 4, 6)
    assert states is None

    frames, actions, states = wam_sample(
        model, frame_shape, action_shape, 6, alpha_bars, 3, "joint", text, history, past_actions, state
    )
    assert frames.shape == (B, 8, 8, 8)
    assert actions.shape == (B, 4, 6)
    assert states.shape == (B, 2, 6)


def test_from_config_ignores_unknown_keys():
    config = tiny_config(unknown_option=123, another_removed="x")
    model = WAMDiT.from_config(config)
    assert isinstance(model, WAMDiT)
    assert model.frame_chunk == 2


def test_ddim_step_alpha_bar_prev_one_returns_x0():
    torch.manual_seed(0)
    x_t = torch.randn(2, 3, 4, 4)
    v = torch.randn(2, 3, 4, 4)
    alpha_bar = torch.tensor(0.4)
    expected_x0, _ = v_to_x0_eps(x_t, v, alpha_bar)
    got = ddim_step(x_t, v, alpha_bar, torch.tensor(1.0))
    assert torch.allclose(got, expected_x0, atol=1e-6)


def test_optional_current_frame_and_dino_zero_init():
    torch.manual_seed(0)
    base = WAMDiT(**tiny_config()).eval()
    with_dino = WAMDiT(**tiny_config(dino_dim=16)).eval()
    with_dino.load_state_dict(base.state_dict(), strict=False)
    with_dino.eval()
    with_current = WAMDiT(**tiny_config(current_frame=True)).eval()

    frames, actions, next_states, t_obs, t_act, text, history, past_actions, state = tiny_inputs(base)
    dino = torch.randn(2, 16, 16)

    base_out = base(frames, actions, next_states, t_obs, t_act, text, history, past_actions, state)
    dino_out = with_dino(frames, actions, next_states, t_obs, t_act, text, history, past_actions, state, dino=dino)
    for a, b in zip(base_out, dino_out):
        assert torch.allclose(a, b, atol=1e-5)

    cur_out = with_current(frames, actions, next_states, t_obs, t_act, text, history, past_actions, state)
    assert cur_out[0].shape == frames.shape
    assert cur_out[1].shape == actions.shape
    assert cur_out[2].shape == next_states.shape
