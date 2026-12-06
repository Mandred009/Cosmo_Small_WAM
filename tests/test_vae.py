import torch

from vae_model import Decoder, Encoder, VAE, build_vae


def tiny_config(**overrides):
    config = {
        "image_size": 64,
        "latent_dim": 4,
        "depth": 2,
        "width": 8,
        "res_blocks": 1,
        "activation": "relu",
    }
    config.update(overrides)
    return config


def test_build_vae_respects_width_res_blocks_defaults():
    default = build_vae({"image_size": 64, "latent_dim": 4, "depth": 2, "activation": "relu"})
    assert isinstance(default.encoder, Encoder)
    assert isinstance(default.decoder, Decoder)
    assert default.encoder.model[0].out_channels == 32
    # res_blocks=0: depth 2 gives conv, relu, conv, relu then mean/log_var outside model
    assert len([m for m in default.encoder.model if m.__class__.__name__ == "ResBlock"]) == 0

    custom = build_vae(tiny_config())
    assert custom.encoder.model[0].out_channels == 8
    assert len([m for m in custom.encoder.model if m.__class__.__name__ == "ResBlock"]) == 2
    assert len([m for m in custom.decoder.model if m.__class__.__name__ == "ResBlock"]) == 2


def test_vae_shapes_and_losses():
    torch.manual_seed(0)
    vae = build_vae(tiny_config())
    x = torch.rand(2, 3, 64, 64)

    z_mean, z_log_var, z = vae.encoder(x)
    assert z_mean.shape == (2, 4, 16, 16)
    assert z_log_var.shape == (2, 4, 16, 16)
    assert z.shape == (2, 4, 16, 16)

    out_mean, out_log_var, reconstructed = vae(x)
    assert out_mean.shape == (2, 4, 16, 16)
    assert out_log_var.shape == (2, 4, 16, 16)
    assert reconstructed.shape == x.shape

    kl = vae.kl_loss(out_mean, out_log_var)
    recon = vae.reconstruction_loss(x, reconstructed)
    for loss in (kl, recon):
        assert loss.ndim == 0
        assert torch.isfinite(loss)
        assert loss.item() >= 0


def test_decoder_output_matches_non_divisible_image_size():
    torch.manual_seed(0)
    config = tiny_config(image_size=96, depth=4)
    vae = build_vae(config)
    x = torch.rand(1, 3, 96, 96)
    _, _, reconstructed = vae(x)
    assert reconstructed.shape == x.shape
