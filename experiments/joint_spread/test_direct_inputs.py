"""CPU regression check for the two optional A_width32 input paths."""
import tempfile
from pathlib import Path

import torch

from joint_widths import DIRECT_ARMS, ENV, HISTORY, JointModel, NightViT, SEED


def test_direct_inputs():
    with tempfile.TemporaryDirectory() as folder, torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        checkpoint = Path(folder) / 'vit.pt'
        torch.save({'model': NightViT().state_dict()}, checkpoint)
        images = torch.randn(2, 4, 15, 256, 256)
        images[:, :, -2:] = 1
        local = torch.randn(84, 256, 256)
        torch.manual_seed(SEED)
        with torch.no_grad():
            baseline = JointModel(checkpoint, 32).eval()(images, local)[0]
        for options in DIRECT_ARMS.values():
            torch.manual_seed(SEED)
            model = JointModel(checkpoint, **options).eval()
            u = model.unet
            first, final = u.full[0], u.up256[0]
            history = options.get('direct_history', False)
            maps = options.get('direct_maps', False)
            assert first.in_channels == len(ENV) + len(HISTORY) * history
            assert final.in_channels == 96 + 2 * maps
            spread, outputs = model(images, local)
            assert not outputs
            torch.testing.assert_close(spread, baseline, rtol=1e-4, atol=2e-5)
            spread.square().mean().backward()
            if history:
                assert (first.weight.grad[:, len(ENV):].abs().sum((0, 2, 3, 4)) > 0).all()
            if maps:
                assert (final.weight.grad[:, -2:].abs().sum((0, 2, 3)) > 0).all()
                # Once nonzero, the spread loss must reach both heads without labels.
                with torch.no_grad():
                    final.weight[:, -2:].normal_(std=.01)
                    expected, aux = model(images, local, auxiliary=True)
                    assert len(aux) == 2
                model.zero_grad(set_to_none=True)
                actual = model(images, local)[0]
                torch.testing.assert_close(actual, expected)
                actual.square().mean().backward()
                for head in model.vit.heads:
                    assert head[-1].weight.grad.abs().sum() > 0


if __name__ == '__main__':
    torch.set_num_threads(4)
    test_direct_inputs()
    print('Direct input tests passed')
