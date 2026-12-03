"""Synthetic CPU check of paired starts, diagnostics and the two ViT paths."""
import tempfile
from pathlib import Path

import torch

import projection_study as study


def test_projection():
    with tempfile.TemporaryDirectory() as folder, torch.random.fork_rng(devices=[]):
        torch.manual_seed(4211)
        ck = Path(folder)/'vit.pt'
        torch.save({'model':study.j.NightViT().state_dict()}, ck)
        images = torch.randn(2,4,15,256,256)
        images[:,:,13:] = 1
        truth = torch.rand(1,256,256) < .02
        batch = (images, torch.randn(84,256,256), torch.ones_like(truth),
                 torch.full_like(truth, -1, dtype=torch.int32), truth,
                 torch.stack([truth, truth, torch.ones_like(truth), torch.ones_like(truth)], 1))
        for arch, options in study.ARCH.items():
            model = study.make_model(ck, options, 'cpu')
            shared = study.shared_hash(model)
            weights = model.image_projection.weight.detach().clone()
            for method in study.NEW:
                model = study.make_model(ck, dict(**options, projection_init=method), 'cpu')
                assert study.shared_hash(model) == shared
                p = model.image_projection
                target = .01 if method == 'std01' else (2/192)**.5
                assert abs(p.weight.std().item()/target - 1) < .06
                assert torch.count_nonzero(p.bias) == 0
                if method != 'xavier_uniform':
                    torch.testing.assert_close(p.weight, weights*(target/.001))
            # Enable the HM map path explicitly to test isolation from the projection path.
            if model.direct_maps:
                with torch.no_grad():
                    model.unet.up256[0].weight[:,-2:].normal_(std=.01)
            model.eval()
            state = torch.random.get_rng_state()
            saved_grad = torch.ones_like(p.weight)
            p.weight.grad = saved_grad.clone()
            stats = study.probe(model, batch)
            torch.testing.assert_close(p.weight.grad, saved_grad)
            assert torch.equal(torch.random.get_rng_state(), state)
            assert stats['gate_mean'] == 1 and stats['gate_std'] == 0
            assert stats["gate_p05"] == stats["gate_p95"] == 1
            assert stats['grad_patch_via_projection'] > 0
            assert stats['grad_projection_spread'] == stats['grad_projection_total']
            if arch == 'A_width32':
                assert stats['grad_patch_via_maps'] < 1e-6
            else:
                assert stats['grad_patch_via_maps'] > 0


if __name__ == '__main__':
    torch.set_num_threads(4)
    test_projection()
    print('Projection checks passed')
