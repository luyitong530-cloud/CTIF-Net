import argparse
import time
from types import SimpleNamespace

import torch

from model.EMSDIFNet import EMSDIFNet


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def run_inference(model: torch.nn.Module, device: torch.device, batch_size: int, resolution: int,
                  warmup: int, iters: int) -> dict:
    dummy = torch.randn(batch_size, 3, resolution, resolution, device=device)
    timings = []
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        for _ in range(iters):
            start = time.time()
            outputs = model(dummy)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            timings.append(time.time() - start)
    mean_time = sum(timings) / len(timings)
    saliency_shape = tuple(outputs['saliency'].shape)
    edge_shapes = [tuple(p.shape) for p in outputs['edge_probs']]
    refined_shapes = [tuple(f.shape) for f in outputs['refined_feats']]
    return {
        'mean_time': mean_time,
        'saliency_shape': saliency_shape,
        'edge_shapes': edge_shapes,
        'refined_shapes': refined_shapes,
    }


def check_prior_detach(model: torch.nn.Module, device: torch.device, batch_size: int, resolution: int) -> tuple[float, float]:
    dummy = torch.randn(batch_size, 3, resolution, resolution, device=device, requires_grad=True)
    outputs = model(dummy)
    lower_loss = sum(feat.mean() for feat in outputs['edge_features'][:-1])
    model.zero_grad(set_to_none=True)
    lower_loss.backward(retain_graph=True)
    grad_from_lower = model.edge_branch.aspp.project.weight.grad.detach().abs().max().item()
    model.zero_grad(set_to_none=True)
    top_loss = outputs['edge_features'][-1].mean()
    top_loss.backward()
    grad_from_top = model.edge_branch.aspp.project.weight.grad.detach().abs().max().item()
    model.zero_grad(set_to_none=True)
    return grad_from_lower, grad_from_top


def main():
    parser = argparse.ArgumentParser(description='EMSDIF-Net sanity evaluation')
    parser.add_argument('--batch-size', type=int, default=1, help='Dummy batch size for the forward pass')
    parser.add_argument('--resolution', type=int, default=224, help='Input resolution for dummy data')
    parser.add_argument('--iters', type=int, default=10, help='Number of timed inference iterations')
    parser.add_argument('--warmup', type=int, default=3, help='Warm-up iterations before timing')
    parser.add_argument('--mae-model-path', type=str, default='', help='Path to MAE pre-trained weights (optional)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to run the sanity check on')
    args = parser.parse_args()

    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is not available in this environment.')

    device = torch.device(args.device)
    model_args = SimpleNamespace(mae_model_path=args.mae_model_path)
    model = EMSDIFNet(model_args).to(device)
    model.eval()

    total_params, trainable_params = count_parameters(model)

    inference_stats = run_inference(model, device, args.batch_size, args.resolution, args.warmup, args.iters)
    detach_lower, detach_top = check_prior_detach(model, device, args.batch_size, args.resolution)

    print('===== EMSDIF-Net Sanity Report =====')
    print(f'Device: {device}')
    print(f'Total parameters: {total_params / 1e6:.2f} M (trainable: {trainable_params / 1e6:.2f} M)')
    print(f"Saliency output shape: {inference_stats['saliency_shape']}")
    print(f"Edge probability shapes: {inference_stats['edge_shapes']}")
    print(f"Refined feature shapes: {inference_stats['refined_shapes']}")
    print(f"Average inference time: {inference_stats['mean_time'] * 1000:.2f} ms")
    print('--- Edge prior gradient routing ---')
    print(f'Max grad from lower calibrators into ASPP prior: {detach_lower:.6e}')
    print(f'Max grad from top edge branch into ASPP prior:   {detach_top:.6e}')
    if detach_lower < 1e-10:
        print('Status: PASS (stop-gradient is effective)')
    else:
        print('Status: WARN (stop-gradient may be leaking gradients)')


if __name__ == '__main__':
    main()
