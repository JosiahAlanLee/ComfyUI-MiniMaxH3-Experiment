"""Prepare aligned video guides for the H3 flow sampler."""
import torch


def guided_window(guide, previous=None, *, context=7, denoise=0.90):
    """Return video and per-token mask. Context is in latent ticks, not frames.

    The previous window owns the overlap. Its clean, locked tail supplies
    history while new ticks use the moving guide for the same absolute time.
    """
    if guide.ndim != 5 or not guide.is_floating_point() or not guide.size(2):
        raise ValueError("Expected floating BCTHW guide with video ticks")
    if not 0 <= denoise <= 1:
        raise ValueError("denoise must be in [0, 1]")
    mask = torch.full_like(guide[:, :1], denoise)
    if previous is None:
        return guide, mask
    if not 0 < context < guide.size(2) or context % 5 != 2:
        raise ValueError("Use a partial H3 overlap of 2, 7, 12, ... ticks")
    if (previous.ndim != 5 or previous.size(2) < context or
            previous.shape[:2] != guide.shape[:2] or previous.shape[3:] != guide.shape[3:]):
        raise ValueError("Previous video cannot supply the requested guide context")
    mask[:, :, :context] = 0
    return torch.cat((previous[:, :, -context:].to(guide), guide[:, :, context:]), dim=2), mask


def append_window(timeline, sampled, *, context=7):
    """Join once, rejecting a sampler that changed the locked video."""
    if not 0 < context < sampled.size(2) or context % 5 != 2 or not torch.equal(
            timeline[:, :, -context:], sampled[:, :, :context]):
        raise ValueError("Missing or modified locked context")
    return torch.cat((timeline, sampled[:, :, context:]), dim=2)
