"""Optional RGB finishing for a continuous, decoded H3 shot."""
import numpy as np
import torch
from comfy_api.latest import io


def _check(images):
    if images.ndim != 4 or images.shape[-1] != 3 or not images.is_floating_point() or not images.numel():
        raise ValueError("Expected a nonempty floating point IMAGE batch [frames, height, width, 3]")


class H3ShiftBlend(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3ExperimentsShiftBlend", display_name="H3 Shift Blend (Beta)",
            category="MiniMax H3 Experiments/finishing",
            description="Blend four aligned decodes of the same latents with different spatial window origins.",
            inputs=[io.Image.Input(f"offset_{s}") for s in (0, 32, 64, 96)] + [
                io.Int.Input("crop_top", default=0, min=0, max=16384),
                io.Int.Input("crop_left", default=0, min=0, max=16384),
            ],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(cls, offset_0, offset_32, offset_64, offset_96, crop_top=0, crop_left=0):
        clips = (offset_0, offset_32, offset_64, offset_96)
        _check(offset_0)
        n, h, w, _ = offset_0.shape
        device = offset_0.device
        for clip in clips[1:]:
            if clip.shape != offset_0.shape or clip.device != device or clip.dtype != offset_0.dtype:
                raise ValueError("All four aligned decodes must match in shape, device and dtype")
        y = torch.arange(h, device=device)[:, None] + crop_top + 0.5
        x = torch.arange(w, device=device) + crop_left + 0.5
        # Half-window boundaries have the least context on one side.
        def weight(coord, shift):
            return torch.sin((coord + shift) * (torch.pi / 128)).square()

        weights = torch.stack([weight(y, s) * weight(x, s) for s in (0, 32, 64, 96)])
        weights /= weights.sum(dim=0)
        out = torch.empty_like(offset_0)
        for i in range(n):
            acc = torch.zeros_like(offset_0[i], dtype=torch.float32)
            for clip, mask in zip(clips, weights):
                acc.addcmul_(clip[i], mask[..., None])
            out[i] = acc
        return io.NodeOutput(out)


def _grid(edges):
    size = len(edges)
    if size < 95:
        return np.zeros(size, dtype=np.float32)
    # Exclude padding and compare equal numbers of rows/columns per phase.
    inner = edges[16:-16]
    profile = inner[:len(inner) // 16 * 16].reshape(-1, 16).mean(0)
    if profile.mean() < 0.25:
        return np.zeros(size, dtype=np.float32)
    taps = np.clip(0.38 * (profile / profile.mean() - 1), -0.08, 0.09)
    return taps[np.arange(size) % 16]


def _pulse(q):
    from scipy.optimize import least_squares

    empty = np.zeros((17, 2), dtype=np.float32)
    if len(q) < 69:
        return empty
    phase = np.arange(len(q)) % 17
    prev = (np.roll(q, 1, 0) - q).clip(-24, 24)
    following = (np.roll(q, -1, 0) - q).clip(-24, 24)
    prev[0] = following[-1] = 0
    if np.mean(np.abs(prev)) < 0.05:
        return empty

    def residual(c):
        left, right = c.reshape(17, 2)[phase].T
        z = q + prev * left[:, None, None] + following * right[:, None, None]
        delta = np.abs(np.diff(z, axis=0)).mean((1, 2))
        local = np.convolve(delta, np.ones(17) / 17, "valid")
        ratio = delta[8:-8] / np.maximum(local, 0.05)
        pattern = np.array([ratio[j::17].mean() for j in range(17)])
        return np.r_[pattern - pattern.mean(), 0.31 * c]

    fit = least_squares(residual, np.zeros(34), bounds=(-0.044, 0.057), max_nfev=8)
    return fit.x.reshape(17, 2).astype(np.float32)


def _estimate(images, start, grid, pulse):
    # Accumulate edge statistics one frame at a time. Only sparse motion samples persist.
    window = images[start:start + 144]
    _, h, w, _ = window.shape
    x = np.zeros(w - 1, dtype=np.float32)
    y = np.zeros(h - 1, dtype=np.float32)
    motion = []
    luma = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    for i, frame in enumerate(window):
        if grid and i % 4 == 0:
            gray = (frame.detach().float().cpu().numpy() @ luma) * 255
            x += np.abs(np.diff(gray[16:-16], axis=1)).mean(0)
            y += np.abs(np.diff(gray[:, 16:-16], axis=0)).mean(1)
            if pulse:
                motion.append(gray[5::11, 5::11].copy())
        elif pulse:
            sample = frame[5::11, 5::11].detach().float().cpu().numpy()
            motion.append((sample @ luma) * 255)
    count = (len(window) + 3) // 4
    taps = np.roll(_pulse(np.asarray(motion, dtype=np.float64)), start % 17, axis=0) * pulse
    wx = _grid(x / count) * grid
    wy = _grid(y / count) * grid
    return tuple(torch.as_tensor(a, device=images.device, dtype=torch.float32) for a in (taps, wx, wy))


class H3DecodeCleanup(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3ExperimentsDecodeCleanup", display_name="H3 Decode Cleanup (Beta)",
            category="MiniMax H3 Experiments/finishing",
            description="Reduce 16-pixel grid and 17-frame pulse on one continuous shot before resizing.",
            inputs=[io.Image.Input("images"),
                    io.Float.Input("grid", default=1.0, min=0.0, max=1.0, step=0.05),
                    io.Float.Input("pulse", default=1.0, min=0.0, max=1.0, step=0.05)],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(cls, images, grid=1.0, pulse=1.0):
        _check(images)
        n, h, w, _ = images.shape
        if min(h, w) < 48:
            return io.NodeOutput(images)
        if not grid and (not pulse or n < 69):
            return io.NodeOutput(images)
        out = torch.empty_like(images)
        left = right = _estimate(images, 0, grid, pulse)
        center = 72
        for i, frame in enumerate(images):
            if i == center:
                left = right
                if center + 72 < n:
                    right = _estimate(images, min(center + 72, n - 144), grid, pulse)
                center += 144
            mix = max(0.0, 1 - (center - i) / 144)
            taps, wx, wy = (torch.lerp(a, b, mix) for a, b in zip(left, right))
            u = frame.float().clone()
            if pulse and n >= 69:
                l, r = taps[i % 17]
                before = images[max(i - 1, 0)] - u
                after = images[min(i + 1, n - 1)] - u
                u += l * before.clamp(-24 / 255, 24 / 255) + r * after.clamp(-24 / 255, 24 / 255)
            if grid:
                dx = u.diff(dim=1).clamp(-55 / 255, 55 / 255) * wx[None, :, None]
                dy = u.diff(dim=0).clamp(-55 / 255, 55 / 255) * wy[:, None, None]
                u[:, :-1] += dx
                u[:, 1:] -= dx
                u[:-1] += dy
                u[1:] -= dy
            out[i] = u.clamp_(0, 1)
        return io.NodeOutput(out)
