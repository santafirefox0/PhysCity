import torch
from contextlib import contextmanager
from torch.nn.attention import SDPBackend, sdpa_kernel

from .time_sampler import sample_two_timesteps


@contextmanager
def disable_mha_fastpath():
    mha_backend = getattr(torch.backends, "mha", None)
    if mha_backend is None or not hasattr(mha_backend, "set_fastpath_enabled"):
        yield
        return

    was_enabled = (
        mha_backend.get_fastpath_enabled()
        if hasattr(mha_backend, "get_fastpath_enabled")
        else None
    )
    mha_backend.set_fastpath_enabled(False)
    try:
        yield
    finally:
        if was_enabled is not None:
            mha_backend.set_fastpath_enabled(was_enabled)


class IMFObjective:
    def __init__(
        self,
        norm_eps=1e-3,
        norm_p=0.5,
        ratio=0.75,
        P_mean_t=2.0,
        P_std_t=2.0,
        P_mean_r=2.0,
        P_std_r=2.0,
        sample_steps=1,
    ):
        self.norm_eps = norm_eps
        self.norm_p = norm_p
        self.ratio = ratio
        self.P_mean_t = P_mean_t
        self.P_std_t = P_std_t
        self.P_mean_r = P_mean_r
        self.P_std_r = P_std_r
        self.sample_steps = max(1, int(1 if sample_steps is None else sample_steps))

    @staticmethod
    def _time_view(t, x):
        return t.view(x.shape[0], *([1] * (x.dim() - 1)))

    @staticmethod
    def _masked_stats(pred, target, task_mask):
        mask = task_mask.expand_as(target).bool()
        diff = pred[mask] - target[mask]
        se = (diff ** 2).sum()
        count = torch.tensor(diff.numel(), device=target.device, dtype=torch.float64)
        return se.double(), count

    def training_loss(
        self,
        model,
        x0,
        value_mask,
        task_mask,
        dataset_name,
        data_type,
        adj=None,
        loss_mask=None,
    ):
        device = x0.device
        noise = torch.randn_like(x0)
        t, r = sample_two_timesteps(self, x0.shape[0], device=device)
        t_view = self._time_view(t, x0)
        r_view = self._time_view(r, x0)

        z = (1 - t_view) * x0 + t_view * noise
        v_tgt = noise - x0

        def u_func(z_in, t_in, r_in):
            h = t_in - r_in
            return model(
                x_t=z_in,
                x0=x0,
                value_mask=value_mask,
                task_mask=task_mask,
                t=(t_in.view(-1), h.view(-1)),
                dataset_name=dataset_name,
                data_type=data_type,
                adj=adj,
            )

        def v_func(z_in, t_in):
            h0 = torch.zeros_like(t_in)
            return model(
                x_t=z_in,
                x0=x0,
                value_mask=value_mask,
                task_mask=task_mask,
                t=(t_in.view(-1), h0.view(-1)),
                dataset_name=dataset_name,
                data_type=data_type,
                adj=adj,
            )

        dtdt = torch.ones_like(t_view)
        drdt = torch.zeros_like(r_view)

        with disable_mha_fastpath(), sdpa_kernel(SDPBackend.MATH):
            v_pred = v_func(z, t_view)
            u_pred, dudt = torch.func.jvp(
                u_func,
                (z, t_view, r_view),
                (v_pred, dtdt, drdt),
            )
        v_pred_imf = u_pred + (t_view - r_view) * dudt.detach()

        mask_src = task_mask if loss_mask is None else loss_mask
        mask = mask_src.expand_as(v_tgt).bool()
        diff = v_pred_imf[mask] - v_tgt[mask]
        sq = diff ** 2
        loss = sq.mean()

        return {
            "loss": loss,
            "x0_hat": z - t_view * v_pred_imf,
        }

    @torch.no_grad()
    def predict_x0(
        self,
        model,
        x0,
        value_mask,
        task_mask,
        dataset_name,
        data_type,
        adj=None,
    ):
        b = x0.shape[0]
        device = x0.device
        z_1 = torch.randn_like(x0)
        if self.sample_steps == 1:
            t = torch.ones(b, device=device)
            h = torch.ones(b, device=device)

            u = model(
                x_t=z_1,
                x0=x0,
                value_mask=value_mask,
                task_mask=task_mask,
                t=(t, h),
                dataset_name=dataset_name,
                data_type=data_type,
                adj=adj,
            )
            return z_1 - u

        z = z_1
        times = torch.linspace(1.0, 0.0, self.sample_steps + 1, device=device)
        for step in range(self.sample_steps):
            t_scalar = times[step]
            r_scalar = times[step + 1]
            h_scalar = t_scalar - r_scalar
            t = t_scalar.expand(b)
            h = h_scalar.expand(b)

            u = model(
                x_t=z,
                x0=x0,
                value_mask=value_mask,
                task_mask=task_mask,
                t=(t, h),
                dataset_name=dataset_name,
                data_type=data_type,
                adj=adj,
            )
            z = z - self._time_view(h, x0) * u
        return z
