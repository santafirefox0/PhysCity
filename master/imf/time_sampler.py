import torch


def logit_normal_timestep_sample(P_mean=2, P_std=2, num_samples=1, device=None):
    rnd_normal = torch.randn((num_samples,), device=device)
    time = torch.sigmoid(rnd_normal * P_std + P_mean)
    time = torch.clip(time, min=0.0, max=1.0)
    return time


def sample_two_timesteps(args, num_samples, device):
    t = logit_normal_timestep_sample(
        args.P_mean_t,
        args.P_std_t,
        num_samples,
        device=device,
    )
    r = logit_normal_timestep_sample(
        args.P_mean_r,
        args.P_std_r,
        num_samples,
        device=device,
    )

    prob = torch.rand(num_samples, device=device)
    mask = prob < 1 - args.ratio
    r = torch.where(mask, t, r)

    r = torch.minimum(t, r)
    return t, r
