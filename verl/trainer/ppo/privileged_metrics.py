"""Trainer-side metrics for single-turn, binary-reward privileged GRPO."""

import math

import numpy as np
import torch

from verl.trainer.ppo.core_algos import clip_privileged_adjustment, compute_privileged_credit


def _real_rows(tags, device):
    return torch.tensor([not tag.get("is_padding", False) for tag in tags], device=device, dtype=torch.bool)


def _ratio(metrics, key, events, eligible):
    """Omit undefined conditional rates, including batches without references."""
    count = eligible.sum().item()
    if count:
        metrics[key] = (events & eligible).sum().item() / count


def compute_privileged_info_metrics(data, info, scoring, mask, tags) -> dict[str, float]:
    """Count real rows for coverage, but every input actually sent to the actor for scoring cost."""
    real = _real_rows(tags, mask.device)
    used = mask & real
    available = torch.tensor([text is not None for text in info], dtype=torch.bool, device=mask.device) & real
    n, n_available, n_used = real.sum().item(), available.sum().item(), used.sum().item()
    metrics = {
        "privileged/available_count": n_available,
        "privileged/missing_count": n - n_available,
        "privileged/used_count": n_used,
        "privileged/overlength_count": n_available - n_used,
        "privileged/scored_tokens": 0,
    }
    if n:
        metrics["privileged/available_ratio"] = n_available / n
        metrics["privileged/coverage"] = n_used / n
    if n_available:
        metrics["privileged/overlength_ratio"] = (n_available - n_used) / n_available

    if scoring is not None:
        lengths = scoring["input_ids"].offsets().diff()
        metrics["privileged/scored_tokens"] = lengths.sum().item()
        if n_used:
            prompts = (lengths - data["responses"].offsets().diff())[used]
            added = prompts - data["prompts"].offsets().diff()[used]
            metrics["privileged/prompt_length_mean"] = prompts.float().mean().item()
            metrics["privileged/prompt_length_max"] = prompts.max().item()
            metrics["privileged/added_length_mean"] = added.float().mean().item()
    return metrics


def compute_group_metrics(uids, scores, real, response, base, final, used) -> dict[str, float]:
    """Group by UID after batch balancing. Activation uses *all* all-wrong groups/tokens."""
    _, inverse = np.unique(np.asarray(uids)[real.cpu().numpy()], return_inverse=True)
    groups = torch.as_tensor(inverse, device=scores.device)
    sizes = torch.bincount(groups)
    if not sizes.numel():
        return {"privileged_group/total_count": 0}

    successes = torch.bincount(groups[scores[real] == 1], minlength=len(sizes))
    wrong = successes == 0
    correct = successes == sizes
    mixed = ~(wrong | correct)
    metrics = {
        "privileged_group/total_count": len(sizes),
        "privileged_group/all_wrong_ratio": wrong.float().mean().item(),
        "privileged_group/all_correct_ratio": correct.float().mean().item(),
        "privileged_group/mixed_ratio": mixed.float().mean().item(),
        "privileged_group/single_success_ratio": (successes == 1).float().mean().item(),
        "privileged_group/multiple_success_ratio": (successes > 1).float().mean().item(),
    }
    if used is not None:
        for name, kind in (("all_wrong", wrong), ("all_correct", correct), ("mixed", mixed)):
            _ratio(metrics, f"privileged_group/{name}_coverage", used[real], kind[groups])

    if wrong.any():
        wrong_tokens = response[real] & wrong[groups, None]
        activated = wrong_tokens & (base[real] == 0) & (final[real] != 0) & final[real].isfinite()
        active_groups = torch.unique(groups[activated.any(dim=1)]).numel()
        metrics["privileged_group/all_wrong_activated_group_ratio"] = active_groups / wrong.sum().item()
        _ratio(metrics, "privileged_group/all_wrong_activated_token_ratio", activated, wrong_tokens)
        values = final[real][wrong_tokens]
        values = values[values.isfinite()]
        if values.numel():
            metrics["privileged_group/all_wrong_final_adv_abs_mean"] = values.abs().float().mean().item()
    return metrics


def _credit_metrics(credit, distribution):
    positive, negative = credit > 0, credit < 0
    absolute = credit.abs()
    metrics = {
        "privileged_credit/mean": credit.mean().item(),
        "privileged_credit/std": credit.std(unbiased=False).item(),
        "privileged_credit/abs_mean": absolute.mean().item(),
        "privileged_credit/min": credit.min().item(),
        "privileged_credit/max": credit.max().item(),
        "privileged_credit/positive_ratio": positive.float().mean().item(),
        "privileged_credit/negative_ratio": negative.float().mean().item(),
    }
    for name, selected in (("positive", positive), ("negative", negative)):
        if selected.any():
            metrics[f"privileged_credit/{name}_mean"] = credit[selected].mean().item()

    if distribution:
        for prefix, values, percentiles in (
            ("", credit, [1, 5, 25, 50, 75, 95, 99]),
            ("abs_", absolute, [95, 99]),
        ):
            quantiles = torch.quantile(values, values.new_tensor(percentiles) / 100)
            for p, value in zip(percentiles, quantiles.tolist(), strict=True):
                metrics[f"privileged_credit/{prefix}p{p:02d}"] = value
        total = absolute.sum()
        if total > 0:
            top = absolute.topk(math.ceil(absolute.numel() * 0.10)).values
            for p in (1, 5, 10):
                k = math.ceil(absolute.numel() * p / 100)
                metrics[f"privileged_credit/top{p}pct_share"] = (top[:k].sum() / total).item()
    return metrics


def _advantage_metrics(base, final):
    delta = (final - base).abs()
    zero = base == 0
    metrics = {
        "privileged_adv/grpo_std": base.std(unbiased=False).item(),
        "privileged_adv/grpo_abs_mean": base.abs().mean().item(),
        "privileged_adv/final_std": final.std(unbiased=False).item(),
        "privileged_adv/final_abs_mean": final.abs().mean().item(),
        "privileged_adv/delta_abs_mean": delta.mean().item(),
        "privileged_adv/strengthened_ratio": (final.abs() > base.abs()).float().mean().item(),
        "privileged_adv/weakened_ratio": (final.abs() < base.abs()).float().mean().item(),
        "privileged_adv/zero_ratio": zero.float().mean().item(),
    }
    _ratio(metrics, "privileged_adv/sign_flip_ratio", base * final < 0, ~zero)
    _ratio(metrics, "privileged_adv/positive_to_negative_ratio", final < 0, base > 0)
    _ratio(metrics, "privileged_adv/negative_to_positive_ratio", final > 0, base < 0)
    _ratio(metrics, "privileged_adv/zero_activated_ratio", final != 0, zero)
    _ratio(metrics, "privileged_adv/zero_to_positive_ratio", final > 0, zero)
    _ratio(metrics, "privileged_adv/zero_to_negative_ratio", final < 0, zero)
    if zero.any():
        metrics["privileged_adv/zero_delta_abs_mean"] = delta[zero].mean().item()
    if (~zero).any():
        metrics["privileged_adv/relative_adjustment"] = (delta[~zero].sum() / base[~zero].abs().sum()).item()
    return metrics


def _outcome_metrics(scores, real, used, valid, credit, base, final):
    metrics = {}
    for name, rows in (("correct", scores == 1), ("incorrect", scores == 0)):
        prefix = f"privileged_outcome/{name}_"
        rows = rows & real
        tokens = rows[:, None] & valid
        metrics[prefix + "count"] = rows.sum().item()
        metrics[prefix + "token_count"] = tokens.sum().item()
        _ratio(metrics, prefix + "coverage", used, rows)
        if not tokens.any():
            continue
        c, b, f = credit[tokens], base[tokens], final[tokens]
        metrics[prefix + "credit_mean"] = c.mean().item()
        metrics[prefix + "credit_std"] = c.std(unbiased=False).item()
        metrics[prefix + "credit_abs_mean"] = c.abs().mean().item()
        metrics[prefix + "credit_positive_ratio"] = (c > 0).float().mean().item()
        metrics[prefix + "credit_negative_ratio"] = (c < 0).float().mean().item()
        metrics[prefix + "final_positive_ratio"] = (f > 0).float().mean().item()
        metrics[prefix + "final_negative_ratio"] = (f < 0).float().mean().item()
        _ratio(metrics, prefix + "sign_flip_ratio", b * f < 0, b != 0)
    return metrics


def _trajectory_metrics(valid, credit, base, final):
    """Weight each covered response equally, irrespective of response length."""
    rows = valid.any(dim=1)
    lengths = valid.sum(dim=1).clamp_min(1)

    def row_mean(values):
        return torch.where(valid, values, 0.0).sum(dim=1) / lengths

    def within_std(values):
        variance = row_mean((values - row_mean(values)[:, None]).square())
        return variance[rows].sqrt().mean().item()

    def mixed_ratio(values):
        mixed = ((values > 0) & valid).any(dim=1) & ((values < 0) & valid).any(dim=1)
        return mixed[rows].float().mean().item()

    means = row_mean(credit)[rows]
    flips = ((base * final < 0) & valid).any(dim=1)
    return {
        "privileged_trajectory/credit_mean": means.mean().item(),
        "privileged_trajectory/credit_abs_mean": row_mean(credit.abs())[rows].mean().item(),
        "privileged_trajectory/within_credit_std": within_std(credit),
        "privileged_trajectory/between_credit_std": means.std(unbiased=False).item(),
        "privileged_trajectory/within_adv_std": within_std(final),
        "privileged_trajectory/mixed_credit_ratio": mixed_ratio(credit),
        "privileged_trajectory/mixed_adv_ratio": mixed_ratio(final),
        "privileged_trajectory/sign_flip_ratio": flips[rows].float().mean().item(),
    }


def _debug_metrics(batch, response, valid, credit, adjustment):
    base, final = batch["returns"], batch["advantages"]
    delta = (final - base).abs()
    expected = base + adjustment
    metrics = {
        "privileged_debug/nonfinite_credit_count": (valid & ~credit.isfinite()).sum().item(),
        "privileged_debug/nonfinite_advantage_count": (response & ~final.isfinite()).sum().item(),
    }
    for name, error, mask in (
        ("masked_delta_abs_max", delta, response & ~valid),
        ("padding_delta_abs_max", delta, ~response),
        ("formula_error_max", (final - expected).abs(), response),
    ):
        finite = error[mask & error.isfinite()]
        if finite.numel():
            metrics[f"privileged_debug/{name}"] = finite.max().item()
    unchanged = response & ~valid & credit.isfinite()
    # Without any reference, the scorer returned old_log_probs directly.
    if valid.any() and unchanged.any():
        metrics["privileged_debug/unchanged_input_logprob_abs_mean"] = credit[unchanged].float().abs().mean().item()
    return metrics


@torch.no_grad()
def compute_privileged_metrics(
    data, tags, config, global_step: int, coef: float | torch.Tensor | None, is_clip: bool = False
) -> dict[str, float]:
    """Summarize padded tensors before the trainer writes advantages to TransferQueue.

    A missing coefficient selects the ordinary GRPO baseline (group statistics only).
    Reference coverage uses real rows. Credit and adjustment statistics use covered
    response tokens, with non-finite values counted separately by the debug checks.
    """
    batch = data.batch
    scores = batch["token_level_scores"].sum(dim=-1)
    real = _real_rows(tags, scores.device)
    response = batch["response_mask"].bool() & real[:, None]
    base, final = batch["returns"], batch["advantages"]
    used = batch["mask_with_privileged_info"].bool() & real if coef is not None else None
    metrics = {}
    if config.get("group", True):
        uids = data.non_tensor_batch["uid"]
        metrics.update(compute_group_metrics(uids, scores, real, response, base, final, used))
    if used is None:
        return metrics

    valid = response & used[:, None]
    metrics["privileged/valid_tokens"] = valid.sum().item()
    _ratio(metrics, "privileged/token_coverage", valid, response)
    old, privileged = batch["old_log_probs"], batch["log_probs_with_privileged_info"]
    credit = compute_privileged_credit(old, privileged)
    finite = valid & credit.isfinite() & base.isfinite() & final.isfinite()
    if is_clip or config.get("debug", True):
        raw = coef * torch.where(valid, credit, 0.0)
        adjustment = clip_privileged_adjustment(base, raw) if is_clip else raw
        if is_clip:
            # The clipping rate covers all eligible tokens. Flip rates exclude zero baselines.
            _ratio(metrics, "privileged_adv/clipped_ratio", adjustment != raw, finite)
            _ratio(metrics, "privileged_adv/raw_flip_ratio", base * (base + raw) < 0, finite & (base != 0))
        if config.get("debug", True):
            metrics.update(_debug_metrics(batch, response, valid, credit, adjustment))

    valid = finite
    credit, base, final = credit.float(), base.float(), final.float()
    if config.get("outcome", True):
        metrics.update(_outcome_metrics(scores, real, used, valid, credit, base, final))
    if not valid.any():
        return metrics

    for name, values in (("original", old), ("privileged", privileged)):
        values = values[valid].float()
        metrics[f"privileged_logprob/{name}_mean"] = values.mean().item()
        metrics[f"privileged_logprob/{name}_std"] = values.std(unbiased=False).item()
        metrics[f"privileged_logprob/{name}_prob_mean"] = values.exp().mean().item()

    interval = config.get("distribution_interval", 10)
    metrics.update(_credit_metrics(credit[valid], interval > 0 and global_step % interval == 0))
    metrics.update(_advantage_metrics(base[valid], final[valid]))
    if config.get("trajectory", True):
        metrics.update(_trajectory_metrics(valid, credit, base, final))
    return metrics
