import torch

def alpha_go_policy_value_loss(
    policy_logits: torch.Tensor,
    predicted_values: torch.Tensor,
    target_policies: torch.Tensor,
    target_values: torch.Tensor,
    parameters: list,
    l2_coefficient: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns scalar float32 tensors: total, policy, value, and regularization loss.
    """

    lp = -1 * torch.mean(torch.sum(target_policies * torch.log_softmax(policy_logits, dim=1), dim=1), dim=0)

    lv = torch.mean(torch.square(predicted_values-target_values), dim=0)

    lr = torch.zeros((), dtype=torch.float32, device=policy_logits.device)

    for p in parameters:
        lr = lr + torch.sum(p**2)
    
    lr = l2_coefficient * lr

    l = lp + lv + lr

    return (l, lp, lv, lr)
