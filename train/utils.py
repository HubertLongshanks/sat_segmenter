import torch


def calc_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.75,
    eps: float = 1e-7,
) -> dict:
    """Calcuate preciison, recall , iou for binary segmentation task

    Args:
        logits (torch.Tensor): _description_
        targets (torch.Tensor): _description_
        threshold (float, optional): _description_. Defaults to 0.75.
        eps (float, optional): _description_. Defaults to 1e-7.

    Returns:
        dict: _description_
    """
    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()

    tp = (preds * targets).sum()
    fp = (preds * (1.0 - targets)).sum()
    fn = ((1.0 - preds) * targets).sum()

    precision = (tp) / (tp + fp + eps)
    recall = (tp) / (tp + fn + eps)
    iou = (tp) / (tp + fp + fn + eps)

    return {
        "precision": precision.item(),
        "recall": recall.item(),
        "iou": iou.item(),
        "tp": tp.item(),
        "fp": fp.item(),
        "fn": fn.item(),
    }


def binary_dice_loss(logits, targets, smooth=1):
    """Binary seg dice loss calc

    Args:
        logits (_type_): _description_
        targets (_type_): _description_
        smooth (_type_, optional): _description_. Defaults to 1e-6.

    Returns:
        _type_: _description_
    """
    # logits: (B, 1, H, W), targets: (B, 1, H, W) with values 0 or 1
    probs = torch.sigmoid(logits)
    intersection = (probs * targets).sum()
    dice = (2.0 * intersection + smooth) / (probs.sum() + targets.sum() + smooth)
    return 1.0 - dice


def binary_log_dice_loss(logits: torch.Tensor, targets: torch.Tensor, smooth=1):
    """Binary seg dice loss calc using log smooth

    Args:
        logits (_type_): _description_
        targets (_type_): _description_
        smooth (_type_, optional): _description_. Defaults to 1e-6.

    Returns:
        _type_: _description_
    """
    # logits: (B, 1, H, W), targets: (B, 1, H, W) with values 0 or 1
    probs = torch.sigmoid(logits)
    intersection = (probs * targets).sum()
    dice = (2.0 * intersection + smooth) / (probs.sum() + targets.sum() + smooth)
    return -1 * torch.log(dice + 1e-6)


def tversky_loss(logits, targets, alpha=0.4, beta=0.6, smooth=1e-6):
    """
    alpha: weight of False Negatives
    beta: weight of False Positives
    Set beta > alpha to maximize precision.
    """
    probs = torch.sigmoid(logits)
    probs = probs.view(-1)
    targets = targets.view(-1)

    # Calculate true positives, false positives, and false negatives
    tp = (probs * targets).sum()
    fp = ((1 - targets) * probs).sum()
    fn = (targets * (1 - probs)).sum()

    tversky = (tp + smooth) / (tp + alpha * fn + beta * fp + smooth)

    return 1 - tversky
