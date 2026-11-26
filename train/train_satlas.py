from torchvision.transforms.v2 import (
    RandomHorizontalFlip,
    ColorJitter,
    Compose,
    RandomRotation,
    RandomVerticalFlip,
    RandomGrayscale,
)
from torchvision.tv_tensors import Mask, Image
from torchvision.ops import sigmoid_focal_loss

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, SequentialLR, LinearLR
from torch.optim import AdamW
from torch.utils.data import DataLoader, WeightedRandomSampler, ConcatDataset
from torch.nn import BCEWithLogitsLoss
from torch.utils.tensorboard import SummaryWriter


import random

from models.satlas_model import SatlasPretrainSegmenter
from .data import ImageMaskDataset

from .utils import *

from argparse import ArgumentParser


def collate(x):
    im = torch.stack([i["image"] for i in x])
    msk = torch.stack([i["mask"] for i in x])

    return {"image": im, "mask": msk}


if __name__ == "__main__":

    parser = ArgumentParser()

    parser.add_argument("--run-name", type=str, default=None, required=False)
    parser.add_argument("--save-model-name", type=str, default=None, required=False)
    parser.add_argument("--num-epochs", type=int, default=20, required=False)
    parser.add_argument("--warmup-epochs", type=int, default=2, required=False)
    parser.add_argument("--base-lr", type=float, default=1e-4, required=False)
    parser.add_argument("--backbone-lr", type=float, default=1e-5, required=False)
    parser.add_argument("--unfrozen-layers", type=int, default=1, required=False)
    parser.add_argument("--layer-lr-decay", type=float, default=0.5, required=False)
    parser.add_argument("--batch-size", type=int, default=16, required=False)
    parser.add_argument(
        "--conf-thresh",
        type=float,
        choices=[0.5, 0.6, 0.7, 0.8, 0.9],
        default=0.7,
        required=False,
    )
    parser.add_argument(
        "--color-jitter",
        type=float,
        choices=[0.05, 0.08, 0.1, 0.12, 0.15],
        default=0.1,
        required=False,
    )
    parser.add_argument(
        "--random-grayscale",
        type=float,
        choices=[0.0, 0.05, 0.1, 0.2],
        required=False,
        default=0.1,
        help="chance an image gets randomly grayscaled",
    )
    parser.add_argument(
        "--use-bce",
        default=False,
        required=False,
        action="store_true",
        help="to use bce loss using --weight , if not set uses focal loss",
    )
    parser.add_argument(
        "--bce-weight",
        type=int,
        default=10,
        required=False,
        help="the weight to use for bce, if not using bce has no effect",
    )
    parser.add_argument(
        "--use-log-dice",
        default=False,
        required=False,
        action="store_true",
        help="whether to use log dice instead of raw dice",
    )
    parser.add_argument(
        "--use-tversky",
        default=False,
        required=False,
        action="store_true",
    )
    parser.add_argument("--device", type=str, default="cuda", required=False)
    parser.add_argument(
        "--loss-w-1",
        type=float,
        default=1,
        required=False,
        help="the weight to use for either focal or bce (if used) in the loss func",
    )
    parser.add_argument(
        "--loss-w-2",
        type=float,
        default=1,
        required=False,
        help="the weight to use for dice loss in the loss func",
    )
    parser.add_argument(
        "--positive-example-frac",
        type=float,
        default=0.3,
        required=False,
        help="the fraction of positive examples to use in the training mix",
    )
    parser.add_argument(
        "--negative-example-frac",
        type=float,
        default=0.7,
        required=False,
        help="the fraction of negative examples to use in the training mix - muist sum with --postive-example-frac to (1)",
    )
    parser.add_argument(
        "--pretrain-weights-path",
        type=str,
        default="satlas_pretrain_swinb_naip.pth",
        required=False,
        help="The path to a satlas swinb pretrained weights .pth file",
    )

    parser.add_argument("--num-dataworkers", type=int, default=4, required=False)
    parser.add_argument("--persist-workers", action="store_true", required=False)

    args = parser.parse_args()

    assert (
        args.positive_example_frac + args.negative_example_frac == 1
    ), "positive and negative sampling fractions do not sum to 1."

    assert not (args.use_log_dice and args.use_tversky)

    DEVICE = args.device
    # configure model learning parameters
    NUM_EPOCHS = args.num_epochs
    NUM_WARMUP_EPOCHS = args.warmup_epochs
    BASE_LR = args.base_lr
    BACKBONE_LR = args.backbone_lr
    UNFROZEN_LAYERS = args.unfrozen_layers
    LAYER_LR_DECAY = args.layer_lr_decay  # amount to decay LR by per layer
    BCE_CLASS_WEIGHT = args.bce_weight
    PRETRAIN_WEIGHTS_PATH = args.pretrain_weights_path
    final_metrics = None

    model = SatlasPretrainSegmenter()

    model.load_state_dict(torch.load(PRETRAIN_WEIGHTS_PATH)["model"])

    model.replace_head()  # lool , i dont like theirs for binary classification

    model.to(DEVICE)

    # freeze model params

    for param in model.backbone.parameters():
        param.requires_grad = False

    # unfreeze dee[est layer and layernorm
    for i in range(
        len(model.backbone.backbone.features) - 1,
        len(model.backbone.backbone.features) - UNFROZEN_LAYERS - 1,
        -1,
    ):
        for param in model.backbone.backbone.features[i].parameters():
            param.requires_grad = True

    # unfreeze layernorm of 7 always lol
    for param in model.backbone.backbone.norm.parameters():
        param.requires_grad = True

    bce_loss = BCEWithLogitsLoss(
        pos_weight=torch.tensor(BCE_CLASS_WEIGHT), reduction="mean"
    )

    dice_loss = binary_dice_loss if not args.use_tversky else tversky_loss

    log_dice_loss = binary_log_dice_loss

    focal_loss = sigmoid_focal_loss

    optimizer = AdamW(
        params=[
            {
                "params": model.backbone.backbone.norm.parameters(),
                "lr": BACKBONE_LR,
            },  # always unfreeze final norm, lol maybe not best for frozen fine tuning
            {"params": model.fpn.parameters(), "lr": BACKBONE_LR},
            {"params": model.upsample.parameters(), "lr": BASE_LR},
            {"params": model.head.parameters(), "lr": BASE_LR},
        ]
        + [  # add lr for backbone unfrozen
            {
                "params": model.backbone.backbone.features[i].parameters(),
                "lr": BACKBONE_LR
                * (LAYER_LR_DECAY ** ((len(model.backbone.backbone.features) - 1) - i)),
            }
            for i in range(
                len(model.backbone.backbone.features) - 1,
                len(model.backbone.backbone.features) - UNFROZEN_LAYERS - 1,
                -1,
            )
        ],
        lr=BASE_LR,
        betas=(0.9, 0.99),
        weight_decay=0.01,
    )

    cosine_anneal = CosineAnnealingLR(
        optimizer=optimizer,
        T_max=NUM_EPOCHS - NUM_WARMUP_EPOCHS,
    )

    warmup = LinearLR(
        optimizer=optimizer,
        start_factor=1 / 2,
        end_factor=1,
        total_iters=NUM_WARMUP_EPOCHS,
    )

    lr_scheduler = SequentialLR(
        optimizer=optimizer,
        schedulers=[warmup, cosine_anneal],
        milestones=[NUM_WARMUP_EPOCHS],
    )

    logger = SummaryWriter(
        log_dir=(
            f"runs/segmenter_experiment_{random.randint(0, 1_000_000)}"
            if args.run_name is None
            else f"runs/{args.run_name}"
        ),
        filename_suffix=f"SEGMENTER_{random.randint(0 , 10_000)}",
    )

    ##################

    # Data stuff now

    color_jit = (1 - args.color_jitter, 1 + args.color_jitter)

    train_transforms = Compose(
        [
            RandomHorizontalFlip(),
            RandomVerticalFlip(),
            RandomRotation(degrees=(-360, 360), fill=0),
            ColorJitter(brightness=color_jit, contrast=color_jit, saturation=color_jit),
            RandomGrayscale(p=args.random_grayscale),
        ]
    )

    background_dataset = ImageMaskDataset(
        "./training/train_background/background_chips",
        "./training/train_background/background_masks",
        transforms=train_transforms,
    )

    positive_dataset = ImageMaskDataset(
        "./training/train_positive/positive_chips",
        "./training/train_positive/positive_masks",
        transforms=train_transforms,
    )

    dataset = ConcatDataset([positive_dataset, background_dataset])

    weights = [args.positive_example_frac] * len(positive_dataset) + [
        args.negative_example_frac
    ] * len(background_dataset)

    weights = torch.tensor(weights, dtype=torch.float)

    sampler = WeightedRandomSampler(
        weights=weights, num_samples=len(dataset), replacement=True
    )

    loader = DataLoader(
        dataset=dataset,
        batch_size=args.batch_size,
        collate_fn=collate,
        sampler=sampler,
        pin_memory=True,
        drop_last=True,
        num_workers=args.num_dataworkers,
        persistent_workers=args.persist_workers,
    )

    ####### Vallidation bits

    val_positive = ImageMaskDataset(
        img_dir="./validation/val_positive/positive_chips",
        mask_dir="./validation/val_positive/positive_masks",
    )

    val_background = ImageMaskDataset(
        img_dir="./validation/val_background/background_chips",
        mask_dir="./validation/val_background/background_masks",
    )

    val_dataset = ConcatDataset(
        [val_positive, val_background]
    )  # not doing any sampling strat here, its rn ~60% positive ~30% background

    val_loader = DataLoader(
        dataset=val_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=args.num_dataworkers,
        persistent_workers=args.persist_workers,
    )

    ##################
    # Training bit now
    loss_avg = torch.zeros(
        1,
    )

    for current_epoch in range(NUM_EPOCHS):
        for idx, batch in enumerate(loader):

            imgs = Image(batch["image"].to(device=DEVICE) / 255.0)

            targets = Mask(batch["mask"].to(device=DEVICE))

            with torch.amp.autocast(device_type=DEVICE, dtype=torch.bfloat16):

                logits = model(imgs)[0]

                # bce = bce_loss(logits, targets.float())
                l1 = (
                    sigmoid_focal_loss(
                        logits, targets.float(), alpha=0.25, gamma=2, reduction="mean"
                    )
                    if not args.use_bce
                    else bce_loss(logits, targets.float())
                )

                dice = (
                    dice_loss(logits, targets.float())
                    if not args.use_log_dice
                    else log_dice_loss(logits=logits, targets=targets.float())
                )

                loss = (args.loss_w_1 * l1) + (args.loss_w_2 * dice.mean())

            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            optimizer.zero_grad()

            loss_avg = loss_avg + loss.detach().cpu()

            if idx % 10 == 0 or idx + 1 >= len(loader):
                logger.add_scalar(
                    "Batch Loss",
                    scalar_value=loss,
                    global_step=idx + (len(loader) * current_epoch),
                )

                logger.add_scalar(
                    "Batch Focal",
                    scalar_value=l1,
                    global_step=idx + (len(loader) * current_epoch),
                )

                logger.add_scalar(
                    "Batch DICE",
                    scalar_value=dice,
                    global_step=idx + (len(loader) * current_epoch),
                )

        # update lr after epoch is over

        logger.add_scalar(
            "Epoch Loss", scalar_value=loss_avg / len(loader), global_step=current_epoch
        )

        loss_avg = torch.zeros((1,))

        lr_scheduler.step()

        # do evalulation

        mean_val_loss = torch.zeros(
            1,
        )

        tp = 0
        fn = 0
        fp = 0

        model.eval()

        with torch.no_grad():
            for idx, val_batch in enumerate(val_loader):
                imgs = Image(val_batch["image"].to(device=DEVICE) / 255.0)

                targets = Mask(val_batch["mask"].to(device=DEVICE))

                with torch.amp.autocast(device_type=DEVICE, dtype=torch.bfloat16):
                    logits = model(imgs)[0]

                    # bce = bce_loss(logits, targets.float())
                    l1 = (
                        sigmoid_focal_loss(
                            logits,
                            targets.float(),
                            alpha=0.25,
                            gamma=2,
                            reduction="mean",
                        )
                        if not args.use_bce
                        else bce_loss(logits, targets.float())
                    )

                    dice = (
                        dice_loss(logits, targets.float())
                        if not args.use_log_dice
                        else log_dice_loss(logits=logits, targets=targets.float())
                    )

                    loss = (args.loss_w_1 * l1) + (args.loss_w_2 * dice.mean())

                    mean_val_loss = mean_val_loss + loss.detach().cpu()

                    metr = calc_metrics(
                        logits=logits,
                        targets=targets,
                        threshold=args.conf_thresh,
                    )

                    tp += metr["tp"]
                    fp += metr["fp"]
                    fn += metr["fn"]

        eps = 1e-6
        precision = (tp) / (tp + fp + eps)
        recall = (tp) / (tp + fn + eps)
        iou = (tp) / (tp + fp + fn + eps)

        # report loss and reset
        logger.add_scalar(
            "Val Loss",
            scalar_value=mean_val_loss.item() / len(val_loader),
            global_step=current_epoch,
        )

        logger.add_scalar(
            "Mean Val Precision",
            scalar_value=precision,
            global_step=current_epoch,
        )

        logger.add_scalar(
            "Mean Val IOU",
            scalar_value=iou,
            global_step=current_epoch,
        )

        logger.add_scalar(
            "Mean Val Recall",
            scalar_value=recall,
            global_step=current_epoch,
        )

        # save final metrics for eval later
        if current_epoch + 1 >= NUM_EPOCHS:
            final_metrics = {
                "IOU": iou,
                "Recall": recall,
                "Precision": precision,
            }

        mean_val_loss = torch.zeros((1,))

        model.train()

    hyperparams = vars(args)

    logger.add_hparams(hparam_dict=hyperparams, metric_dict=final_metrics)

    logger.close()

    if args.save_model_name:
        torch.save({"model": model.state_dict()}, args.save_model_name)
