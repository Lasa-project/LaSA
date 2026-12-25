import torch
from torch.utils.data import DataLoader

from pretrain.dataset import (
    DiDemo_DataLoader,
    MSRVTT_DataLoader,
    MSVD_DataLoader,
    PretrainData2,
)


def _parse_extra_data(extra_spec):
    if not extra_spec:
        return None
    entries = []
    for part in extra_spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "::" in part:
            jsonl_path, video_root = part.split("::", 1)
        else:
            jsonl_path, video_root = part, None
        entries.append((jsonl_path, video_root))
    return entries


def dataloader_pretrain2(args, simple=False):
    pretrain_dataset = PretrainData2(
        jsonl_path=args.pretrain_json,
        video_path=args.pretrain_video,
        extra_data=_parse_extra_data(getattr(args, "pretrain_extra", None)),
        feature_framerate=args.feature_framerate,
        max_frames=args.max_frames,
        frame_order=args.train_frame_order,
        slice_framepos=args.slice_framepos,
        simple=simple,
    )
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        train_sampler = torch.utils.data.distributed.DistributedSampler(pretrain_dataset)
    else:
        train_sampler = None
    per_rank_batch = max(1, args.batch_size // max(1, args.world_size))
    dataloader = DataLoader(
        pretrain_dataset,
        batch_size=per_rank_batch,
        num_workers=args.num_thread_reader,
        pin_memory=False,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        drop_last=True,
    )
    return dataloader, len(pretrain_dataset), train_sampler


def dataloader_msrvtt_test(args):
    msrvtt_test_dataset = MSRVTT_DataLoader(
        csv_path=args.MSRVTT_csv,
        video_path=args.MSRVTT_features_path,
        feature_framerate=args.feature_framerate,
        max_frames=args.model_frames,
        frame_order=args.eval_frame_order,
        slice_framepos=args.slice_framepos,
        description_path=args.MSRVTT_des_path,
    )
    dataloader_msrvtt = DataLoader(
        msrvtt_test_dataset,
        batch_size=args.batch_size_val,
        num_workers=args.num_thread_reader,
        shuffle=False,
        drop_last=False,
    )
    return dataloader_msrvtt, len(msrvtt_test_dataset)


def dataloader_msvd_test(args):
    msvd_test_dataset = MSVD_DataLoader(
        subset="test",
        data_path=args.MSVD_data_path,
        features_path=args.MSVD_features_path,
        feature_framerate=args.feature_framerate,
        max_frames=args.model_frames,
        frame_order=args.eval_frame_order,
        slice_framepos=args.slice_framepos,
        description_path=args.MSVD_des_path,
    )
    dataloader_msvd = DataLoader(
        msvd_test_dataset,
        batch_size=args.batch_size_val,
        num_workers=args.num_thread_reader,
        shuffle=False,
        drop_last=False,
    )
    return dataloader_msvd, len(msvd_test_dataset)


def dataloader_didemo_test(args):
    didemo_test_dataset = DiDemo_DataLoader(
        data_path=args.didemo_data_path,
        features_path=args.didemo_features_path,
        feature_framerate=args.feature_framerate,
        max_frames=args.model_frames,
        frame_order=args.eval_frame_order,
        slice_framepos=args.slice_framepos,
        description_path=args.didemo_des_path,
    )
    dataloader_didemo = DataLoader(
        didemo_test_dataset,
        batch_size=args.batch_size_val,
        num_workers=args.num_thread_reader,
        shuffle=False,
        drop_last=False,
    )
    return dataloader_didemo, len(didemo_test_dataset)
