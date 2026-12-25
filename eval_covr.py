import argparse
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import softmax
from torch.utils.data import DataLoader

from metrics import compute_metrics
from mymodel.lasa import LaSA
from pretrain.dataset_covr import CoVRReasonDataLoader, dense_webvid_covr_DataLoader
from util import get_logger
from viclip.simple_tokenizer import SimpleTokenizer

COVR_TEMPLATE = (
    "Instruct: Given a reference video description and a modification instruction, "
    "retrieve the video matching the modified content. \n"
    "Reference: {ref} \n"
    "Modification: {edit}"
)
_TOKENIZER = SimpleTokenizer()


def parse_args():
    p = argparse.ArgumentParser(description="CoVR / CoVR-R evaluation")
    p.add_argument("--task", type=str, required=True, choices=["covr", "covr_r"])
    p.add_argument("--resume_model", type=str, required=True)
    p.add_argument("--qwen_max_length", type=int, default=256)
    p.add_argument(
        "--covr_csv",
        type=str,
        default="data/CoVR/dense-webvid8m-covr_test.csv",
    )
    p.add_argument("--covr_video_root", type=str, default="data/CoVR/videos")
    p.add_argument("--covr_r_metadata", type=str, default="data/CoVR-R/metadata.jsonl")
    p.add_argument("--output_dir", type=str, default="ckpts")
    p.add_argument("--json_dir", type=str, default="eval_results")
    p.add_argument("--run_name", type=str, default=None)
    p.add_argument("--qwen_model_path", type=str, default=None)
    p.add_argument("--viclip_pt", type=str, default=None)
    p.add_argument("--batch_size_val", type=int, default=18)
    p.add_argument("--num_thread_reader", type=int, default=8)
    p.add_argument("--max_frames", type=int, default=12)
    p.add_argument("--model_frames", type=int, default=12)
    p.add_argument("--feature_framerate", type=int, default=2)
    p.add_argument("--slice_framepos", type=int, default=2, choices=[0, 1, 2])
    p.add_argument("--eval_frame_order", type=int, default=0, choices=[0, 1, 2])
    p.add_argument("--max_samples", type=int, default=-1)
    p.add_argument("--device", type=str, default=None)
    return p.parse_args()


def build_model(args, device):
    rankargs = SimpleNamespace(rank=0, world_size=1)
    model = LaSA(
        video_len=args.max_frames,
        rankargs=rankargs,
        catlayernum=0,
        catlayer=16,
        trained_layer_vision=6,
        trained_layer_text=0,
        device=device,
        pretrain_dict_path=args.resume_model,
        qwen_model_path=args.qwen_model_path,
        viclip_pt=args.viclip_pt,
    )
    print("[qwen] loaded", args.resume_model)
    return model.to(device).eval()


def build_loader(args):
    if args.task == "covr":
        base = dense_webvid_covr_DataLoader(
            csv_path=args.covr_csv,
            video_path=args.covr_video_root,
            feature_framerate=args.feature_framerate,
            max_frames=args.model_frames,
            frame_order=args.eval_frame_order,
            slice_framepos=args.slice_framepos,
        )
    else:
        base = CoVRReasonDataLoader(
            metadata_path=args.covr_r_metadata,
            feature_framerate=args.feature_framerate,
            max_frames=args.model_frames,
            frame_order=args.eval_frame_order,
            slice_framepos=args.slice_framepos,
        )
    ds = base
    if args.max_samples > 0:
        ds = torch.utils.data.Subset(base, range(min(args.max_samples, len(base))))
    loader = DataLoader(
        ds,
        batch_size=args.batch_size_val,
        num_workers=args.num_thread_reader,
        shuffle=False,
        drop_last=False,
    )
    print("Loaded samples: %d (dataset: %d)" % (len(ds), len(base)))
    return loader, len(ds), base


def token_stats(args, base):
    ctx = args.qwen_max_length
    limit = ctx - 2

    def n(text):
        try:
            return len(_TOKENIZER.encode(str(text)))
        except Exception:
            return -1

    if args.task == "covr":
        lengths = [
            n(COVR_TEMPLATE.format(ref=d, edit=e))
            for d, e in zip(base.data["description1"], base.data["edit"])
        ]
        lengths = [x for x in lengths if x >= 0]
        return {
            "context": ctx,
            "num": len(lengths),
            "median_tokens": float(np.median(lengths)),
            "frac_fit": float(np.mean([x <= limit for x in lengths])),
        }
    normal = [n(it["text_normal"]) for it in base.data]
    reason = [n(it["text_reason"]) for it in base.data]
    normal = [x for x in normal if x >= 0]
    reason = [x for x in reason if x >= 0]
    return {
        "context": ctx,
        "num": len(normal),
        "text_normal_median_tokens": float(np.median(normal)),
        "text_normal_frac_fit": float(np.mean([x <= limit for x in normal])),
        "text_reason_median_tokens": float(np.median(reason)),
        "text_reason_frac_fit": float(np.mean([x <= limit for x in reason])),
    }


@torch.inference_mode()
def encode_video(model, video, video_mask, device):
    video = video.to(device).float()
    feat = model.get_visual_output(video, video_mask=video_mask)
    return F.normalize(feat.float(), dim=-1).cpu()


@torch.inference_mode()
def encode_text(model, texts, device, qwen_max_length=256):
    feat = model.qwen_model.encode(list(texts), max_length=qwen_max_length)
    if hasattr(model, "textproj"):
        feat = model.textproj(feat)
    return F.normalize(feat.float(), dim=-1).cpu()


def mask_reference_matches(sim, ref_ids, tar_ids):
    tar_index = {}
    for j, tid in enumerate(tar_ids):
        tar_index.setdefault(tid, []).append(j)
    for i, rid in enumerate(ref_ids):
        for j in tar_index.get(rid, []):
            sim[i, j] = -10.0
    return sim


def metrics_for(sim):
    return {
        "T2V": compute_metrics(sim),
        "V2T": compute_metrics(sim.T),
        "DSL_T2V": compute_metrics(sim * softmax(sim, axis=0)),
        "DSL_V2T": compute_metrics(sim.T * softmax(sim.T, axis=0)),
    }


def log_metric(logger, name, m):
    logger.info("%s:", name)
    logger.info(
        "\t>>>  R@1: {:.1f} - R@5: {:.1f} - R@10: {:.1f} - Median R: {:.1f} - Mean R: {:.1f}".format(
            m["R1"], m["R5"], m["R10"], m["MR"], m["MeanR"]
        )
    )


def main():
    args = parse_args()
    if args.run_name is None:
        args.run_name = "covr_%s" % args.task
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.json_dir, exist_ok=True)
    logger = get_logger(os.path.join(args.output_dir, "test.txt"))
    logger.info("Effective parameters:")
    for key in sorted(vars(args)):
        logger.info("  <<< %s: %s", key, getattr(args, key))
    loader, num_samples, base = build_loader(args)
    stats = token_stats(args, base)
    print("token stats:", stats)
    logger.info("token stats: %s", json.dumps(stats, ensure_ascii=False))
    model = build_model(args, args.device)
    print("model loaded:", args.resume_model, "| device:", args.device)
    all_video, all_text_normal, all_text_reason = [], [], []
    ref_ids, tar_ids = [], []
    t0 = time.time()
    with torch.inference_mode():
        for bid, batch in enumerate(loader):
            if args.task == "covr":
                (
                    video_id1,
                    video_id2,
                    video1,
                    video_mask1,
                    video2,
                    video_mask2,
                    edits,
                    desc1,
                    desc2,
                ) = batch
                texts_normal = [
                    COVR_TEMPLATE.format(ref=d, edit=e)
                    for d, e in zip(desc1, edits)
                ]
                texts_reason = None
            else:
                (
                    video_id1,
                    video_id2,
                    video2,
                    video_mask2,
                    text_norm,
                    text_reason,
                ) = batch
                texts_normal = list(text_norm)
                texts_reason = list(text_reason)
            all_video.append(
                encode_video(model, video2, video_mask2, args.device)
            )
            all_text_normal.append(
                encode_text(model, texts_normal, args.device, args.qwen_max_length)
            )
            if texts_reason is not None:
                all_text_reason.append(
                    encode_text(
                        model, texts_reason, args.device, args.qwen_max_length
                    )
                )
            ref_ids.extend(list(video_id1))
            tar_ids.extend(list(video_id2))
            if bid % 10 == 0:
                print("Processed %d/%d batches" % (bid, len(loader)))
    video_features = torch.cat(all_video, dim=0).float().numpy()
    text_normal = torch.cat(all_text_normal, dim=0).float().numpy()
    print("video features:", video_features.shape, "| text features:", text_normal.shape)
    sim_normal = 100.0 * (text_normal @ video_features.T)
    mask_reference_matches(sim_normal, ref_ids, tar_ids)
    result = {
        "model": args.resume_model,
        "run_name": args.run_name,
        "task": args.task,
        "num_samples": num_samples,
        "max_frames": args.max_frames,
        "batch_size_val": args.batch_size_val,
        "token_stats": stats,
        "elapsed_sec": None,
        "normal": metrics_for(sim_normal),
    }
    if args.task == "covr_r":
        text_reason = torch.cat(all_text_reason, dim=0).float().numpy()
        sim_reason = 100.0 * (text_reason @ video_features.T)
        mask_reference_matches(sim_reason, ref_ids, tar_ids)
        result["reason"] = metrics_for(sim_reason)
    result["elapsed_sec"] = round(time.time() - t0, 1)
    logger.info("------------------------------------------------------------")
    if args.task == "covr_r":
        log_metric(logger, "Reason DSL Text-to-Video", result["reason"]["DSL_T2V"])
        log_metric(logger, "Reason Text-to-Video", result["reason"]["T2V"])
    log_metric(logger, "DSL Text-to-Video", result["normal"]["DSL_T2V"])
    log_metric(logger, "DSL Video-to-Text", result["normal"]["DSL_V2T"])
    log_metric(logger, "Text-to-Video", result["normal"]["T2V"])
    log_metric(logger, "Video-to-Text", result["normal"]["V2T"])
    json_path = os.path.join(args.json_dir, args.run_name + ".json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("metrics saved to:", json_path)


if __name__ == "__main__":
    main()
