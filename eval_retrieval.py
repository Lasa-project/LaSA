import argparse
import os
import random
from types import SimpleNamespace

import numpy as np
import torch
from scipy.special import softmax
from torch.amp import autocast

from metrics import compute_metrics, tensor_text_to_video_metrics, tensor_video_to_text_sim
from mymodel.lasa import LaSA
from pretrain.dataloader import (
    dataloader_didemo_test,
    dataloader_msrvtt_test,
    dataloader_msvd_test,
)
from util import get_logger

logger = None


def get_args():
    parser = argparse.ArgumentParser(description="Retrieval evaluation")
    parser.add_argument("--datatype", default="msrvtt", type=str)
    parser.add_argument("--eval_mode", default="query", choices=["query", "long"])
    parser.add_argument("--query_instruction", default="on", choices=["on", "off"])
    parser.add_argument("--MSRVTT_csv", type=str, default=None)
    parser.add_argument("--MSRVTT_features_path", type=str, default=None)
    parser.add_argument("--MSRVTT_des_path", type=str, default=None)
    parser.add_argument("--MSVD_data_path", type=str, default=None)
    parser.add_argument("--MSVD_features_path", type=str, default=None)
    parser.add_argument("--MSVD_des_path", type=str, default=None)
    parser.add_argument("--didemo_data_path", type=str, default=None)
    parser.add_argument("--didemo_features_path", type=str, default=None)
    parser.add_argument("--didemo_des_path", type=str, default=None)
    parser.add_argument("--num_thread_reader", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--batch_size_val", type=int, default=18)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_frames", type=int, default=12)
    parser.add_argument("--model_frames", type=int, default=12)
    parser.add_argument("--del_model", type=int, default=0)
    parser.add_argument("--feature_framerate", type=int, default=2)
    parser.add_argument("--output_dir", default=None, type=str, required=True)
    parser.add_argument("--resume_model", default=None, type=str, required=True)
    parser.add_argument("--qwen_model_path", default=None, type=str)
    parser.add_argument("--viclip_pt", default=None, type=str)
    parser.add_argument("--eval_frame_order", type=int, default=0, choices=[0, 1, 2])
    parser.add_argument("--slice_framepos", type=int, default=2, choices=[0, 1, 2])
    parser.add_argument("--local_rank", type=int, default=0)
    return parser.parse_args()


def set_seed_logger(args):
    global logger
    random.seed(args.seed)
    os.environ["PYTHONHASHSEED"] = str(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if torch.cuda.is_available():
        torch.cuda.set_device(args.local_rank)
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir, exist_ok=True)
    logger = get_logger(os.path.join(args.output_dir, "test.txt"))
    logger.info("Effective parameters:")
    for key in sorted(args.__dict__):
        logger.info("  <<< {}: {}".format(key, args.__dict__[key]))
    return args


def init_device():
    if torch.cuda.is_available():
        device = torch.device("cuda:0" if torch.cuda.device_count() > 1 else "cuda")
    else:
        device = torch.device("cpu")
    return device


def load_model(args, device):
    rankargs = SimpleNamespace(rank=0, world_size=1)
    model = LaSA(
        video_len=args.max_frames,
        rankargs=rankargs,
        catlayernum=0,
        catlayer=16,
        trained_layer_vision=6,
        trained_layer_text=0,
        del_model=args.del_model,
        device=device,
        pretrain_dict_path=args.resume_model,
        qwen_model_path=args.qwen_model_path,
        viclip_pt=args.viclip_pt,
    )
    return model.to(device=device, dtype=torch.float32)


def eval_MSRVTT(args, model, test_dataloader, device):
    model = model.to(device)
    model.eval()
    all_video_features = []
    all_caption_features = []
    with torch.no_grad():
        for bid, batch in enumerate(test_dataloader):
            batch = tuple(
                t.to(device) if hasattr(t, "to") and callable(t.to) else t
                for t in batch
            )
            video_id, queries, captions, video, video_mask = batch
            queries, captions = list(queries), list(captions)
            if args.eval_mode == "long":
                llm_videos_features = model.get_visual_output(
                    video, video_mask=video_mask
                )
                llm_captions_features = model.qwen_model.encode(
                    captions, is_query=False, max_length=256
                )
            else:
                llm_captions_features, llm_videos_features = (
                    model.get_sequence_visual_output(
                        queries,
                        video,
                        video_mask=video_mask,
                        use_instruction=(args.query_instruction == "on"),
                    )
                )
            all_video_features.append(llm_videos_features.cpu())
            all_caption_features.append(llm_captions_features.cpu())
            if bid % 100 == 0:
                print(f"Processed {bid} batches")
    video_features = torch.cat(all_video_features, dim=0).float()
    caption_features = torch.cat(all_caption_features, dim=0).float()
    video_features = torch.nn.functional.normalize(video_features, dim=-1)
    caption_features = torch.nn.functional.normalize(caption_features, dim=-1)
    sim_matrix = 100.0 * caption_features @ video_features.T
    sim_matrix_dsl = sim_matrix * softmax(sim_matrix, axis=0)
    sim_matrix_dsl_T = sim_matrix.T * softmax(sim_matrix.T, axis=0)
    tv_metrics = compute_metrics(sim_matrix)
    vt_metrics = compute_metrics(sim_matrix.T)
    dsl_tv_metrics = compute_metrics(sim_matrix_dsl)
    dsl_vt_metrics = compute_metrics(sim_matrix_dsl_T)
    log_metrics(tv_metrics, vt_metrics, dsl_tv_metrics, dsl_vt_metrics)


def eval_MSVD(args, model, test_dataloader, device):
    model = model.to(device)
    cut_off_points_ = []
    if (
        hasattr(test_dataloader.dataset, "multi_sentence_per_video")
        and test_dataloader.dataset.multi_sentence_per_video
    ):
        cut_off_points_ = test_dataloader.dataset.cut_off_points
        cut_off_points_ = [itm - 1 for itm in cut_off_points_]
    model.eval()
    total_video_num = 0
    all_video_features = []
    all_caption_features = []
    all_longcaption_features = []
    with torch.no_grad():
        for bid, batch in enumerate(test_dataloader):
            batch = tuple(
                t.to(device) if hasattr(t, "to") and callable(t.to) else t
                for t in batch
            )
            video_id, queries, captions, video, video_mask = batch
            b, ts, c, h, w = video.shape
            queries, captions = list(queries), list(captions)
            with autocast(device_type="cuda", enabled=False):
                llm_captions_features = model.get_sequence_output(queries)
            all_caption_features.append(llm_captions_features.cpu())
            s_, e_ = total_video_num, total_video_num + b
            filter_inds = [
                itm - s_ for itm in cut_off_points_ if itm >= s_ and itm < e_
            ]
            if len(filter_inds) > 0:
                video, video_mask = (
                    video[filter_inds, ...],
                    video_mask[filter_inds, ...],
                )
                with autocast(device_type="cuda", enabled=False):
                    llm_videos_features = model.get_visual_output(
                        video, video_mask=video_mask
                    )
                all_video_features.append(llm_videos_features.cpu())
                long_caps = [captions[i] for i in filter_inds]
                longcap_feat = model.get_sequence_output(long_caps)
                all_longcaption_features.append(longcap_feat.cpu())
            total_video_num += b
            if bid % 100 == 0:
                print(f"Processed {bid} batches")
    video_features = torch.cat(all_video_features, dim=0).squeeze()
    caption_features = torch.cat(all_caption_features, dim=0).squeeze()
    longcaption_features = torch.cat(all_longcaption_features, dim=0).squeeze()
    video_features = video_features / video_features.norm(dim=-1, keepdim=True)
    caption_features = caption_features / caption_features.norm(dim=-1, keepdim=True)
    longcaption_features = longcaption_features / longcaption_features.norm(
        dim=-1, keepdim=True
    )
    sim_matrix = 100.0 * caption_features @ video_features.T
    sim_matrix_dsl = sim_matrix * softmax(sim_matrix, axis=0)
    longcap_sim_matrix = 100.0 * longcaption_features @ video_features.T
    longcap_sim_matrix_dsl = longcap_sim_matrix * softmax(longcap_sim_matrix, axis=0)
    longcap_sim_matrix_dsl_T = longcap_sim_matrix.T * softmax(
        longcap_sim_matrix.T, axis=0
    )
    logger.info(
        "before reshape, sim matrix size: {} x {}".format(
            sim_matrix.shape[0], sim_matrix.shape[1]
        )
    )
    cut_off_points2len_ = [itm + 1 for itm in cut_off_points_]
    max_length = max(
        [
            e_ - s_
            for s_, e_ in zip([0] + cut_off_points2len_[:-1], cut_off_points2len_)
        ]
    )
    sim_matrix_new = []
    for s_, e_ in zip([0] + cut_off_points2len_[:-1], cut_off_points2len_):
        sim_matrix_new.append(
            np.concatenate(
                (
                    sim_matrix[s_:e_],
                    np.full(
                        (max_length - e_ + s_, sim_matrix.shape[1]), -np.inf
                    ),
                ),
                axis=0,
            )
        )
    sim_matrix = np.stack(tuple(sim_matrix_new), axis=0)
    tv_metrics = tensor_text_to_video_metrics(sim_matrix)
    vt_metrics = compute_metrics(tensor_video_to_text_sim(sim_matrix))
    sim_matrix_new = []
    for s_, e_ in zip([0] + cut_off_points2len_[:-1], cut_off_points2len_):
        sim_matrix_new.append(
            np.concatenate(
                (
                    sim_matrix_dsl[s_:e_],
                    np.full(
                        (max_length - e_ + s_, sim_matrix_dsl.shape[1]), -np.inf
                    ),
                ),
                axis=0,
            )
        )
    sim_matrix_dsl = np.stack(tuple(sim_matrix_new), axis=0)
    dsl_tv_metrics = tensor_text_to_video_metrics(sim_matrix_dsl)
    dsl_vt_metrics = compute_metrics(tensor_video_to_text_sim(sim_matrix_dsl))
    log_metrics(tv_metrics, vt_metrics, dsl_tv_metrics, dsl_vt_metrics)
    tv_metrics = compute_metrics(longcap_sim_matrix)
    vt_metrics = compute_metrics(longcap_sim_matrix.T)
    dsl_tv_metrics = compute_metrics(longcap_sim_matrix_dsl)
    dsl_vt_metrics = compute_metrics(longcap_sim_matrix_dsl_T)
    logger.info("------------------------------------------------------------")
    logger.info("DSL longText-to-Video:")
    logger.info(
        "\t>>>  R@1: {:.1f} - R@5: {:.1f} - R@10: {:.1f}  - Median R: {:.1f} - Mean R: {:.1f}".format(
            dsl_tv_metrics["R1"],
            dsl_tv_metrics["R5"],
            dsl_tv_metrics["R10"],
            dsl_tv_metrics["MR"],
            dsl_tv_metrics["MeanR"],
        )
    )
    logger.info("DSL Video-to-longText:")
    logger.info(
        "\t>>>  V2T$R@1: {:.1f} - V2T$R@5: {:.1f} - V2T$R@10: {:.1f}  - V2T$Median R: {:.1f} - V2T$Mean R: {:.1f}".format(
            dsl_vt_metrics["R1"],
            dsl_vt_metrics["R5"],
            dsl_vt_metrics["R10"],
            dsl_vt_metrics["MR"],
            dsl_vt_metrics["MeanR"],
        )
    )
    logger.info("longText-to-Video:")
    logger.info(
        "\t>>>  R@1: {:.1f} - R@5: {:.1f} - R@10: {:.1f} - Median R: {:.1f} - Mean R: {:.1f}".format(
            tv_metrics["R1"],
            tv_metrics["R5"],
            tv_metrics["R10"],
            tv_metrics["MR"],
            tv_metrics["MeanR"],
        )
    )
    logger.info("Video-to-longText:")
    logger.info(
        "\t>>>  V2T$R@1: {:.1f} - V2T$R@5: {:.1f} - V2T$R@10: {:.1f} - V2T$Median R: {:.1f} - V2T$Mean R: {:.1f}".format(
            vt_metrics["R1"],
            vt_metrics["R5"],
            vt_metrics["R10"],
            vt_metrics["MR"],
            vt_metrics["MeanR"],
        )
    )


def log_metrics(tv_metrics, vt_metrics, dsl_tv_metrics, dsl_vt_metrics):
    logger.info("------------------------------------------------------------")
    logger.info("DSL Text-to-Video:")
    logger.info(
        "\t>>>  R@1: {:.1f} - R@5: {:.1f} - R@10: {:.1f}  - Median R: {:.1f} - Mean R: {:.1f}".format(
            dsl_tv_metrics["R1"],
            dsl_tv_metrics["R5"],
            dsl_tv_metrics["R10"],
            dsl_tv_metrics["MR"],
            dsl_tv_metrics["MeanR"],
        )
    )
    logger.info("DSL Video-to-Text:")
    logger.info(
        "\t>>>  V2T$R@1: {:.1f} - V2T$R@5: {:.1f} - V2T$R@10: {:.1f}  - V2T$Median R: {:.1f} - V2T$Mean R: {:.1f}".format(
            dsl_vt_metrics["R1"],
            dsl_vt_metrics["R5"],
            dsl_vt_metrics["R10"],
            dsl_vt_metrics["MR"],
            dsl_vt_metrics["MeanR"],
        )
    )
    logger.info("Text-to-Video:")
    logger.info(
        "\t>>>  R@1: {:.1f} - R@5: {:.1f} - R@10: {:.1f} - Median R: {:.1f} - Mean R: {:.1f}".format(
            tv_metrics["R1"],
            tv_metrics["R5"],
            tv_metrics["R10"],
            tv_metrics["MR"],
            tv_metrics["MeanR"],
        )
    )
    logger.info("Video-to-Text:")
    logger.info(
        "\t>>>  V2T$R@1: {:.1f} - V2T$R@5: {:.1f} - V2T$R@10: {:.1f} - V2T$Median R: {:.1f} - V2T$Mean R: {:.1f}".format(
            vt_metrics["R1"],
            vt_metrics["R5"],
            vt_metrics["R10"],
            vt_metrics["MR"],
            vt_metrics["MeanR"],
        )
    )


def main():
    global logger
    args = get_args()
    args = set_seed_logger(args)
    device = init_device()
    model = load_model(args, device)
    if args.datatype == "msrvtt":
        test_dataloader, test_length = dataloader_msrvtt_test(args)
    elif args.datatype == "msvd":
        test_dataloader, test_length = dataloader_msvd_test(args)
    elif args.datatype == "didemo":
        test_dataloader, test_length = dataloader_didemo_test(args)
    else:
        raise ValueError(f"unknown datatype: {args.datatype}")
    logger.info("***** Running test *****")
    logger.info("  Num examples = %d", test_length)
    logger.info("  Batch size = %d", args.batch_size_val)
    logger.info("  Num steps = %d", len(test_dataloader))
    if args.datatype == "msrvtt" or args.datatype == "didemo":
        eval_MSRVTT(args, model, test_dataloader, device)
    elif args.datatype == "msvd":
        eval_MSVD(args, model, test_dataloader, device)


if __name__ == "__main__":
    main()
