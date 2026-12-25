import argparse
import gc
import os
import random
import time
from types import SimpleNamespace

import numpy as np
import torch
from scipy.special import softmax
from torch.amp import GradScaler, autocast

from metrics import compute_metrics
from modules.optimization import BertAdam
from mymodel.lasa import LaSA
from pretrain.dataloader import dataloader_msrvtt_test
from pretrain.dataset import MSRVTT_TrainDataLoader
from pretrain.loss import infonce_loss
from util import get_logger

logger = None
scaler = GradScaler()


def get_args():
    parser = argparse.ArgumentParser(description="MSRVTT fine-tuning")
    parser.add_argument("--task_id", type=str, default="msrvtt")
    parser.add_argument("--do_train", action="store_true")
    parser.add_argument("--MSRVTT_traincsv", type=str, required=True)
    parser.add_argument("--MSRVTT_trainjson", type=str, required=True)
    parser.add_argument("--MSRVTT_train_des_path", type=str, default=None)
    parser.add_argument("--MSRVTT_csv", type=str, required=True)
    parser.add_argument("--MSRVTT_des_path", type=str, default=None)
    parser.add_argument("--MSRVTT_features_path", type=str, required=True)
    parser.add_argument("--qwen_model_path", type=str, default=None)
    parser.add_argument("--viclip_pt", type=str, default=None)
    parser.add_argument("--num_thread_reader", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=90)
    parser.add_argument("--batch_size_val", type=int, default=36)
    parser.add_argument("--n_display", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_frames", type=int, default=8)
    parser.add_argument("--model_frames", type=int, default=8)
    parser.add_argument("--del_model", type=int, default=0)
    parser.add_argument("--feature_framerate", type=int, default=2)
    parser.add_argument("--output_dir", default=None, type=str, required=True)
    parser.add_argument("--resume_model", default=None, type=str)
    parser.add_argument("--resume_opt", default=None, type=str)
    parser.add_argument("--warmup_proportion", default=0.1, type=float)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--world_size", default=0, type=int)
    parser.add_argument("--local_rank", default=0, type=int)
    parser.add_argument("--rank", default=0, type=int)
    parser.add_argument("--coef_lr", type=float, default=1.0)
    parser.add_argument("--train_frame_order", type=int, default=0, choices=[0, 1, 2])
    parser.add_argument("--eval_frame_order", type=int, default=0, choices=[0, 1, 2])
    parser.add_argument("--slice_framepos", type=int, default=2, choices=[0, 1, 2])
    parser.add_argument("--use_lora", action="store_true")
    args = parser.parse_args()
    if args.gradient_accumulation_steps < 1:
        raise ValueError(
            "Invalid gradient_accumulation_steps parameter: {}, should be >= 1".format(
                args.gradient_accumulation_steps
            )
        )
    if not args.do_train:
        raise ValueError("`do_train` must be True.")
    args.batch_size = int(args.batch_size / args.gradient_accumulation_steps)
    return args


def init_distributed():
    if (
        "RANK" in os.environ
        and "WORLD_SIZE" in os.environ
        and not torch.distributed.is_initialized()
    ):
        torch.distributed.init_process_group(backend="nccl")


def barrier():
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()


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
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        world_size = torch.distributed.get_world_size()
        rank = torch.distributed.get_rank()
    else:
        world_size, rank = 1, 0
    if torch.cuda.is_available():
        torch.cuda.set_device(args.local_rank)
    args.world_size = world_size
    args.rank = rank
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir, exist_ok=True)
    logger = get_logger(os.path.join(args.output_dir, "qwen3log.txt"))
    if args.local_rank == 0:
        logger.info("Effective parameters:")
        for key in sorted(args.__dict__):
            logger.info("  <<< {}: {}".format(key, args.__dict__[key]))
    return args


def init_device(args, local_rank):
    global logger
    device = (
        torch.device("cuda", local_rank)
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    n_gpu = torch.cuda.device_count()
    logger.info("device: {} n_gpu: {}".format(device, n_gpu))
    args.n_gpu = n_gpu
    if (
        args.batch_size % args.world_size != 0
        or args.batch_size_val % args.world_size != 0
    ):
        raise ValueError(
            "Invalid batch_size/batch_size_val and world_size parameter: {}%{} and {}%{}, should be == 0".format(
                args.batch_size,
                args.world_size,
                args.batch_size_val,
                args.world_size,
            )
        )
    return device, n_gpu


def init_model(args, device):
    rankargs = SimpleNamespace(rank=args.rank, world_size=args.world_size)
    model = LaSA(
        video_len=args.model_frames,
        rankargs=rankargs,
        catlayernum=0,
        catlayer=16,
        trained_layer_vision=24,
        trained_layer_text=0,
        del_model=args.del_model,
        device=device,
        use_lora=args.use_lora,
        qwen_model_path=args.qwen_model_path,
        viclip_pt=args.viclip_pt,
    )
    if not args.use_lora:
        for p in model.qwen_model.parameters():
            p.requires_grad = False
    model = model.to(device=device, dtype=torch.float32)
    return model


class MSRVTT_TrainDataLoaderWithCaption(MSRVTT_TrainDataLoader):
    def __init__(self, *args, description_path=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.long_descriptions = {}
        if description_path:
            with open(description_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    idx = line.find(" ")
                    if idx == -1:
                        continue
                    video_id = line[:idx].rsplit(".", 1)[0]
                    self.long_descriptions[video_id] = line[idx + 1 :].strip()

    def __getitem__(self, idx):
        video_id, sentence, _, video, video_mask = super().__getitem__(idx)
        caption = self.long_descriptions.get(video_id) or sentence
        return video_id, sentence, caption, video, video_mask


def dataloader_msrvtttrain_main(args):
    dataset = MSRVTT_TrainDataLoaderWithCaption(
        csv_path=args.MSRVTT_traincsv,
        json_path=args.MSRVTT_trainjson,
        features_path=args.MSRVTT_features_path,
        feature_framerate=args.feature_framerate,
        max_frames=args.max_frames,
        frame_order=args.train_frame_order,
        slice_framepos=args.slice_framepos,
        description_path=args.MSRVTT_train_des_path or None,
    )
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        train_sampler = torch.utils.data.distributed.DistributedSampler(dataset)
    else:
        train_sampler = None
    per_rank_batch = max(1, args.batch_size // max(1, args.world_size))
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=per_rank_batch,
        num_workers=args.num_thread_reader,
        pin_memory=False,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        drop_last=True,
    )
    return dataloader, len(dataset), train_sampler


def prep_optimizer(
    args, model, num_train_optimization_steps, device, n_gpu, local_rank, coef_lr=1.0
):
    if hasattr(model, "module"):
        model = model.module
    param_optimizer = [
        (name, param)
        for name, param in model.named_parameters()
        if param.requires_grad
    ]
    param_optimizer = [
        param for param in param_optimizer if not param[0].startswith("dinov2")
    ]
    no_decay = ["bias", "LayerNorm.bias", "LayerNorm.weight"]
    decay_param_tp = [
        (n, p)
        for n, p in param_optimizer
        if not any(nd in n for nd in no_decay)
    ]
    no_decay_param_tp = [
        (n, p) for n, p in param_optimizer if any(nd in n for nd in no_decay)
    ]
    pretrained_keys = (
        "text_model.",
        "fg_encoder.",
        "clip",
        "vision_model.",
        "qwen_model.",
    )
    decay_pretrained_param_tp = [
        (n, p)
        for n, p in decay_param_tp
        if any(k in n for k in pretrained_keys)
        and ("adapter" not in n and "lora" not in n)
    ]
    decay_nopretrained_param_tp = [
        (n, p)
        for n, p in decay_param_tp
        if not any(k in n for k in pretrained_keys)
        or "adapter" in n
        or "lora" in n
    ]
    no_decay_pretrained_param_tp = [
        (n, p)
        for n, p in no_decay_param_tp
        if any(k in n for k in pretrained_keys)
        and ("adapter" not in n and "lora" not in n)
    ]
    no_decay_nopretrained_param_tp = [
        (n, p)
        for n, p in no_decay_param_tp
        if not any(k in n for k in pretrained_keys)
        or "adapter" in n
        or "lora" in n
    ]
    weight_decay = 0.01
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in decay_pretrained_param_tp],
            "weight_decay": weight_decay,
            "lr": args.lr * coef_lr,
        },
        {
            "params": [p for n, p in decay_nopretrained_param_tp],
            "weight_decay": weight_decay,
        },
        {
            "params": [p for n, p in no_decay_pretrained_param_tp],
            "weight_decay": 0.0,
            "lr": args.lr * coef_lr,
        },
        {
            "params": [p for n, p in no_decay_nopretrained_param_tp],
            "weight_decay": 0.0,
        },
    ]
    if local_rank == 0:
        print("Optimizer Parameter Groups:")
        for label, group in (
            ("decay_pretrained", decay_pretrained_param_tp),
            ("decay_nopretrained", decay_nopretrained_param_tp),
            ("no_decay_pretrained", no_decay_pretrained_param_tp),
            ("no_decay_nopretrained", no_decay_nopretrained_param_tp),
        ):
            print(label + ":")
            for n, p in group:
                print(f"  {n}")
    scheduler = None
    optimizer = BertAdam(
        optimizer_grouped_parameters,
        lr=args.lr,
        warmup=args.warmup_proportion,
        schedule="warmup_cosine",
        b1=0.9,
        b2=0.98,
        e=1e-8,
        t_total=num_train_optimization_steps,
        weight_decay=weight_decay,
        max_grad_norm=1.0,
    )
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
        )
    return optimizer, scheduler, model


def save_model(epoch, args, model, optimizer, tr_loss, type_name=""):
    model_to_save = model.module if hasattr(model, "module") else model
    prefix = "" if type_name == "" else type_name + "."
    output_model_file = os.path.join(
        args.output_dir, "LaSA_epoch{}{}.pth".format(prefix, epoch)
    )
    optimizer_state_file = os.path.join(
        args.output_dir, "pytorch_opt.bin.{}{}".format(prefix, epoch)
    )
    torch.save(model_to_save.state_dict(), output_model_file)
    torch.save(
        {
            "epoch": epoch,
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": tr_loss,
        },
        optimizer_state_file,
    )
    logger.info("Model saved to %s", output_model_file)
    logger.info("Optimizer saved to %s", optimizer_state_file)
    return output_model_file


def train_epoch(
    epoch,
    args,
    model,
    train_dataloader,
    device,
    n_gpu,
    optimizer,
    scheduler,
    global_step,
    local_rank=0,
):
    global logger
    torch.cuda.empty_cache()
    model.train()
    log_step = args.n_display
    start_time = time.time()
    total_loss = 0
    for step, batch in enumerate(train_dataloader):
        video_id, queries, captions, video, video_mask = batch
        queries, captions = list(queries), list(captions)
        B, T, C, H, W = video.shape
        indices = torch.linspace(0, T - 1, args.model_frames).long()
        video_sampled = video[:, indices, :, :, :].to(device)
        with autocast(device_type="cuda"):
            llm_videos_features, llm_queries_features, _ = model(
                video_sampled, queries, captions
            )
        scale = 100.0
        loss = infonce_loss(llm_videos_features, llm_queries_features, scale)
        if n_gpu > 1:
            loss = loss.mean()
        if args.gradient_accumulation_steps > 1:
            loss = loss / args.gradient_accumulation_steps
        scaler.scale(loss).backward()
        total_loss += float(loss)
        if (step + 1) % args.gradient_accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if scheduler is not None:
                scheduler.step()
            scaler.step(optimizer)
            scaler.update()
            lr_values = sorted(list(set(optimizer.get_lr())))
            if global_step % log_step == 0 and local_rank == 0:
                logger.info(
                    "lr: %s",
                    "-".join([str("%.9f" % itm) for itm in lr_values]),
                )
            optimizer.zero_grad()
            global_step += 1
            if global_step % log_step == 0 and local_rank == 0:
                logger.info(
                    "Epoch: %d/%s, Step: %d/%d, Lr: %s, Loss: %f, Time/step: %f, Id: %s",
                    epoch + 1,
                    args.epochs,
                    step + 1,
                    len(train_dataloader),
                    "-".join([str("%f" % itm) for itm in lr_values]),
                    float(loss),
                    (time.time() - start_time)
                    / (log_step * args.gradient_accumulation_steps),
                    args.task_id,
                )
                start_time = time.time()
    total_loss = total_loss / len(train_dataloader)
    return total_loss, global_step


def _run_on_single_gpu(model, sequence_outputs, visual_outputs):
    sim_matrix = []
    for sequence_output in sequence_outputs:
        each_row = []
        for visual_output in visual_outputs:
            b1b2_logits, *_tmp = model.get_similarity_logits(
                sequence_output, visual_output
            )
            b1b2_logits = b1b2_logits.cpu().detach().numpy()
            each_row.append(b1b2_logits)
        each_row = np.concatenate(tuple(each_row), axis=-1)
        sim_matrix.append(each_row)
    return sim_matrix


def eval_epoch(args, model, test_dataloader, device, n_gpu):
    global logger
    if hasattr(model, "module"):
        model = model.module.to(device)
    else:
        model = model.to(device)
    model.eval()
    with torch.no_grad():
        batch_sequence_output_list, batch_visual_output_list = [], []
        for bid, batch in enumerate(test_dataloader):
            batch = tuple(
                t.to(device) if hasattr(t, "to") and callable(t.to) else t
                for t in batch
            )
            video_id, queries, captions, video, video_mask = batch
            queries, captions = list(queries), list(captions)
            llm_query, llm_visual_output = model.get_sequence_visual_output(
                queries, video, video_mask=video_mask
            )
            batch_sequence_output_list.append(llm_query)
            batch_visual_output_list.append(llm_visual_output)
            print("{}/{}\r".format(bid, len(test_dataloader)), end="")
        sim_matrix = _run_on_single_gpu(
            model, batch_sequence_output_list, batch_visual_output_list
        )
        sim_matrix = np.concatenate(tuple(sim_matrix), axis=0)
        sim_matrix_dsl = sim_matrix * softmax(sim_matrix, axis=0)
        sim_matrix_dsl_T = sim_matrix.T * softmax(sim_matrix.T, axis=0)
    logger.info(
        "sim matrix size: {}, {}".format(sim_matrix.shape[0], sim_matrix.shape[1])
    )
    tv_metrics = compute_metrics(sim_matrix)
    vt_metrics = compute_metrics(sim_matrix.T)
    dsl_tv_metrics = compute_metrics(sim_matrix_dsl)
    dsl_vt_metrics = compute_metrics(sim_matrix_dsl_T)
    logger.info("\t Length-T: {}, Length-V:{}".format(len(sim_matrix), len(sim_matrix[0])))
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
    R1 = tv_metrics["R1"]
    del batch_sequence_output_list
    del batch_visual_output_list
    del sim_matrix
    gc.collect()
    torch.cuda.empty_cache()
    return R1


def main():
    global logger
    args = get_args()
    if "LOCAL_RANK" in os.environ:
        args.local_rank = int(os.environ["LOCAL_RANK"])
    init_distributed()
    args = set_seed_logger(args)
    device, n_gpu = init_device(args, args.local_rank)
    model = init_model(args, device)
    test_dataloader, test_length = dataloader_msrvtt_test(args)
    if args.local_rank == 0:
        logger.info("***** Running test *****")
        logger.info("  Num examples = %d", test_length)
        logger.info("  Batch size = %d", args.batch_size_val)
        logger.info("  Num steps = %d", len(test_dataloader))
    train_dataloader, train_length, train_sampler = dataloader_msrvtttrain_main(args)
    num_train_optimization_steps = (
        (len(train_dataloader) + args.gradient_accumulation_steps - 1)
        // args.gradient_accumulation_steps
    ) * args.epochs
    coef_lr = args.coef_lr
    if args.resume_model:
        checkpoint = torch.load(args.resume_model, map_location="cpu")
        model.load_state_dict(checkpoint)
    optimizer, scheduler, model = prep_optimizer(
        args,
        model,
        num_train_optimization_steps,
        device,
        n_gpu,
        args.local_rank,
        coef_lr=coef_lr,
    )
    if args.local_rank == 0:
        logger.info("***** Running training *****")
        logger.info("  Num examples = %d", train_length)
        logger.info("  Batch size = %d", args.batch_size)
        logger.info(
            "  Num steps = %d",
            num_train_optimization_steps * args.gradient_accumulation_steps,
        )
    best_score = 0.00001
    best_output_model_file = "None"
    resumed_epoch = 0
    if args.resume_opt:
        checkpoint = torch.load(args.resume_opt, map_location="cpu")
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        resumed_epoch = checkpoint["epoch"] + 1
    global_step = 0
    barrier()
    for epoch in range(resumed_epoch, args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        tr_loss, global_step = train_epoch(
            epoch,
            args,
            model,
            train_dataloader,
            device,
            n_gpu,
            optimizer,
            scheduler,
            global_step,
            local_rank=args.local_rank,
        )
        barrier()
        if args.local_rank == 0:
            logger.info(
                "Epoch %d/%s Finished, Train Loss: %f",
                epoch + 1,
                args.epochs,
                tr_loss,
            )
            output_model_file = save_model(epoch, args, model, optimizer, tr_loss)
            del tr_loss
        torch.cuda.empty_cache()
        if args.local_rank == 0:
            logger.info("Eval on val dataset")
            R1 = eval_epoch(args, model, test_dataloader, device, n_gpu)
            if best_score <= R1:
                best_score = R1
                best_output_model_file = output_model_file
            del R1
            gc.collect()
            torch.cuda.empty_cache()
            logger.info(
                "The best model is: {}, the R1 is: {:.4f}".format(
                    best_output_model_file, best_score
                )
            )
        barrier()
        gc.collect()
        torch.cuda.empty_cache()
        barrier()


if __name__ == "__main__":
    main()
