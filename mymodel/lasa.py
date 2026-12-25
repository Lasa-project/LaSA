import logging
import os
from collections import OrderedDict

import torch
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from einops import rearrange
from timm.models.registry import register_model
from torch import nn

from qwenemb.examples.qwen3_embedding_transformers import Qwen3Embedding
from viclip.modeling import allgather, interpolate_temporal_pos_embed
from viclip.vision_encoder import VisionEncoder
from viclip.viclip_vision import (
    QuickGELU,
    Transformer,
    VisionTransformer,
)

logger = logging.getLogger(__name__)

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_QWEN_MODEL_PATH = os.path.join(_REPO_ROOT, "qwen3emb", "checkpoint")
_DEFAULT_VICLIP_PT = os.path.join(_REPO_ROOT, "viclip", "ViClip-InternVid-10M-FLT.pth")


class LayerNorm(nn.LayerNorm):
    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


@register_model
def clip_joint_l14_des(
    pretrained=False,
    input_resolution=224,
    kernel_size=1,
    center=True,
    num_frames=8,
    drop_path=0.0,
    checkpoint_num=0,
    dropout=0.0,
    catlayer=18,
    catlayernum=4,
    des_dim=512,
    del_model=0,
):
    model = myVisionTransformer(
        input_resolution=input_resolution,
        patch_size=14,
        width=1024,
        layers=24,
        heads=16,
        output_dim=768,
        kernel_size=kernel_size,
        num_frames=num_frames,
        drop_path=drop_path,
        checkpoint_num=checkpoint_num,
        dropout=dropout,
        catlayer=catlayer,
        catlayernum=catlayernum,
        des_dim=des_dim,
        del_model=del_model,
    )
    return model.eval()


class myTransformer(Transformer):
    def __init__(
        self,
        width,
        layers,
        heads,
        drop_path=0.0,
        checkpoint_num=0,
        dropout=0.0,
        catlayer=18,
        catlayernum=4,
        des_dim=512,
    ):
        super().__init__(width, layers, heads, drop_path, checkpoint_num, dropout)
        self.catlayer = catlayer
        self.catlayernum = catlayernum
        self.checkpoint_num = checkpoint_num

    def _checkpointed_forward(self, blk, *inputs):
        def custom_forward(*inputs_):
            return blk(*inputs_)

        return checkpoint.checkpoint(custom_forward, *inputs)

    def forward(self, x):
        for idx, blk in enumerate(self.resblocks):
            if self.training and idx > self.checkpoint_num:
                x = self._checkpointed_forward(blk, x)
            else:
                x = blk(x)
        return x


class myVisionTransformer(VisionTransformer):
    def __init__(
        self,
        input_resolution,
        patch_size,
        width,
        layers,
        heads,
        output_dim=None,
        kernel_size=1,
        num_frames=8,
        drop_path=0,
        checkpoint_num=0,
        dropout=0.0,
        temp_embed=True,
        catlayer=18,
        catlayernum=4,
        des_dim=512,
        del_model=0,
    ):
        super().__init__(
            input_resolution,
            patch_size,
            width,
            layers,
            heads,
            output_dim,
            kernel_size,
            num_frames,
            drop_path,
            checkpoint_num,
            dropout,
            temp_embed,
        )
        self.des_dim = des_dim
        self.del_model = del_model
        self.transformer = myTransformer(
            width,
            layers,
            heads,
            drop_path=drop_path,
            checkpoint_num=checkpoint_num,
            dropout=dropout,
            catlayer=catlayer,
            catlayernum=catlayernum,
            des_dim=des_dim,
        )
        num_blocks_to_keep = max(0, len(self.transformer.resblocks) - self.del_model)
        self.transformer.resblocks = self.transformer.resblocks[:num_blocks_to_keep]
        self.proj = None
        self.ln_post = None

    @torch.jit.ignore
    def no_weight_decay(self):
        return {
            "positional_embedding",
            "class_embedding",
            "temporal_positional_embedding",
            "des_pos_embedding",
        }

    def forward(self, x, masking_prob=0.0):
        x = self.conv1(x)
        B, C, T, H, W = x.shape
        x = x.permute(0, 2, 3, 4, 1).reshape(B * T, H * W, C)
        x = torch.cat(
            [
                self.class_embedding.to(x.dtype)
                + torch.zeros(
                    x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device
                ),
                x,
            ],
            dim=1,
        )
        x = x + self.positional_embedding.to(x.dtype)
        cls_tokens = x[:B, :1, :]
        x = x[:, 1:]
        x = rearrange(x, "(b t) n m -> (b n) t m", b=B, t=T)
        if hasattr(self, "temporal_positional_embedding"):
            if x.size(1) == 1:
                x = x + self.temporal_positional_embedding.mean(1)
            else:
                x = x + self.temporal_positional_embedding
        x = rearrange(x, "(b n) t m -> b (n t) m", b=B, t=T)
        if masking_prob > 0.0:
            x = self.mask_tokens(x, masking_prob)
        x = torch.cat((cls_tokens, x), dim=1)
        x = self.ln_pre(x)
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        hidden_x = x.permute(1, 0, 2)
        x = x.permute(1, 0, 2)
        return x, hidden_x


class myVisionEncoder(VisionEncoder):
    def __init__(
        self,
        vision_encoder_checkpoint_num=24,
        des_dim=512,
        catlayernum=4,
        catlayer=18,
        del_model=0,
    ):
        super(myVisionEncoder, self).__init__(vision_encoder_checkpoint_num)
        self.vision_encoder = clip_joint_l14_des(
            catlayer=catlayer,
            des_dim=des_dim,
            checkpoint_num=vision_encoder_checkpoint_num,
            catlayernum=catlayernum,
            del_model=del_model,
        )

    def encode_vision(self, image, test=False):
        device = next(self.parameters()).device
        image = image.to(device)
        if image.ndim == 5:
            image = image.permute(0, 2, 1, 3, 4).contiguous()
        else:
            image = image.unsqueeze(2)
        if not test and self.masking_prob > 0.0:
            return self.vision_encoder(image, masking_prob=self.masking_prob)
        return self.vision_encoder(image)

    def get_vid_features(self, input_frames):
        clip_feat = self.encode_vision(input_frames, test=True)
        clip_feat = (clip_feat[0].float(), clip_feat[1].float())
        return clip_feat


class vision_proj_layer(nn.Module):
    def __init__(self, input_dim=1024, output_dim=1024, num_queries=16, device="cpu"):
        super(vision_proj_layer, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_queries = num_queries
        self.ln_mlp = LayerNorm(input_dim)
        self.mlp = nn.Sequential(
            OrderedDict(
                [
                    ("fc1", nn.Linear(input_dim, 4 * input_dim)),
                    ("gelu", QuickGELU()),
                    ("fc2", nn.Linear(4 * input_dim, input_dim)),
                ]
            )
        )
        self.out_proj = nn.Linear(input_dim, output_dim)
        self._initialize_weights()

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.constant_(module.bias, 0)

    def forward(self, x, use_checkpoint: bool = False, aggregate: str = "mean"):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        queries = x[:, 0, :]
        if use_checkpoint and self.training:
            queries = queries + checkpoint.checkpoint(self.mlp, self.ln_mlp(queries))
        else:
            queries = queries + self.mlp(self.ln_mlp(queries))
        return self.out_proj(queries)


class LaSA(nn.Module):
    def __init__(
        self,
        video_len=12,
        catlayernum=4,
        trained_layer_vision=8,
        trained_layer_text=8,
        catlayer=18,
        rankargs=None,
        device="cpu",
        del_model=0,
        state_dict_path=None,
        pretrain_dict_path=None,
        use_lora=False,
        qwen_model_path=None,
        viclip_pt=None,
    ):
        super(LaSA, self).__init__()
        self.trained_layer_vision = trained_layer_vision
        self.trained_layer_text = trained_layer_text
        self.del_model = del_model
        if qwen_model_path is None:
            qwen_model_path = _DEFAULT_QWEN_MODEL_PATH
        if viclip_pt is None:
            viclip_pt = _DEFAULT_VICLIP_PT
        self.qwen_model = Qwen3Embedding(
            qwen_model_path, max_length=72, device=device, use_lora=use_lora
        )
        self.des_dim = 1024
        self.vision_model = myVisionEncoder(
            vision_encoder_checkpoint_num=24 - self.trained_layer_vision - self.del_model,
            des_dim=self.des_dim,
            catlayernum=catlayernum,
            catlayer=catlayer,
            del_model=del_model,
        ).float()
        self.vision_proj_layer = vision_proj_layer()
        self.rankargs = rankargs
        if not pretrain_dict_path:
            if state_dict_path:
                state_dict = torch.load(state_dict_path, map_location="cpu")
            else:
                state_dict = torch.load(viclip_pt, map_location="cpu")["model"]
            self.vision_model.load_state_dict(state_dict, strict=False)
        else:
            checkpoint = torch.load(pretrain_dict_path, map_location="cpu")
            self.load_state_dict(checkpoint, strict=False)
        with torch.no_grad():
            original_param = self.vision_model.vision_encoder.temporal_positional_embedding
            interpolated = interpolate_temporal_pos_embed(original_param.data, T=video_len)
            self.vision_model.vision_encoder.temporal_positional_embedding = nn.Parameter(
                interpolated, requires_grad=original_param.requires_grad
            )
        self.vision_model.temp = None
        self.freezemodel(self.trained_layer_vision, self.trained_layer_text)

    def freezemodel(self, num_vision, num_text):
        for param in self.vision_model.parameters():
            param.requires_grad = False
        vision_start = max(0, 24 - num_vision - self.del_model)
        vision_last_indices = list(range(23, vision_start - 1, -1))
        for name, param in self.named_parameters():
            if (
                "vision_model.vision_encoder.ln_post" in name
                and ("weight" in name or "bias" in name)
                and num_vision != 0
            ):
                param.requires_grad = True
            elif (
                "vision_model.vision_encoder.proj" in name
                and ("weight" in name or "bias" in name)
                and num_vision != 0
            ):
                param.requires_grad = True
            elif "adapter_blocks" in name and ("weight" in name or "bias" in name):
                param.requires_grad = True
            elif "des_pos_embedding" in name and ("weight" in name or "bias" in name):
                param.requires_grad = True
            elif "vision_proj_layer" in name:
                param.requires_grad = True
            elif "vision_model.vision_encoder.transformer.resblocks" in name:
                parts = name.split(".")
                resblocks_idx = parts.index("resblocks")
                layer_idx = int(parts[resblocks_idx + 1])
                if layer_idx in vision_last_indices:
                    param.requires_grad = True
        if hasattr(self.qwen_model.model, "layers") and isinstance(
            self.qwen_model.model.layers, torch.nn.ModuleList
        ):
            if num_text != 0:
                if hasattr(self.qwen_model.model, "norm"):
                    for param in self.qwen_model.model.norm.parameters():
                        param.requires_grad = True
                for layer in self.qwen_model.model.layers[-num_text:]:
                    for param in layer.parameters():
                        param.requires_grad = True

    def gettree(self, video, queries, captions, video_mask=None, use_instruction=True):
        if video_mask is not None:
            video_mask = video_mask.view(-1, video_mask.shape[-1])
        device = next(self.parameters()).device
        video = video.to(device)
        video = video.float()
        if video.dim() > 5:
            video = video.squeeze()
        llm_query, llm_visual_output = self.get_sequence_visual_output(
            queries, video, video_mask, use_instruction
        )
        llm_caption = self.qwen_model.encode(captions, is_query=False, max_length=256)
        llm_visual_output = llm_visual_output.contiguous()
        llm_query, llm_caption = llm_query.contiguous(), llm_caption.contiguous()
        llm_visual_output = allgather(llm_visual_output, self.rankargs)
        llm_query = allgather(llm_query, self.rankargs)
        llm_caption = allgather(llm_caption, self.rankargs)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()
        return llm_visual_output, llm_query, llm_caption

    def forward(self, video, queries, captions, video_mask=None):
        return self.gettree(video, queries, captions, video_mask)

    def get_sequence_output(self, input_ids, is_query=True):
        llm_query = self.qwen_model.encode(input_ids, is_query=is_query)
        if hasattr(self, "textproj"):
            llm_query = self.textproj(llm_query)
        return llm_query

    def get_visual_output(self, video, video_mask=None, return_hidden_state=False):
        if video.dim() > 5:
            video = video.squeeze()
        video_features, x_hidden = self.vision_model.get_vid_features(video)
        video_features = video_features[:, 0, :].float()
        x_hidden = x_hidden.float()
        if hasattr(self, "vision_proj_layer"):
            x_hidden = self.vision_proj_layer(x_hidden, use_checkpoint=True)
        x_hidden = x_hidden.float()
        return (video_features, x_hidden) if return_hidden_state else x_hidden

    def get_sequence_visual_output(
        self, input_ids, video, video_mask=None, use_instruction=True
    ):
        llm_query = self.qwen_model.encode(input_ids, is_query=use_instruction)
        if hasattr(self, "textproj"):
            llm_query = self.textproj(llm_query)
        visual_output, llm_visual_output = self.get_visual_output(
            video, video_mask, return_hidden_state=True
        )
        return llm_query, llm_visual_output

    def get_covrtext_output(self, ref_text, edit_text, max_length=-1):
        def create_retrieval_instruction(ref_text, edit_text):
            return (
                "Instruct: Given a reference video description and a modification instruction, "
                "retrieve the video matching the modified content. \n"
                f"Reference: {ref_text} \n"
                f"Modification: {edit_text}"
            )

        if not isinstance(ref_text, list):
            ref_text = [ref_text]
        if not isinstance(edit_text, list):
            edit_text = [edit_text]
        if len(ref_text) != len(edit_text):
            raise ValueError("ref_text and edit_text must have the same length")
        instructions = [
            create_retrieval_instruction(ref, edit)
            for ref, edit in zip(ref_text, edit_text)
        ]
        llm_query = self.qwen_model.encode(
            instructions, is_query=False, max_length=max_length
        )
        if hasattr(self, "textproj"):
            llm_query = self.textproj(llm_query)
        return llm_query

    def _loose_similarity(self, sequence_output, visual_output, video_mask=None):
        sequence_output, visual_output = (
            sequence_output.contiguous(),
            visual_output.contiguous(),
        )
        if self.training:
            visual_output = allgather(visual_output, self.rankargs)
            sequence_output = allgather(sequence_output, self.rankargs)
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.barrier()
        visual_output = visual_output / visual_output.norm(dim=-1, keepdim=True)
        sequence_output = sequence_output / sequence_output.norm(dim=-1, keepdim=True)
        logit_scale = (
            self.logit_scale.exp() if hasattr(self, "logit_scale") else 100.0
        )
        retrieve_logits = logit_scale * torch.matmul(
            sequence_output, visual_output.t()
        )
        return retrieve_logits

    def get_similarity_logits(self, sequence_output, visual_output, video_mask=None):
        contrastive_direction = ()
        retrieve_logits = self._loose_similarity(
            sequence_output, visual_output, video_mask
        )
        return retrieve_logits, contrastive_direction

    def loss_fct(self, sim_matrix):
        bsz = sim_matrix.shape[0]
        labels = torch.arange(bsz, device=sim_matrix.device)
        loss = F.cross_entropy(sim_matrix, labels)
        return loss
