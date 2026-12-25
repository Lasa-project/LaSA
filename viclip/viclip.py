import logging
import os

import torch
from torch import nn

from viclip.modeling import (
    allgather,
    interpolate_temporal_pos_embed,
    interpolate_text_pos_embed,
)
from viclip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from viclip.viclip_text import clip_text_l14
from viclip.viclip_vision import clip_joint_l14

logger = logging.getLogger(__name__)


class ViCLIP(nn.Module):
    def __init__(
        self,
        tokenizer=None,
        pretrain=None,
        freeze_text=True,
        rankargs=None,
        video_len=8,
        model_txt_len=32,
        max_txt_l=32,
    ):
        super(ViCLIP, self).__init__()
        if pretrain is None:
            pretrain = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "ViClip-InternVid-10M-FLT.pth",
            )
        if tokenizer:
            self.tokenizer = tokenizer
        else:
            self.tokenizer = _Tokenizer()
        self.rankargs = rankargs
        self.max_txt_l = max_txt_l
        self.model_txt_len = model_txt_len
        self.vision_encoder_name = "vit_l14"
        self.vision_encoder_pretrained = False
        self.inputs_image_res = 224
        self.vision_encoder_kernel_size = 1
        self.vision_encoder_center = True
        self.video_input_num_frames = video_len
        self.vision_encoder_drop_path_rate = 0.1
        self.vision_encoder_checkpoint_num = 24
        self.is_pretrain = pretrain
        self.vision_width = 1024
        self.text_width = 768
        self.embed_dim = 768
        self.masking_prob = 0.0
        self.text_encoder_name = "vit_l14"
        self.text_encoder_pretrained = False
        self.text_encoder_d_model = 768
        self.text_encoder_vocab_size = 49408
        self.vision_encoder = self.build_vision_encoder()
        self.text_encoder = self.build_text_encoder()
        self.temp = nn.parameter.Parameter(torch.ones([]) * 1 / 100.0)
        self.temp_min = 1 / 100.0
        if pretrain:
            logger.info(f"Load pretrained weights from {pretrain}")
            loaded = torch.load(pretrain, map_location="cpu", weights_only=False)
            if isinstance(loaded, dict) and "model" in loaded:
                state_dict = loaded["model"]
            elif hasattr(loaded, "state_dict"):
                state_dict = loaded.state_dict()
            else:
                raise ValueError(
                    "Unexpected model format. Expected state dict, got TorchScript model."
                )
            self.load_state_dict(state_dict)
        if freeze_text:
            self.freeze_text()
        with torch.no_grad():
            original_param = self.vision_encoder.temporal_positional_embedding
            interpolated = interpolate_temporal_pos_embed(
                original_param.data, T=self.video_input_num_frames
            )
            self.vision_encoder.temporal_positional_embedding = nn.Parameter(
                interpolated, requires_grad=original_param.requires_grad
            )
            text_original_param = self.text_encoder.positional_embedding
            text_interpolated = interpolate_text_pos_embed(
                text_original_param.data, target_len=self.model_txt_len
            )
            self.text_encoder.positional_embedding = nn.Parameter(
                text_interpolated, requires_grad=text_original_param.requires_grad
            )

    def freeze_text(self):
        for p in self.text_encoder.parameters():
            p.requires_grad = False

    def no_weight_decay(self):
        ret = {"temp"}
        ret.update(
            {"vision_encoder." + k for k in self.vision_encoder.no_weight_decay()}
        )
        ret.update({"text_encoder." + k for k in self.text_encoder.no_weight_decay()})
        return ret

    def get_sequence_output(self, input_ids):
        return self.encode_text(input_ids)

    def get_visual_output(self, video, video_mask):
        video = video.float()
        return self.encode_vision(video, True)

    def get_sequence_visual_output(self, input_ids, video, video_mask):
        video = video.float()
        sequence_output = self.encode_text(input_ids)
        visual_output = self.encode_vision(video, True)
        return sequence_output, visual_output

    def get_three(self, input_ids, video, video_mask=None):
        video = video.float()
        sequence_output = self.encode_text(input_ids)
        visual_output = self.encode_vision(video, True)
        sequence_output, visual_output = (
            sequence_output.contiguous(),
            visual_output.contiguous(),
        )
        visual_output = allgather(visual_output, self.rankargs)
        sequence_output = allgather(sequence_output, self.rankargs)
        return visual_output, sequence_output

    def forward(
        self, image, text, raw_text, idx, log_generation=None, return_sims=False
    ):
        self.clip_contrastive_temperature()
        vision_embeds = self.encode_vision(image)
        text_embeds = self.encode_text(raw_text)
        if return_sims:
            sims = torch.nn.functional.normalize(
                vision_embeds, dim=-1
            ) @ torch.nn.functional.normalize(text_embeds, dim=-1).transpose(0, 1)
            return sims
        loss_vtc = self.clip_loss.vtc_loss(
            vision_embeds, text_embeds, idx, self.temp, all_gather=True
        )
        return dict(loss_vtc=loss_vtc)

    def encode_vision(self, image, test=False):
        device = next(self.vision_encoder.parameters()).device
        image = image.to(device)
        if image.ndim == 5:
            image = image.permute(0, 2, 1, 3, 4).contiguous()
        else:
            image = image.unsqueeze(2)
        if not test and self.masking_prob > 0.0:
            return self.vision_encoder(image, masking_prob=self.masking_prob)
        return self.vision_encoder(image)

    def encode_text(self, text):
        device = next(self.text_encoder.parameters()).device
        text = self.text_encoder.tokenize(
            text, context_length=self.model_txt_len
        ).to(device)
        return self.text_encoder(text)

    @torch.no_grad()
    def clip_contrastive_temperature(self, min_val=0.001, max_val=0.5):
        self.temp.clamp_(min=self.temp_min)

    def build_vision_encoder(self):
        encoder_name = self.vision_encoder_name
        if encoder_name != "vit_l14":
            raise ValueError(f"Not implemented: {encoder_name}")
        return clip_joint_l14(
            pretrained=self.vision_encoder_pretrained,
            input_resolution=self.inputs_image_res,
            kernel_size=self.vision_encoder_kernel_size,
            center=self.vision_encoder_center,
            num_frames=8,
            drop_path=self.vision_encoder_drop_path_rate,
            checkpoint_num=self.vision_encoder_checkpoint_num,
        )

    def build_text_encoder(self):
        encoder_name = self.text_encoder_name
        if encoder_name != "vit_l14":
            raise ValueError(f"Not implemented: {encoder_name}")
        return clip_text_l14(
            pretrained=self.text_encoder_pretrained,
            embed_dim=self.text_encoder_d_model,
            context_length=self.max_txt_l,
            vocab_size=self.text_encoder_vocab_size,
            checkpoint_num=0,
        )

    def get_text_encoder(self):
        encoder = self.text_encoder
        return encoder.bert if hasattr(encoder, "bert") else encoder

    def get_text_features(self, input_text, tokenizer, text_feature_dict={}):
        if input_text in text_feature_dict:
            return text_feature_dict[input_text]
        text_template = f"{input_text}"
        with torch.no_grad():
            text_features = self.encode_text(text_template).float()
            text_features /= text_features.norm(dim=-1, keepdim=True)
            text_feature_dict[input_text] = text_features
        return text_features

    def get_vid_features(self, input_frames):
        with torch.no_grad():
            clip_feat = self.encode_vision(input_frames, test=True).float()
            clip_feat /= clip_feat.norm(dim=-1, keepdim=True)
        return clip_feat

    def get_predict_label(self, clip_feature, text_feats_tensor, top=5):
        label_probs = (100.0 * clip_feature @ text_feats_tensor.T).softmax(dim=-1)
        top_probs, top_labels = label_probs.cpu().topk(top, dim=-1)
        return top_probs, top_labels
