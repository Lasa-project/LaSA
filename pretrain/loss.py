import torch
import torch.nn.functional as F

def infonce_loss(visual_output, text_features, scale):


    bsz = visual_output.shape[0]
    visual_output = visual_output / visual_output.norm(dim=-1, keepdim=True)

    text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    retrieve_logits = scale * torch.matmul(text_features, visual_output.t())

    labels = torch.arange(bsz, device=retrieve_logits.device)


    loss_v2t = F.cross_entropy(retrieve_logits.T, labels)

    loss_t2v = F.cross_entropy(retrieve_logits, labels)

    return (loss_v2t + loss_t2v) / 2


def kl_structure_loss(video_features, query_features, caption_features, scale=100.0):


    video_features = video_features / video_features.norm(dim=-1, keepdim=True)

    query_features = query_features / query_features.norm(dim=-1, keepdim=True)

    caption_features = caption_features / caption_features.norm(dim=-1, keepdim=True)

    video_sim = scale * video_features @ query_features.T
    text_sim = scale * caption_features @ query_features.T

    video_prob = F.log_softmax(video_sim, dim=-1)
    text_prob = F.softmax(text_sim, dim=-1)

    kl_loss = F.kl_div(video_prob, text_prob, reduction='batchmean')
    return kl_loss

def kl_structure_loss2(llm_video_features, llm_text_features, clip_video_features, clip_text_features, scale=20.0, use_dsl=False):
    llm_video_features = llm_video_features / llm_video_features.norm(dim=-1, keepdim=True)
    llm_text_features = llm_text_features / llm_text_features.norm(dim=-1, keepdim=True)
    clip_video_features = clip_video_features / clip_video_features.norm(dim=-1, keepdim=True)
    clip_text_features = clip_text_features / clip_text_features.norm(dim=-1, keepdim=True)


    llm_sim = scale * llm_video_features @ llm_text_features.T
    clip_sim = scale * clip_video_features @ clip_text_features.T


    if use_dsl:
        clip_weight = F.softmax(clip_sim, dim=0).detach()
        clip_sim_dsl = clip_sim * clip_weight
        text_prob = F.softmax(clip_sim_dsl, dim=-1)

        llm_weight = F.softmax(llm_sim, dim=0)
        llm_sim_dsl = llm_sim * llm_weight
        video_prob = F.log_softmax(llm_sim_dsl, dim=-1)
    else:
        clip_sim = scale * clip_video_features @ clip_text_features.T
        text_prob = F.softmax(clip_sim, dim=-1)
        video_prob = F.log_softmax(llm_sim, dim=-1)

    kl_loss = F.kl_div(video_prob, text_prob, reduction='batchmean')
    return kl_loss
