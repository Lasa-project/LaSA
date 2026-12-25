import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from dataloaders.rawvideo_util import RawVideoExtractor


class dense_webvid_covr_DataLoader(Dataset):
    def __init__(
        self,
        csv_path,
        video_path,
        feature_framerate=2.0,
        max_frames=24,
        image_resolution=224,
        frame_order=0,
        slice_framepos=2,
    ):
        self.data = pd.read_csv(csv_path)
        self.video_path = video_path
        self.feature_framerate = feature_framerate
        self.max_frames = max_frames
        self.frame_order = frame_order
        assert self.frame_order in [0, 1, 2]
        self.slice_framepos = slice_framepos
        assert self.slice_framepos in [0, 1, 2]
        self.rawVideoExtractor = RawVideoExtractor(
            framerate=feature_framerate, size=image_resolution
        )

    def __len__(self):
        return len(self.data)

    def _load_video(self, video_path):
        video_mask = torch.zeros((1, self.max_frames), dtype=torch.long)
        max_video_length = [0]
        video = torch.zeros(
            (
                1,
                self.max_frames,
                1,
                3,
                self.rawVideoExtractor.size,
                self.rawVideoExtractor.size,
            )
        )
        raw_video_data = self.rawVideoExtractor.get_video_data(video_path)["video"]
        if len(raw_video_data.shape) > 3:
            raw_video_slice = self.rawVideoExtractor.process_raw_data(raw_video_data)
            if self.max_frames < raw_video_slice.shape[0]:
                if self.slice_framepos == 0:
                    video_slice = raw_video_slice[: self.max_frames, ...]
                elif self.slice_framepos == 1:
                    video_slice = raw_video_slice[-self.max_frames :, ...]
                else:
                    sample_indx = np.linspace(
                        0,
                        raw_video_slice.shape[0] - 1,
                        num=self.max_frames,
                        dtype=int,
                    )
                    video_slice = raw_video_slice[sample_indx, ...]
            else:
                video_slice = raw_video_slice
            video_slice = self.rawVideoExtractor.process_frame_order(
                video_slice, frame_order=self.frame_order
            )
            slice_len = video_slice.shape[0]
            max_video_length[0] = max(max_video_length[0], slice_len)
            if slice_len > 0:
                video[0][:slice_len, ...] = video_slice
        else:
            print("video path: {} error.".format(video_path))
        for i, v_length in enumerate(max_video_length):
            video_mask[i][:v_length] = 1
        return video, video_mask

    def _resolve_path(self, video_id):
        video_path = os.path.join(self.video_path, "{}.mp4".format(video_id))
        if os.path.exists(video_path) is False:
            video_path = video_path.replace(".mp4", ".webm")
        return video_path

    def __getitem__(self, idx):
        video_id1 = self.data["pth1"].values[idx]
        video_id2 = self.data["pth2"].values[idx]
        edit = self.data["edit"].values[idx]
        description1 = self.data["description1"].values[idx]
        description2 = self.data["description2"].values[idx]
        video1, video_mask1 = "", ""
        video2, video_mask2 = self._load_video(self._resolve_path(video_id2))
        video2 = video2.squeeze()
        video_mask2 = video_mask2.squeeze()
        return (
            video_id1,
            video_id2,
            video1,
            video_mask1,
            video2,
            video_mask2,
            edit,
            description1,
            description2,
        )


class CoVRReasonDataLoader(Dataset):
    def __init__(
        self,
        metadata_path,
        feature_framerate=2.0,
        max_frames=24,
        image_resolution=224,
        frame_order=0,
        slice_framepos=2,
    ):
        self.data = []
        with open(metadata_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                if not os.path.exists(item["video"]):
                    continue
                self.data.append(
                    {
                        "video_id1": item["video_id1"],
                        "video_id2": item["video_id2"],
                        "video": item["video"],
                        "text_normal": item["text_normal"],
                        "text_reason": item["text_reason"],
                    }
                )
        print(f"Loaded samples: {len(self.data)}")
        self.feature_framerate = feature_framerate
        self.max_frames = max_frames
        self.frame_order = frame_order
        assert self.frame_order in [0, 1, 2]
        self.slice_framepos = slice_framepos
        assert self.slice_framepos in [0, 1, 2]
        self.rawVideoExtractor = RawVideoExtractor(
            framerate=feature_framerate, size=image_resolution
        )

    def __len__(self):
        return len(self.data)

    def _get_rawvideo(self, video_path):
        video_mask = torch.zeros((1, self.max_frames), dtype=torch.long)
        video = torch.zeros(
            (
                1,
                self.max_frames,
                1,
                3,
                self.rawVideoExtractor.size,
                self.rawVideoExtractor.size,
            )
        )
        raw_video_data = self.rawVideoExtractor.get_video_data(video_path)["video"]
        max_len = 0
        if len(raw_video_data.shape) > 3:
            raw_video_slice = self.rawVideoExtractor.process_raw_data(raw_video_data)
            if self.max_frames < raw_video_slice.shape[0]:
                if self.slice_framepos == 0:
                    video_slice = raw_video_slice[: self.max_frames]
                elif self.slice_framepos == 1:
                    video_slice = raw_video_slice[-self.max_frames :]
                else:
                    sample_indx = np.linspace(
                        0,
                        raw_video_slice.shape[0] - 1,
                        num=self.max_frames,
                        dtype=int,
                    )
                    video_slice = raw_video_slice[sample_indx]
            else:
                video_slice = raw_video_slice
            video_slice = self.rawVideoExtractor.process_frame_order(
                video_slice, frame_order=self.frame_order
            )
            slice_len = video_slice.shape[0]
            max_len = max(max_len, slice_len)
            if slice_len > 0:
                video[0][:slice_len] = video_slice
        else:
            print("video path: {} error.".format(video_path))
        video_mask[0][:max_len] = 1
        return video.squeeze(), video_mask.squeeze()

    def __getitem__(self, idx):
        item = self.data[idx]
        video, video_mask = self._get_rawvideo(item["video"])
        return (
            item["video_id1"],
            item["video_id2"],
            video,
            video_mask,
            item["text_normal"],
            item["text_reason"],
        )
