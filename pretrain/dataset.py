import os
import json
import random
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from dataloaders.rawvideo_util import RawVideoExtractor

v_mean = np.array([0.48145466, 0.4578275, 0.40821073]).reshape(1, 1, 3)
v_std = np.array([0.26862954, 0.26130258, 0.27577711]).reshape(1, 1, 3)


def normalize(data):
    return (data / 255.0 - v_mean) / v_std


def video_preprocessing_cv2(video_path, fnum=24):
    try:
        video = cv2.VideoCapture(video_path)
        frames = []
        while video.isOpened():
            success, frame = video.read()
            if not success:
                break
            if frame is None or frame.shape[0] == 0 or frame.shape[1] == 0:
                print(f"Warning: invalid frame skipped {video_path}")
                continue
            frames.append(frame)

        video.release()

        if len(frames) == 0:
            print(f"[Warning] No frames read from {video_path}")
            zeros = torch.zeros((1, fnum, 3, 224, 224), dtype=torch.float32)
            return zeros

        step = max(1, len(frames) // fnum)
        frames = frames[::step][:fnum]


        if len(frames) < fnum:
            pad_num = fnum - len(frames)
            zero_frame = np.zeros_like(frames[0]) if len(frames) > 0 else np.zeros((224, 224, 3), dtype=np.uint8)
            frames.extend([zero_frame] * pad_num)

        vid_tube = []
        for fr in frames:
            fr = fr[:, :, ::-1]
            fr = cv2.resize(fr, (224, 224))
            fr = np.expand_dims(normalize(fr), axis=(0, 1))
            vid_tube.append(fr)

        vid_tube = np.concatenate(vid_tube, axis=1)
        vid_tube = np.transpose(vid_tube, (0, 1, 4, 2, 3))
        vid_tube = torch.from_numpy(vid_tube).float()

        return vid_tube

    except Exception as e:
        print(f"[Error] Processing video {video_path} failed with error: {e}")
        exit()
        return None


class PretrainData2(Dataset):
    def __init__(
            self,
            jsonl_path,
            video_path,
            extra_data=None,
            feature_framerate=2.0,
            max_frames=24,
            image_resolution=224,
            frame_order=0,
            slice_framepos=2,
            simple=False
    ):
        self.caption = {}
        self.data = []
        sources = [(jsonl_path, video_path)]
        if extra_data:
            sources.extend(extra_data)
        for jsonl_file, video_base_path in sources:
            if not jsonl_file:
                continue
            self._add_from_jsonl(jsonl_file, video_base_path, simple)
        self.video_path = video_path
        self.feature_framerate = feature_framerate
        self.max_frames = max_frames
        self.frame_order = frame_order
        assert self.frame_order in [0, 1, 2]
        self.slice_framepos = slice_framepos
        assert self.slice_framepos in [0, 1, 2]
        self.sample_len = len(self.data)
        self.rawVideoExtractor = RawVideoExtractor(framerate=feature_framerate, size=image_resolution)

    def _add_from_jsonl(self, jsonl_file, video_base_path, simple=False):
        with open(jsonl_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                video_id = item.get('id') or item.get('video_name') or item.get('name') or item.get('video_path')
                video_key = item.get('video') or item.get('video_path') or item.get('name')
                if video_key is None:
                    continue
                if video_base_path:
                    if os.path.isabs(video_key):
                        candidate = os.path.join(video_base_path, os.path.basename(video_key))
                        video_full_path = candidate if os.path.exists(candidate) else video_key
                    else:
                        video_full_path = os.path.join(video_base_path, video_key)
                else:
                    video_full_path = video_key
                if not os.path.exists(video_full_path):
                    continue
                caption = item.get('caption')
                if caption is None:
                    caption = item.get('sentence', '')
                queries = item.get('queries')
                if queries:
                    if simple:
                        self.caption[video_id] = caption
                        self.data.append({'id': video_id, 'video': video_full_path, 'query': queries[-1]})
                    else:
                        for query in queries:
                            self.caption[video_id] = caption
                            self.data.append({'id': video_id, 'video': video_full_path, 'query': query})
                else:
                    self.caption[video_id] = caption
                    self.data.append({'id': video_id, 'video': video_full_path, 'query': caption})

    def __len__(self):
        return self.sample_len

    def __getitem__(self, idx):
        item = self.data[idx]
        video = video_preprocessing_cv2(item['video'], fnum=self.max_frames)
        video_mask = torch.ones((1, self.max_frames), dtype=torch.long)
        video = video.squeeze()
        video_mask = video_mask.squeeze()
        captions = self.caption[item['id']]
        return item['video'], item['query'], captions, video, video_mask


class MSRVTT_TrainDataLoader(Dataset):

    def __init__(
            self,
            csv_path,
            json_path,
            features_path,
            feature_framerate=2.0,
            max_frames=24,
            image_resolution=224,
            frame_order=0,
            slice_framepos=2,
            split_video_txt=None,
            split_video_path=None
    ):
        self.csv = pd.read_csv(csv_path)
        self.data = json.load(open(json_path, 'r'))
        self.features_path = features_path
        self.feature_framerate = feature_framerate
        self.max_frames = max_frames

        self.frame_order = frame_order
        self.split_video_txt = split_video_txt
        self.split_video_path = split_video_path
        assert self.frame_order in [0, 1, 2]

        self.slice_framepos = slice_framepos
        assert self.slice_framepos in [0, 1, 2]

        self.unfold_sentences = True
        self.sample_len = 0
        if self.unfold_sentences:
            train_video_ids = list(self.csv['video_id'].values)
            self.sentences_dict = {}
            video_groups = defaultdict(list)
            for itm in self.data['sentences']:
                vid = itm['video_id']
                if vid in train_video_ids:
                    video_groups[vid].append(itm['caption'])
            for vid, captions in video_groups.items():
                selected = random.sample(captions, min(20, len(captions)))
                for caption in selected:
                    self.sentences_dict[len(self.sentences_dict)] = (vid, caption)
            if self.split_video_txt:
                split_video_dict = {}
                txt_files = self.split_video_txt.split(',')
                for txt_file in txt_files:
                    with open(txt_file, "r", encoding="utf-8") as file:
                        for line in file:
                            parts = line.strip().split(" ", 1)
                            if len(parts) == 2:
                                video_name, description = parts
                                video_name = video_name.rsplit(".", 1)[0]
                                if video_name in split_video_dict:
                                    split_video_dict[video_name].append(description)
                                else:
                                    split_video_dict[video_name] = [description]
                for video_name, descriptions in split_video_dict.items():
                    for description in descriptions:
                        self.sentences_dict[len(self.sentences_dict)] = (video_name, description)

            self.sample_len = len(self.sentences_dict)
        else:
            num_sentences = 0
            self.sentences = defaultdict(list)
            s_video_id_set = set()
            for itm in self.data['sentences']:
                self.sentences[itm['video_id']].append(itm['caption'])
                num_sentences += 1
                s_video_id_set.add(itm['video_id'])


            self.parent_ids = {}
            self.children_video_ids = defaultdict(list)
            for itm in self.data['videos']:
                vid = itm["video_id"]
                url_posfix = itm["url"].split("?v=")[-1]
                self.parent_ids[vid] = url_posfix
                self.children_video_ids[url_posfix].append(vid)
            self.sample_len = len(self.csv)


    def __len__(self):
        return self.sample_len

    def __getitem__(self, idx):
        video_id, sentence = self.sentences_dict[idx]
        video_path = os.path.join(self.features_path, "{}.mp4".format(video_id))
        video = video_preprocessing_cv2(video_path, fnum=self.max_frames)
        video_mask = torch.ones((1, self.max_frames), dtype=torch.long)
        video = video.squeeze()
        video_mask = video_mask.squeeze()
        return video_id, sentence, '', video, video_mask


class MSRVTT_DataLoader(Dataset):

    def __init__(
            self,
            csv_path,
            video_path,
            feature_framerate=2.0,
            max_frames=24,
            image_resolution=224,
            frame_order=0,
            slice_framepos=2,
            description_path=None
    ):
        self.data = pd.read_csv(csv_path)
        self.video_path = video_path
        self.feature_framerate = feature_framerate
        self.max_frames = max_frames

        self.frame_order = frame_order
        assert self.frame_order in [0, 1, 2]

        self.slice_framepos = slice_framepos
        assert self.slice_framepos in [0, 1, 2]

        self.rawVideoExtractor = RawVideoExtractor(framerate=feature_framerate, size=image_resolution)
        self.video_descriptions = {}
        if description_path:
            self.video_descriptions = self._load_descriptions(description_path)

    def _load_descriptions(self, description_path):
        video_descriptions = {}

        try:
            with open(description_path, 'r', encoding='utf-8') as file:
                for line_num, line in enumerate(file, 1):
                    line = line.strip()
                    if not line:
                        continue

                    first_space_index = line.find(' ')
                    if first_space_index == -1:
                        print(f"Warning: no space separator on line {line_num}: {line}")
                        continue

                    video_id_with_ext = line[:first_space_index]
                    description = line[first_space_index + 1:].strip()

                    video_id = video_id_with_ext.rsplit('.', 1)[0]
                    video_descriptions[video_id] = description

            print(f"Loaded {len(video_descriptions)} video descriptions")

        except FileNotFoundError:
            print(f"Warning: description file not found: {description_path}")
        except Exception as e:
            print(f"Error loading description file: {e}")

        return video_descriptions

    def get_description_by_videoid(self, video_id):


        return self.video_descriptions.get(video_id, "")

    def __len__(self):
        return len(self.data)

    def _get_rawvideo(self, choice_video_ids):
        assert isinstance(choice_video_ids, list)
        video_mask = torch.zeros((len(choice_video_ids), self.max_frames), dtype=torch.long)
        max_video_length = [0] * len(choice_video_ids)


        video = torch.zeros((len(choice_video_ids), self.max_frames, 1, 3,
                        self.rawVideoExtractor.size, self.rawVideoExtractor.size))

        for i, video_id in enumerate(choice_video_ids):

            video_path = os.path.join(self.video_path, "{}.mp4".format(video_id))
            if os.path.exists(video_path) is False:
                video_path = video_path.replace(".mp4", ".webm")

            raw_video_data = self.rawVideoExtractor.get_video_data(video_path)
            raw_video_data = raw_video_data['video']
            if len(raw_video_data.shape) > 3:
                raw_video_data_clip = raw_video_data

                raw_video_slice = self.rawVideoExtractor.process_raw_data(raw_video_data_clip)
                if self.max_frames < raw_video_slice.shape[0]:
                    if self.slice_framepos == 0:
                        video_slice = raw_video_slice[:self.max_frames, ...]
                    elif self.slice_framepos == 1:
                        video_slice = raw_video_slice[-self.max_frames:, ...]
                    else:
                        sample_indx = np.linspace(0, raw_video_slice.shape[0] - 1, num=self.max_frames, dtype=int)
                        video_slice = raw_video_slice[sample_indx, ...]
                else:
                    video_slice = raw_video_slice

                video_slice = self.rawVideoExtractor.process_frame_order(video_slice, frame_order=self.frame_order)

                slice_len = video_slice.shape[0]
                max_video_length[i] = max_video_length[i] if max_video_length[i] > slice_len else slice_len
                if slice_len < 1:
                    pass
                else:
                    video[i][:slice_len, ...] = video_slice
            else:
                print("video path: {} error. video id: {}".format(video_path, video_id))

        for i, v_length in enumerate(max_video_length):
            video_mask[i][:v_length] = 1

        return video, video_mask

    def __getitem__(self, idx):
        video_id = self.data['video_id'].values[idx]
        sentence = self.data['sentence'].values[idx]
        caption = self.get_description_by_videoid(video_id) if self.video_descriptions else ''
        video, video_mask = self._get_rawvideo([video_id])
        video = video.squeeze()
        video_mask = video_mask.squeeze()
        return video_id, sentence, caption, video, video_mask


class MSVD_DataLoader(Dataset):

    def __init__(
            self,
            subset,
            data_path,
            features_path,
            feature_framerate=1.0,
            max_frames=100,
            image_resolution=224,
            frame_order=0,
            slice_framepos=0,
            description_path=None
    ):
        self.data_path = data_path
        self.features_path = features_path
        self.feature_framerate = feature_framerate
        self.image_resolution = image_resolution
        self.max_frames = max_frames

        self.frame_order = frame_order
        assert self.frame_order in [0, 1, 2]

        self.slice_framepos = slice_framepos
        assert self.slice_framepos in [0, 1, 2]

        self.subset = subset
        assert self.subset in ["train", "val", "test"]
        video_id_path_dict = {}


        video_id_path_dict["test"] = self.data_path
        json_path = video_id_path_dict[self.subset]
        print(f"Loading annotations from: {json_path}")
        with open(json_path, "r") as f:
            data_list = json.load(f)

        video_dict = {}
        for item in data_list:
            video_id = item["video_id"]
            video_file = item["video"]
            full_path = os.path.join(self.features_path, video_file)
            video_dict[video_id] = full_path
        self.video_dict = video_dict

        self.sample_len = 0
        self.sentences_dict = {}
        self.cut_off_points = []
        for item in data_list:
            video_id = item["video_id"]
            captions = item["caption"]

            for cap in captions:
                idx = len(self.sentences_dict)
                self.sentences_dict[idx] = (video_id, cap)

            self.cut_off_points.append(len(self.sentences_dict))


        self.multi_sentence_per_video = True
        if self.subset == "val" or self.subset == "test":
            self.sentence_num = len(self.sentences_dict)
            self.video_num = len(data_list)
            assert len(self.cut_off_points) == self.video_num
            print("For {}, sentence number: {}".format(self.subset, self.sentence_num))
            print("For {}, video number: {}".format(self.subset, self.video_num))

        print("Video number: {}".format(len(self.video_dict)))
        print("Total Paire: {}".format(len(self.sentences_dict)))

        self.sample_len = len(self.sentences_dict)
        self.rawVideoExtractor = RawVideoExtractor(framerate=feature_framerate, size=image_resolution)


        self.video_descriptions = {}
        if description_path:
            self.video_descriptions = self._load_descriptions(description_path)

    def __len__(self):
        return self.sample_len

    def _load_descriptions(self, description_path):
        video_descriptions = {}

        try:
            with open(description_path, 'r', encoding='utf-8') as file:
                for line_num, line in enumerate(file, 1):
                    line = line.strip()
                    if not line:
                        continue

                    try:
                        data = json.loads(line)

                        video_id_with_ext = data.get("name", "")
                        description = data.get("caption", "")

                        if not video_id_with_ext:
                            print(f"Warning: missing name field on line {line_num}: {line}")
                            continue

                        if not description:
                            print(f"Warning: missing caption field on line {line_num}: {line}")
                            continue

                        video_id = os.path.splitext(video_id_with_ext)[0]
                        video_descriptions[video_id] = description

                    except json.JSONDecodeError as e:
                        print(f"Warning: JSON parse error on line {line_num}: {e}")
                        continue
                    except Exception as e:
                        print(f"Warning: error processing line {line_num}: {e}")
                        continue

            print(f"Loaded {len(video_descriptions)} video descriptions")

        except FileNotFoundError:
            print(f"Warning: description file not found: {description_path}")
        except Exception as e:
            print(f"Error loading description file: {e}")

        return video_descriptions

    def _get_rawvideo(self, choice_video_ids):
        video_mask = np.zeros((len(choice_video_ids), self.max_frames), dtype=np.int64)
        max_video_length = [0] * len(choice_video_ids)


        video = np.zeros((len(choice_video_ids), self.max_frames, 1, 3,
                          self.rawVideoExtractor.size, self.rawVideoExtractor.size), dtype=np.float32)

        for i, video_id in enumerate(choice_video_ids):
            video_path = self.video_dict[video_id]

            raw_video_data = self.rawVideoExtractor.get_video_data(video_path)
            raw_video_data = raw_video_data['video']

            if len(raw_video_data.shape) > 3:
                raw_video_data_clip = raw_video_data

                raw_video_slice = self.rawVideoExtractor.process_raw_data(raw_video_data_clip)
                if self.max_frames < raw_video_slice.shape[0]:
                    if self.slice_framepos == 0:
                        video_slice = raw_video_slice[:self.max_frames, ...]
                    elif self.slice_framepos == 1:
                        video_slice = raw_video_slice[-self.max_frames:, ...]
                    else:
                        sample_indx = np.linspace(0, raw_video_slice.shape[0] - 1, num=self.max_frames, dtype=int)
                        video_slice = raw_video_slice[sample_indx, ...]
                else:
                    video_slice = raw_video_slice

                video_slice = self.rawVideoExtractor.process_frame_order(video_slice, frame_order=self.frame_order)

                slice_len = video_slice.shape[0]
                max_video_length[i] = max_video_length[i] if max_video_length[i] > slice_len else slice_len
                if slice_len < 1:
                    pass
                else:
                    video[i][:slice_len, ...] = video_slice
            else:
                print("video path: {} error. video id: {}".format(video_path, video_id))

        for i, v_length in enumerate(max_video_length):
            video_mask[i][:v_length] = [1] * v_length

        return video, video_mask

    def get_description_by_videoid(self, video_id):


        return self.video_descriptions.get(video_id, "")

    def __getitem__(self, idx):
        video_id, sentence = self.sentences_dict[idx]
        caption = self.get_description_by_videoid(video_id)
        video, video_mask = self._get_rawvideo([video_id])
        video = video.squeeze()
        video_mask = video_mask.squeeze()
        return video_id, sentence, caption, video, video_mask


class DiDemo_DataLoader(Dataset):

    def __init__(
            self,
            data_path,
            features_path,
            feature_framerate=2.0,
            max_frames=24,
            image_resolution=224,
            frame_order=0,
            slice_framepos=2,
            description_path=None
    ):
        self.data = []
        self.video_dict = {}
        self.features_path = features_path
        self._load_json(data_path)
        print(f"Loaded {len(self.data)} samples from {data_path}")
        self.feature_framerate = feature_framerate
        self.max_frames = max_frames

        self.frame_order = frame_order
        assert self.frame_order in [0, 1, 2]

        self.slice_framepos = slice_framepos
        assert self.slice_framepos in [0, 1, 2]

        self.rawVideoExtractor = RawVideoExtractor(framerate=feature_framerate, size=image_resolution)
        self.video_descriptions = {}
        if description_path:
            self.video_descriptions = self._load_descriptions(description_path)

    def _load_json(self, json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            json_data = json.load(f)

        if not isinstance(json_data, list):
            raise ValueError("DiDeMo JSON need list")

        for item in json_data:
            self._process_item(item)


    def _process_item(self, item):
        video_rel_path = item["video"]
        caption = item.get("caption", "")

        video_filename = os.path.basename(video_rel_path)
        video_id = os.path.splitext(video_filename)[0]

        self.data.append((video_id, caption))

        full_path = os.path.join(self.features_path, video_filename)
        self.video_dict[video_id] = full_path

    def _load_descriptions(self, description_path):
        video_descriptions = {}

        try:
            with open(description_path, 'r', encoding='utf-8') as file:
                for line_num, line in enumerate(file, 1):
                    line = line.strip()
                    if not line:
                        continue

                    try:
                        data = json.loads(line)

                        video_id_with_ext = data.get("name", "")
                        description = data.get("caption", "")

                        if not video_id_with_ext:
                            print(f"Warning: missing name field on line {line_num}: {line}")
                            continue

                        if not description:
                            print(f"Warning: missing caption field on line {line_num}: {line}")
                            continue

                        video_id = os.path.splitext(video_id_with_ext)[0]
                        video_descriptions[video_id] = description

                    except json.JSONDecodeError as e:
                        print(f"Warning: JSON parse error on line {line_num}: {e}")
                        continue
                    except Exception as e:
                        print(f"Warning: error processing line {line_num}: {e}")
                        continue

            print(f"Loaded {len(video_descriptions)} video descriptions")

        except FileNotFoundError:
            print(f"Warning: description file not found: {description_path}")
        except Exception as e:
            print(f"Error loading description file: {e}")

        return video_descriptions

    def get_description_by_videoid(self, video_id):


        return self.video_descriptions.get(video_id, "")

    def __len__(self):
        return len(self.data)

    def _get_rawvideo(self, choice_video_ids):
        video_mask = np.zeros((len(choice_video_ids), self.max_frames), dtype=np.int64)
        max_video_length = [0] * len(choice_video_ids)


        video = np.zeros((len(choice_video_ids), self.max_frames, 1, 3,
                          self.rawVideoExtractor.size, self.rawVideoExtractor.size), dtype=np.float32)

        for i, video_id in enumerate(choice_video_ids):
            video_path = self.video_dict[video_id]

            raw_video_data = self.rawVideoExtractor.get_video_data(video_path)
            raw_video_data = raw_video_data['video']

            if len(raw_video_data.shape) > 3:
                raw_video_data_clip = raw_video_data

                raw_video_slice = self.rawVideoExtractor.process_raw_data(raw_video_data_clip)
                if self.max_frames < raw_video_slice.shape[0]:
                    if self.slice_framepos == 0:
                        video_slice = raw_video_slice[:self.max_frames, ...]
                    elif self.slice_framepos == 1:
                        video_slice = raw_video_slice[-self.max_frames:, ...]
                    else:
                        sample_indx = np.linspace(0, raw_video_slice.shape[0] - 1, num=self.max_frames, dtype=int)
                        video_slice = raw_video_slice[sample_indx, ...]
                else:
                    video_slice = raw_video_slice

                video_slice = self.rawVideoExtractor.process_frame_order(video_slice, frame_order=self.frame_order)

                slice_len = video_slice.shape[0]
                max_video_length[i] = max_video_length[i] if max_video_length[i] > slice_len else slice_len
                if slice_len < 1:
                    pass
                else:
                    video[i][:slice_len, ...] = video_slice
            else:
                print("video path: {} error. video id: {}".format(video_path, video_id))

        for i, v_length in enumerate(max_video_length):
            video_mask[i][:v_length] = [1] * v_length

        return video, video_mask

    def __getitem__(self, idx):
        video_id, sentence = self.data[idx]
        caption = self.get_description_by_videoid(video_id) if self.video_descriptions else ''
        video, video_mask = self._get_rawvideo([video_id])
        video = video.squeeze()
        video_mask = video_mask.squeeze()
        return video_id, sentence, caption, video, video_mask
