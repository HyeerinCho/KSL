import os
import json
import glob
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class KSLVideoKeypointDataset(Dataset):
    """
    Step 1: 수어영상DB (103) - 수어 인식(SLR) Baseline Dataset
    경로 예시: c:\KSL\sampledata\KR_SL video\라벨링데이터\REAL\WORD\01_real_word_keypoint
    단어 단위로 분할된 프레임별 JSON 키포인트들을 모아 파이토치 텐서로 반환합니다.
    """
    def __init__(self, root_dir, max_frames=150):
        self.root_dir = root_dir
        self.max_frames = max_frames
        
        # 1. 폴더 탐색 (예: NIA_SL_WORD1501_REAL01_D)
        self.video_dirs = [os.path.join(root_dir, d) for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
        
    def __len__(self):
        return len(self.video_dirs)
        
    def _extract_word_id(self, dirname):
        # 'NIA_SL_WORD1501_REAL01_D' 파일명에서 '1501' (Word ID) 추출
        parts = dirname.split('_')
        for p in parts:
            if p.startswith('WORD'):
                try:
                    return int(p[4:])
                except ValueError:
                    pass
        return 0

    def __getitem__(self, idx):
        vid_dir = self.video_dirs[idx]
        basename = os.path.basename(vid_dir)
        word_id = self._extract_word_id(basename)
        
        # 2. JSON 파일들을 프레임 순으로 오름차순 정렬
        json_paths = sorted(glob.glob(os.path.join(vid_dir, "*.json")))
        
        hands_list, face_list, pose_list = [], [], []
        
        # 3. 개별 프레임 파싱
        for p in json_paths[:self.max_frames]:
            with open(p, 'r', encoding='utf-8') as f:
                data = json.load(f)
                people_data = data.get('people')
                if not people_data:
                    continue
                
                if isinstance(people_data, list):
                    person = people_data[0]
                else:
                    person = people_data
                
                # (A) 손(Hands) - 왼쪽 21개, 오른쪽 21개 합쳐서 42개 (x,y,conf 중 conf 제거. 2D 추출)
                left_kps = person.get('hand_left_keypoints_2d', [])
                right_kps = person.get('hand_right_keypoints_2d', [])
                
                hl = np.array(left_kps).reshape(-1, 3)[:, :2] if left_kps else np.zeros((21, 2))
                hr = np.array(right_kps).reshape(-1, 3)[:, :2] if right_kps else np.zeros((21, 2))
                hands = np.concatenate([hl, hr], axis=0) # 42 x 2
                
                # (B) 몸(Pose) - OpenPose 형태 25 x 2
                pose_kps = person.get('pose_keypoints_2d', [])
                pose = np.array(pose_kps).reshape(-1, 3)[:, :2] if pose_kps else np.zeros((25, 2))
                
                # (C) 얼굴(Face) - 70 x 2 
                face_kps = person.get('face_keypoints_2d', [])
                face = np.array(face_kps).reshape(-1, 3)[:, :2] if face_kps else np.zeros((70, 2))
                
                hands_list.append(hands)
                face_list.append(face)
                pose_list.append(pose)
                
        # 예외처리: 빈 폴더이거나 정상 프레임이 없을 경우 0 텐서 반환
        if len(hands_list) == 0:
            return torch.zeros((self.max_frames, 42, 2)), torch.zeros((self.max_frames, 70, 2)), torch.zeros((self.max_frames, 25, 2)), torch.tensor(word_id, dtype=torch.long)
        
        # 4. 프레임 병합: (N_frames x Nodes x 2)
        hands_ts = torch.tensor(np.stack(hands_list), dtype=torch.float32)
        face_ts = torch.tensor(np.stack(face_list), dtype=torch.float32)
        pose_ts = torch.tensor(np.stack(pose_list), dtype=torch.float32)
        
        num_frames = hands_ts.size(0)
        
        # 5. 시퀀스 Zero Padding 함수 (고정된 Seq 길이를 위해 모자란 부분을 0으로 채움)
        def pad_sequence(tensor):
            if num_frames < self.max_frames:
                pad_size = self.max_frames - num_frames
                pad = torch.zeros((pad_size, tensor.size(1), tensor.size(2)))
                return torch.cat([tensor, pad], dim=0)
            return tensor
                
        hands_pad = pad_sequence(hands_ts)
        face_pad = pad_sequence(face_ts)
        pose_pad = pad_sequence(pose_ts)
        
        # shape: (Batch, Max_Frames, Node_Count, Features=2) 
        # 타겟 Word ID 반환 (Baseline Classification 목적)
        return hands_pad, face_pad, pose_pad, torch.tensor(word_id, dtype=torch.long)

if __name__ == "__main__":
    # Test DataLoader
    DATA_PATH = r"C:\KSL\sampledata\KR_SL video\라벨링데이터\REAL\WORD\01_real_word_keypoint"
    
    if os.path.exists(DATA_PATH):
        print(f"데이터셋 경로 탐색 중: {DATA_PATH}")
        dataset = KSLVideoKeypointDataset(root_dir=DATA_PATH, max_frames=80)
        print(f"총 샘플 개수: {len(dataset)}")
        
        loader = DataLoader(dataset, batch_size=4, shuffle=True)
        
        for hands, face, pose, labels in loader:
            print("\n----- 배치 통과 테스트 확인 ----")
            print(f"Hands Tensor: {hands.shape}")
            print(f"Face Tensor : {face.shape}")
            print(f"Pose Tensor : {pose.shape}")
            print(f"Class (Word ID) Labels: {labels.tolist()}")
            break
        print("-------------------------------")
    else:
        print("지정된 경로를 찾을 수 없습니다. 경로가 맞는지 확인해주세요.")
