import torch
import torch.nn as nn
from dataset_parser import KSLVideoKeypointDataset
from torch.utils.data import DataLoader

class BaselineSLMEncoder(nn.Module):
    """
    수어 인식 (Sign Language Recognition) Baseline Encoder
    손(Hands), 얼굴(Face), 몸통(Pose)의 세 스트림을 받아 Temporal Encoding을 수행하고 단어(Word ID)를 분류합니다.
    """
    def __init__(self, num_classes=3000, hidden_dim=256, max_frames=80):
        super().__init__()
        self.max_frames = max_frames
        self.hidden_dim = hidden_dim
        
        # 1. Feature Extractors
        # hands: 42 * 2 = 84 features
        self.hand_embed = nn.Linear(84, hidden_dim)
        # face: 70 * 2 = 140 features
        self.face_embed = nn.Linear(140, hidden_dim)
        # pose: 25 * 2 = 50 features
        self.pose_embed = nn.Linear(50, hidden_dim)
        
        # 2. Multi-stream Fusion (세 스트림 결합)
        self.fusion = nn.Linear(hidden_dim * 3, hidden_dim)
        
        # 3. Temporal Encoder (Transformer)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=8, batch_first=True)
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=4)
        
        # 4. Classifier Head (단어/레벨 추론)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, hands, face, pose):
        # B x Seq x Nodes x Features -> B x Seq x (Nodes*Features)
        batch_size, seq_len = hands.size(0), hands.size(1)
        
        h = hands.view(batch_size, seq_len, -1)
        f = face.view(batch_size, seq_len, -1)
        p = pose.view(batch_size, seq_len, -1)
        
        # 임베딩 차원으로 투영
        emb_h = torch.relu(self.hand_embed(h))
        emb_f = torch.relu(self.face_embed(f))
        emb_p = torch.relu(self.pose_embed(p))
        
        # Concat streams and Fuse
        combined = torch.cat([emb_h, emb_f, emb_p], dim=-1) # B x Seq x (3 * Hidden)
        fused = self.fusion(combined) # B x Seq x Hidden
        
        # Temporal Encoding
        memory = self.temporal_encoder(fused) # B x Seq x Hidden
        
        # Average Pooling over time (시계열 정보를 한 벡터로 요약)
        pooled = memory.mean(dim=1) # B x Hidden
        
        # 분류
        logits = self.classifier(pooled)
        return logits

def train_baseline():
    print("Baseline 데이터셋 로딩 중...")
    DATA_PATH = r"C:\KSL\sampledata\KR_SL video\라벨링데이터\REAL\WORD\01_real_word_keypoint"
    dataset = KSLVideoKeypointDataset(root_dir=DATA_PATH, max_frames=80)
    loader = DataLoader(dataset, batch_size=2, shuffle=True)
    
    model = BaselineSLMEncoder(num_classes=3000, hidden_dim=256)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()
    
    print("가상 훈련 루프 시작...")
    model.train()
    for batch_idx, (hands, face, pose, labels) in enumerate(loader):
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(hands, face, pose)
        
        # 손실 계산
        loss = criterion(outputs, labels)
        
        # Backward & Optimize
        loss.backward()
        optimizer.step()
        
        print(f"Batch {batch_idx+1} 완료 | Loss: {loss.item():.4f}")
        break  # 샘플 코드이므로 첫 1배치만 실행 후 종료
    
if __name__ == "__main__":
    train_baseline()
