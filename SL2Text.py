import torch
import torch.nn as nn

class MultiStreamEncoder(nn.Module):
    def __init__(self, hidden_dim=512):
        super().__init__()
        # 1. 스트림별 특징 추출 (Keypoint 기준 예제)
        self.hand_embed = nn.Linear(42, hidden_dim)  # 손 (21 x 2)
        self.face_embed = nn.Linear(936, hidden_dim) # 얼굴 (468 x 2)
        self.body_embed = nn.Linear(66, hidden_dim)  # 몸 (33 x 2)
        
        # 2. 특징 병합 후 시계열 인코딩을 위한 Transformer
        self.fusion = nn.Linear(hidden_dim * 3, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=8, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=4)

    def forward(self, hand_kp, face_kp, body_kp):
        # 각 특징 임베딩 후 Concat (Batch, Seq_len, Feature)
        h = self.hand_embed(hand_kp)
        f = self.face_embed(face_kp)
        b = self.body_embed(body_kp)
        
        combined_features = torch.cat([h, f, b], dim=-1)
        fused = self.fusion(combined_features)
        
        # 인코딩 (수어의 시계열 문맥 파악)
        memory = self.transformer_encoder(fused)
        return memory

class SignToKoreanModel(nn.Module):
    def __init__(self, vocab_size, num_glosses, hidden_dim=512):
        super().__init__()
        self.encoder = MultiStreamEncoder(hidden_dim)
        
        # 3-1. 보조 훈련용 형태소(Gloss) 예측기 (CTC 연동용)
        self.gloss_predictor = nn.Linear(hidden_dim, num_glosses)
        
        # 3-2. 한국어 문장 생성을 위한 Transformer 디코더
        decoder_layer = nn.TransformerDecoderLayer(d_model=hidden_dim, nhead=8, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=4)
        self.text_predictor = nn.Linear(hidden_dim, vocab_size)

    def forward(self, hand, face, body, target_text):
        memory = self.encoder(hand, face, body)
        
        # 형태소 예측 (CTC Loss 용)
        gloss_logits = self.gloss_predictor(memory)
        
        # 한국어 텍스트 디코딩 (Auto-regressive)
        text_out = self.decoder(target_text, memory)
        text_logits = self.text_predictor(text_out)
        
        return gloss_logits, text_logits
