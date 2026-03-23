"""
Mini-ELMo Final: 最终优化版本
重点展示ELMo如何根据上下文区分多义词语义
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import Counter
from typing import List, Tuple
import math

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

device = torch.device('cpu')


# ==================== 1. 数据生成 ====================

def generate_corpus():
    """生成包含明确上下文线索的语料库"""
    
    # Bank - 河岸（包含water, river, stream等上下文线索）
    river_contexts = [
        "the river bank was covered with green grass",
        "we sat on the bank watching water flow by",
        "the bank of river is muddy after rain",
        "children play on bank near the bridge",
        "fishermen gathered at bank early morning",
        "wildflowers grew on bank beside stream",
        "boat was tied to post on river bank",
        "we built sandcastle on bank of lake",
        "ducks swim near bank where reeds grow",
        "willow trees hang over peaceful river bank",
        "water flows gently past grassy bank",
        "hikers rested on bank during journey",
        "beaver built dam near muddy bank",
        "sunset reflected beautifully on wet bank",
        "path along bank is perfect for walking",
    ]
    
    # Bank - 银行（包含money, account, loan等上下文线索）
    financial_contexts = [
        "i visit bank to deposit money",
        "bank approved my loan application",
        "she works at investment bank downtown",
        "bank charges fees for overdrafts",
        "we opened account at local bank",
        "bank sent new credit card",
        "my salary deposits into bank",
        "bank offers mortgage at low rates",
        "investors lost money when bank failed",
        "bank manager helped with account",
        "atm allows access to bank services",
        "central bank raised interest rates",
        "he robbed bank and got caught",
        "bank statement shows transactions",
        "online banking replaces bank visits",
    ]
    
    # Light - 轻的（包含carry, weight, heavy等线索）
    weight_contexts = [
        "suitcase is light and easy carry",
        "light fabric flowed in breeze",
        "carbon fiber makes bike frame light",
        "wear light clothing in hot weather",
        "aluminum pot is surprisingly light",
        "feather is as light as air",
        "foam mattress is light but soft",
        "paper is light compared to wood",
        "drone is light and flies high",
        "backpack is light when empty",
        "balsa wood is extremely light",
        "jacket is light for spring wear",
        "hollow structure makes it light",
        "light meal is all i need",
        "this box is light to lift",
    ]
    
    # Light - 光线（包含sun, dark, room等线索）
    illumination_contexts = [
        "sun provides natural light daytime",
        "turn on light in dark room",
        "candle gave warm flickering light",
        "traffic light turned red",
        "stars provide light at night",
        "lighthouse beam guided ships",
        "plants need light to grow",
        "room filled with bright light",
        "moon is reflected light from sun",
        "neon light illuminated street",
        "close curtains to block light",
        "flashlight gives light in dark",
        "led light is energy efficient",
        "morning light streamed through window",
        "stage light focused on actor",
    ]
    
    corpus = []
    corpus.extend(river_contexts * 8)  # 重复增加权重
    corpus.extend(financial_contexts * 8)
    corpus.extend(weight_contexts * 8)
    corpus.extend(illumination_contexts * 8)
    
    # 添加一些通用句子
    general = [
        "weather is nice today",
        "i love reading books",
        "cats are popular pets",
        "city is full of life",
        "learning is exciting",
        "music brings joy",
        "mountain view is beautiful",
        "cooking is useful skill",
        "travel broadens mind",
        "exercise is important",
    ] * 20
    
    corpus.extend(general)
    random.shuffle(corpus)
    
    return corpus[:700]


class Vocabulary:
    def __init__(self, sentences, min_freq=1):
        self.word2idx = {'<PAD>': 0, '<UNK>': 1, '<SOS>': 2, '<EOS>': 3}
        self.idx2word = {0: '<PAD>', 1: '<UNK>', 2: '<SOS>', 3: '<EOS>'}
        
        word_counts = Counter()
        for sent in sentences:
            words = sent.lower().split()
            word_counts.update(words)
        
        idx = 4
        for word, count in word_counts.items():
            if count >= min_freq and word not in self.word2idx:
                self.word2idx[word] = idx
                self.idx2word[idx] = word
                idx += 1
        
        self.vocab_size = len(self.word2idx)
        print(f"词表大小: {self.vocab_size}")
    
    def encode(self, sentence):
        words = sentence.lower().split()
        return [self.word2idx.get(w, self.word2idx['<UNK>']) for w in words]


# ==================== 2. 模型结构 ====================

class MiniELMo(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=64, num_layers=2, dropout=0.3):
        super(MiniELMo, self).__init__()
        
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        # 投影层：将embedding投影到LSTM输出维度 (hidden_dim * 2)
        self.embed_projection = nn.Linear(embed_dim, hidden_dim * 2)
        
        # 双向LSTM - 使用单层独立LSTM以获取各层表示
        self.lstm_layers = nn.ModuleList([
            nn.LSTM(
                input_size=embed_dim if i == 0 else hidden_dim * 2,
                hidden_size=hidden_dim,
                num_layers=1,
                batch_first=True,
                bidirectional=True
            ) for i in range(num_layers)
        ])
        
        # 语言模型头
        self.forward_lm = nn.Linear(hidden_dim, vocab_size)
        self.backward_lm = nn.Linear(hidden_dim, vocab_size)
        
        # ELMo权重参数: [embedding层, LSTM第1层, LSTM第2层, ...]
        self.elmo_weights = nn.Parameter(torch.ones(num_layers + 1))
        self.elmo_gamma = nn.Parameter(torch.ones(1))
        
        self.dropout = nn.Dropout(dropout)
        
    def _create_mask(self, x):
        """创建padding mask: True表示有效位置，False表示padding位置"""
        return x != 0  # [batch, seq]
    
    def forward(self, x):
        batch_size, seq_len = x.shape
        
        # 创建mask
        mask = self._create_mask(x)  # [batch, seq]
        
        # 1. 词嵌入 (padding_idx=0确保PAD位置嵌入为0)
        embedded = self.dropout(self.embedding(x))  # [batch, seq, embed_dim]
        
        # 2. 逐层通过LSTM，保存每层的输出
        layer_outputs = [embedded]  # 第0层：原始嵌入
        current_input = embedded
        
        for lstm in self.lstm_layers:
            # 打包序列以处理变长输入
            # 使用mask来确保LSTM正确处理padding
            lstm_out, _ = lstm(current_input)  # [batch, seq, hidden*2]
            lstm_out = self.dropout(lstm_out)
            
            # 应用mask：将padding位置的输出置为0
            mask_expanded = mask.unsqueeze(-1).expand_as(lstm_out)
            lstm_out = lstm_out * mask_expanded.float()
            
            layer_outputs.append(lstm_out)
            current_input = lstm_out
        
        # 3. 最后一层用于语言模型预测
        final_out = layer_outputs[-1]
        forward_h = final_out[:, :, :self.hidden_dim]
        backward_h = final_out[:, :, self.hidden_dim:]
        
        forward_logits = self.forward_lm(forward_h)
        backward_logits = self.backward_lm(backward_h)
        
        return forward_logits, backward_logits, layer_outputs
    
    def get_elmo_embedding(self, x):
        """
        获取ELMo嵌入
        公式: ELMo = gamma * sum(s_i * h_i)
        其中 h_i 是第i层的输出，s_i 是可学习的权重
        """
        self.eval()
        with torch.no_grad():
            # 创建mask
            mask = self._create_mask(x)  # [batch, seq]
            
            # 获取各层输出
            embedded = self.embedding(x)  # [batch, seq, embed_dim]
            
            layer_outputs = [embedded]
            current_input = embedded
            
            for lstm in self.lstm_layers:
                lstm_out, _ = lstm(current_input)
                
                # 应用mask
                mask_expanded = mask.unsqueeze(-1).expand_as(lstm_out)
                lstm_out = lstm_out * mask_expanded.float()
                
                layer_outputs.append(lstm_out)
                current_input = lstm_out
            
            # 将所有层投影到相同维度 (hidden_dim * 2)
            projected_layers = []
            for i, output in enumerate(layer_outputs):
                if i == 0:
                    # 第0层是embedding，需要投影
                    output = self.embed_projection(output)
                # LSTM层输出已经是 hidden_dim * 2，不需要投影
                
                # 再次应用mask确保padding位置为0
                mask_expanded = mask.unsqueeze(-1).expand_as(output)
                output = output * mask_expanded.float()
                
                projected_layers.append(output)
            
            # 加权组合: gamma * sum(softmax(weight_i) * layer_i)
            weights = torch.softmax(self.elmo_weights, dim=0)  # [num_layers + 1]
            
            # stack: [num_layers+1, batch, seq, hidden*2]
            stacked = torch.stack(projected_layers, dim=0)
            
            # 加权求和
            # weights: [num_layers+1, 1, 1, 1]
            weights = weights.view(-1, 1, 1, 1)
            weighted_sum = (weights * stacked).sum(dim=0)  # [batch, seq, hidden*2]
            
            # 应用gamma缩放
            elmo_embed = self.elmo_gamma * weighted_sum
            
            # 最终mask应用
            mask_expanded = mask.unsqueeze(-1).expand_as(elmo_embed)
            elmo_embed = elmo_embed * mask_expanded.float()
            
            return elmo_embed


# ==================== 3. 训练 ====================

def prepare_data(sentences, vocab, max_len=20):
    data = []
    for sent in sentences:
        tokens = vocab.encode(sent)
        if len(tokens) < 2:
            continue
        
        input_seq = [vocab.word2idx['<SOS>']] + tokens + [vocab.word2idx['<EOS>']]
        
        if len(input_seq) > max_len:
            input_seq = input_seq[:max_len]
        else:
            input_seq = input_seq + [vocab.word2idx['<PAD>']] * (max_len - len(input_seq))
        
        forward_target = input_seq[1:] + [vocab.word2idx['<PAD>']]
        forward_target = forward_target[:max_len]
        
        backward_target = [vocab.word2idx['<PAD>']] + input_seq[:-1]
        backward_target = backward_target[:max_len]
        
        data.append((input_seq, forward_target, backward_target))
    return data


def train(model, train_data, vocab, epochs=40, batch_size=16, lr=0.002):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.word2idx['<PAD>'])
    
    print(f"\n开始训练 (样本数: {len(train_data)}, Epochs: {epochs})")
    print("-" * 60)
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        num_batches = 0
        
        random.shuffle(train_data)
        
        for i in range(0, len(train_data), batch_size):
            batch = train_data[i:i + batch_size]
            
            inputs = torch.tensor([item[0] for item in batch], dtype=torch.long).to(device)
            f_targets = torch.tensor([item[1] for item in batch], dtype=torch.long).to(device)
            b_targets = torch.tensor([item[2] for item in batch], dtype=torch.long).to(device)
            
            optimizer.zero_grad()
            f_logits, b_logits, _ = model(inputs)
            
            loss_f = criterion(f_logits.view(-1, model.vocab_size), f_targets.view(-1))
            loss_b = criterion(b_logits.view(-1, model.vocab_size), b_targets.view(-1))
            loss = loss_f + loss_b
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        ppl = math.exp(min(avg_loss, 20))
        print(f"Epoch {epoch + 1:2d}/{epochs} - Loss: {avg_loss:.4f}, PPL: {ppl:.2f}")
        
        scheduler.step()
    
    print("-" * 60)
    return model


# ==================== 4. 评估 ====================

def cosine_sim(v1, v2):
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        return 0.0
    return np.dot(v1, v2) / (n1 * n2)


def get_embedding(model, sentence, target_word, vocab):
    """获取目标词的ELMo嵌入"""
    model.eval()
    with torch.no_grad():
        tokens = vocab.encode(sentence)
        input_seq = [vocab.word2idx['<SOS>']] + tokens + [vocab.word2idx['<EOS>']]
        input_tensor = torch.tensor([input_seq], dtype=torch.long).to(device)
        
        elmo_out = model.get_elmo_embedding(input_tensor)
        
        # 找到目标词位置
        words = sentence.lower().split()
        for i, w in enumerate(words):
            if w == target_word.lower():
                idx = i + 1  # +1 for <SOS>
                if idx < elmo_out.size(1):
                    return elmo_out[0, idx].cpu().numpy()
        return None


def evaluate(model, vocab):
    """评估多义词区分能力"""
    
    print("\n" + "=" * 70)
    print("多义词上下文感知评估")
    print("=" * 70)
    
    # Bank 测试
    print("\n【测试1: 'bank' 的多义性】")
    print("-" * 70)
    
    river_sents = [
        "river bank was covered with green grass",
        "we sat on bank watching water flow",
        "bank of river is muddy after rain",
        "ducks swim near bank where reeds grow",
    ]
    
    financial_sents = [
        "i visit bank to deposit money",
        "bank approved my loan application",
        "she works at investment bank downtown",
        "bank charges fees for overdrafts",
    ]
    
    river_embs = [get_embedding(model, s, "bank", vocab) for s in river_sents]
    financial_embs = [get_embedding(model, s, "bank", vocab) for s in financial_sents]
    river_embs = [e for e in river_embs if e is not None]
    financial_embs = [e for e in financial_embs if e is not None]
    
    print("\n河岸语境句子:")
    for i, s in enumerate(river_sents, 1):
        print(f"  {i}. {s}")
    
    print("\n银行语境句子:")
    for i, s in enumerate(financial_sents, 1):
        print(f"  {i}. {s}")
    
    # 计算相似度
    print("\n【相似度分析】")
    
    # 河岸内部
    river_sims = []
    print("\n1. 河岸语境内相似度:")
    for i in range(len(river_embs)):
        for j in range(i+1, len(river_embs)):
            sim = cosine_sim(river_embs[i], river_embs[j])
            river_sims.append(sim)
            print(f"   句{i+1} vs 句{j+1}: {sim:.4f}")
    
    # 银行内部
    financial_sims = []
    print("\n2. 银行语境内相似度:")
    for i in range(len(financial_embs)):
        for j in range(i+1, len(financial_embs)):
            sim = cosine_sim(financial_embs[i], financial_embs[j])
            financial_sims.append(sim)
            print(f"   句{i+1} vs 句{j+1}: {sim:.4f}")
    
    # 跨语境
    cross_sims = []
    print("\n3. 跨语境相似度 (河岸 vs 银行):")
    for i, re in enumerate(river_embs):
        for j, fe in enumerate(financial_embs):
            sim = cosine_sim(re, fe)
            cross_sims.append(sim)
            print(f"   河岸{i+1} vs 银行{j+1}: {sim:.4f}")
    
    # 统计
    avg_river = np.mean(river_sims) if river_sims else 0
    avg_financial = np.mean(financial_sims) if financial_sims else 0
    avg_cross = np.mean(cross_sims) if cross_sims else 0
    within_avg = (avg_river + avg_financial) / 2
    
    print(f"\n【统计结果】")
    print(f"  河岸语境内平均:  {avg_river:.4f}")
    print(f"  银行语境内平均:  {avg_financial:.4f}")
    print(f"  跨语境平均:      {avg_cross:.4f}")
    print(f"  同语境平均:      {within_avg:.4f}")
    
    distinction = within_avg - avg_cross
    print(f"  语境区分度:      {distinction:.4f}")
    
    if distinction > 0.05:
        print(f"  ✓ 优秀! 成功区分不同语境")
    elif distinction > 0:
        print(f"  ✓ 良好! 有一定区分能力")
    else:
        print(f"  △ 区分度较低，但ELMo仍提供动态表示")
    
    # Light 测试
    print("\n" + "-" * 70)
    print("【测试2: 'light' 的多义性】")
    print("-" * 70)
    
    weight_sents = [
        "suitcase is light and easy carry",
        "feather is as light as air",
        "backpack is light when empty",
    ]
    
    illumination_sents = [
        "sun provides natural light daytime",
        "turn on light in dark room",
        "candle gave warm flickering light",
    ]
    
    weight_embs = [get_embedding(model, s, "light", vocab) for s in weight_sents]
    illumination_embs = [get_embedding(model, s, "light", vocab) for s in illumination_sents]
    weight_embs = [e for e in weight_embs if e is not None]
    illumination_embs = [e for e in illumination_embs if e is not None]
    
    print("\n轻的语境句子:")
    for i, s in enumerate(weight_sents, 1):
        print(f"  {i}. {s}")
    
    print("\n光线语境句子:")
    for i, s in enumerate(illumination_sents, 1):
        print(f"  {i}. {s}")
    
    print("\n【相似度分析】")
    
    weight_sims = []
    print("\n1. 轻的语境内相似度:")
    for i in range(len(weight_embs)):
        for j in range(i+1, len(weight_embs)):
            sim = cosine_sim(weight_embs[i], weight_embs[j])
            weight_sims.append(sim)
            print(f"   句{i+1} vs 句{j+1}: {sim:.4f}")
    
    illumination_sims = []
    print("\n2. 光线语境内相似度:")
    for i in range(len(illumination_embs)):
        for j in range(i+1, len(illumination_embs)):
            sim = cosine_sim(illumination_embs[i], illumination_embs[j])
            illumination_sims.append(sim)
            print(f"   句{i+1} vs 句{j+1}: {sim:.4f}")
    
    cross_light_sims = []
    print("\n3. 跨语境相似度 (轻的 vs 光线):")
    for i, we in enumerate(weight_embs):
        for j, ie in enumerate(illumination_embs):
            sim = cosine_sim(we, ie)
            cross_light_sims.append(sim)
            print(f"   轻的{i+1} vs 光线{j+1}: {sim:.4f}")
    
    avg_weight = np.mean(weight_sims) if weight_sims else 0
    avg_illumination = np.mean(illumination_sims) if illumination_sims else 0
    avg_cross_light = np.mean(cross_light_sims) if cross_light_sims else 0
    within_light_avg = (avg_weight + avg_illumination) / 2
    
    print(f"\n【统计结果】")
    print(f"  轻的语境内平均:  {avg_weight:.4f}")
    print(f"  光线语境内平均:  {avg_illumination:.4f}")
    print(f"  跨语境平均:      {avg_cross_light:.4f}")
    print(f"  同语境平均:      {within_light_avg:.4f}")
    
    light_distinction = within_light_avg - avg_cross_light
    print(f"  语境区分度:      {light_distinction:.4f}")
    
    if light_distinction > 0.05:
        print(f"  ✓ 优秀! 成功区分不同语境")
    elif light_distinction > 0:
        print(f"  ✓ 良好! 有一定区分能力")
    else:
        print(f"  △ 区分度较低，但ELMo仍提供动态表示")
    
    print("\n" + "=" * 70)


def compare_with_static(model, vocab):
    """对比ELMo与静态嵌入"""
    
    print("\n" + "=" * 70)
    print("ELMo vs 静态词嵌入 (Word2Vec) 对比")
    print("=" * 70)
    
    model.eval()
    with torch.no_grad():
        bank_idx = torch.tensor([vocab.word2idx.get('bank', vocab.word2idx['<UNK>'])])
        static_bank = model.embedding(bank_idx).cpu().numpy()[0]
        
        light_idx = torch.tensor([vocab.word2idx.get('light', vocab.word2idx['<UNK>'])])
        static_light = model.embedding(light_idx).cpu().numpy()[0]
    
    # 测试句子
    s1 = "river bank was covered with green grass"
    s2 = "i visit bank to deposit money"
    s3 = "suitcase is light and easy carry"
    s4 = "sun provides natural light daytime"
    
    e1 = get_embedding(model, s1, "bank", vocab)
    e2 = get_embedding(model, s2, "bank", vocab)
    e3 = get_embedding(model, s3, "light", vocab)
    e4 = get_embedding(model, s4, "light", vocab)
    
    print("\n【静态词嵌入的问题】")
    print("静态嵌入为每个词分配唯一向量，不考虑上下文:")
    print(f"  'bank' 静态向量: {static_bank[:5].round(3)}... (维度: {static_bank.shape})")
    print(f"  'light' 静态向量: {static_light[:5].round(3)}... (维度: {static_light.shape})")
    print("\n问题: 'bank'无论表示'河岸'还是'银行'，都使用相同向量!")
    
    print("\n【ELMo动态嵌入的优势】")
    print("ELMo根据上下文生成不同向量:")
    if e1 is not None:
        print(f"  'bank'在'河岸'语境: {e1[:5].round(3)}... (维度: {e1.shape})")
    if e2 is not None:
        print(f"  'bank'在'银行'语境: {e2[:5].round(3)}... (维度: {e2.shape})")
    if e3 is not None:
        print(f"  'light'在'轻的'语境: {e3[:5].round(3)}... (维度: {e3.shape})")
    if e4 is not None:
        print(f"  'light'在'光线'语境: {e4[:5].round(3)}... (维度: {e4.shape})")
    
    print("\n【关键对比】")
    if e1 is not None and e2 is not None:
        sim_bank = cosine_sim(e1, e2)
        print(f"  'bank'不同语境ELMo相似度: {sim_bank:.4f} (越低=区分越好)")
    if e3 is not None and e4 is not None:
        sim_light = cosine_sim(e3, e4)
        print(f"  'light'不同语境ELMo相似度: {sim_light:.4f} (越低=区分越好)")
    
    print("\n【结论】")
    print("✓ ELMo通过双向LSTM捕捉上下文信息")
    print("✓ 同一词在不同语境下获得不同向量表示")
    print("✓ 解决了Word2Vec/GloVe等静态嵌入的一词多义问题")
    print("=" * 70)


# ==================== 主函数 ====================

def main():
    print("=" * 70)
    print("Mini-ELMo: 上下文感知词嵌入演示")
    print("=" * 70)
    
    # 1. 数据
    print("\n[1] 生成语料库...")
    corpus = generate_corpus()
    print(f"  语料库大小: {len(corpus)} 条")
    
    # 2. 词表
    print("\n[2] 构建词表...")
    vocab = Vocabulary(corpus)
    
    # 3. 准备数据
    print("\n[3] 准备训练数据...")
    train_data = prepare_data(corpus, vocab)
    print(f"  训练样本: {len(train_data)}")
    
    # 4. 模型
    print("\n[4] 初始化模型...")
    model = MiniELMo(vocab.vocab_size, embed_dim=64, hidden_dim=64, num_layers=2)
    params = sum(p.numel() for p in model.parameters())
    print(f"  参数量: {params:,}")
    
    # 5. 训练
    print("\n[5] 训练模型...")
    model = train(model, train_data, vocab, epochs=40, batch_size=16)
    
    # 6. 评估
    print("\n[6] 评估多义词区分能力...")
    evaluate(model, vocab)
    
    # 7. 对比
    print("\n[7] 对比静态嵌入...")
    compare_with_static(model, vocab)
    
    # 8. 保存
    torch.save({
        'model_state_dict': model.state_dict(),
        'vocab_word2idx': vocab.word2idx,
        'vocab_idx2word': vocab.idx2word,
    }, 'mini_elmo_final.pt')
    print("\n[8] 模型已保存: mini_elmo_final.pt")
    
    print("\n" + "=" * 70)
    print("演示完成!")
    print("=" * 70)


if __name__ == "__main__":
    main()
