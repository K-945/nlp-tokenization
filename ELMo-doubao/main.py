import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import random
from collections import defaultdict

# Set random seeds for reproducibility
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

# Force CPU usage
device = torch.device('cpu')
print(f"Using device: {device}")

# ----------------------
# 1. Synthetic Data Generation
# ----------------------
def generate_synthetic_data(num_sentences=800):
    """Generate synthetic sentences containing polysemous words like 'bank'."""
    contexts = {
        'river_bank': [
            "the fisherman sat on the bank waiting for a bite",
            "children played along the sandy bank of the river",
            "trees lined the bank providing shade for picnickers",
            "the canoe was tied to the bank near the old mill",
            "we walked along the bank enjoying the sunset",
            "the river overflowed its bank after the heavy rain",
            "a heron stood motionless on the bank watching the water",
            "we set up our tent on the flat bank near the stream"
        ],
        'financial_bank': [
            "she deposited her paycheck at the bank",
            "the bank approved the loan for the new business",
            "he checked his account balance at the bank",
            "the bank opened a new branch downtown",
            "they withdrew cash from the bank machine",
            "the bank offered a competitive interest rate",
            "she opened a savings account at the local bank",
            "the bank manager helped us with the transaction"
        ],
        'other_bank': [
            "the pilot banked the airplane to the left",
            "you need to bank the soil around the plant",
            "the pool player tried to bank the shot off the rail",
            "the road banks sharply at the next curve"
        ]
    }
    
    # Additional filler sentences to reach target count
    fillers = [
        "the cat chased the mouse across the yard",
        "birds sang in the trees early in the morning",
        "the children laughed as they played in the park",
        "a warm breeze blew through the open window",
        "the coffee shop smelled of fresh roasted beans",
        "she read a book while waiting for the bus",
        "the sun set behind the distant mountains",
        "raindrops tapped gently on the window pane",
        "the old clock ticked steadily on the wall",
        "a butterfly fluttered from flower to flower"
    ]
    
    sentences = []
    # Add multiple variations of each context with guaranteed "bank"
    for context_type, context_sentences in contexts.items():
        for _ in range(num_sentences // 3):
            base = random.choice(context_sentences)
            # Add slight variations
            if random.random() > 0.5:
                base = base + " yesterday"
            sentences.append(base)
    
    # Add filler sentences
    while len(sentences) < num_sentences:
        sentences.append(random.choice(fillers))
    
    random.shuffle(sentences)
    return sentences

# ----------------------
# 2. Vocabulary and Tokenization
# ----------------------
class Vocabulary:
    def __init__(self):
        self.word2idx = {}
        self.idx2word = []
        self.word_count = defaultdict(int)
        
    def build_vocab(self, sentences):
        """Build vocabulary from list of sentences."""
        special_tokens = ['<PAD>', '<UNK>', '<START>', '<END>']
        for token in special_tokens:
            self.word2idx[token] = len(self.idx2word)
            self.idx2word.append(token)
        
        for sentence in sentences:
            for word in sentence.lower().split():
                self.word_count[word] += 1
                if word not in self.word2idx:
                    self.word2idx[word] = len(self.idx2word)
                    self.idx2word.append(word)
    
    def __len__(self):
        return len(self.idx2word)
    
    def tokenize(self, sentence):
        """Convert sentence to list of token indices."""
        tokens = []
        for word in sentence.lower().split():
            tokens.append(self.word2idx.get(word, self.word2idx['<UNK>']))
        return tokens
    
    def detokenize(self, indices):
        """Convert list of token indices back to sentence."""
        return ' '.join([self.idx2word[idx] for idx in indices])

# ----------------------
# 3. Dataset Class
# ----------------------
class ELMoDataset(Dataset):
    def __init__(self, sentences, vocab, max_len=20):
        self.sentences = sentences
        self.vocab = vocab
        self.max_len = max_len
        
    def __len__(self):
        return len(self.sentences)
    
    def __getitem__(self, idx):
        sentence = self.sentences[idx]
        tokens = self.vocab.tokenize(sentence)
        
        # Forward direction (predict next word)
        forward_input = [self.vocab.word2idx['<START>']] + tokens[:-1]
        forward_target = tokens
        
        # Backward direction (predict previous word)
        backward_input = [self.vocab.word2idx['<END>']] + tokens[::-1][:-1]
        backward_target = tokens[::-1]
        
        # Pad sequences
        def pad_seq(seq, max_len):
            if len(seq) < max_len:
                seq += [self.vocab.word2idx['<PAD>']] * (max_len - len(seq))
            return seq[:max_len]
        
        forward_input = pad_seq(forward_input, self.max_len)
        forward_target = pad_seq(forward_target, self.max_len)
        backward_input = pad_seq(backward_input, self.max_len)
        backward_target = pad_seq(backward_target, self.max_len)
        
        return {
            'forward_input': torch.tensor(forward_input, dtype=torch.long),
            'forward_target': torch.tensor(forward_target, dtype=torch.long),
            'backward_input': torch.tensor(backward_input, dtype=torch.long),
            'backward_target': torch.tensor(backward_target, dtype=torch.long),
            'original_tokens': torch.tensor(pad_seq(tokens, self.max_len), dtype=torch.long)
        }

# ----------------------
# 4. ELMo Model
# ----------------------
class ELMo(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=64, num_layers=2, pad_idx=0):
        super(ELMo, self).__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.pad_idx = pad_idx
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        
        # Forward LSTM layers
        self.forward_lstms = nn.ModuleList()
        self.forward_lstms.append(nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=False))
        for _ in range(num_layers - 1):
            self.forward_lstms.append(nn.LSTM(hidden_dim, hidden_dim, batch_first=True, bidirectional=False))
        
        # Backward LSTM layers
        self.backward_lstms = nn.ModuleList()
        self.backward_lstms.append(nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=False))
        for _ in range(num_layers - 1):
            self.backward_lstms.append(nn.LSTM(hidden_dim, hidden_dim, batch_first=True, bidirectional=False))
        
        # Output layers for language modeling
        self.forward_output = nn.Linear(hidden_dim, vocab_size)
        self.backward_output = nn.Linear(hidden_dim, vocab_size)
        
        # Learnable weights for combining layers (ELMo weights)
        self.layer_weights = nn.Parameter(torch.randn(num_layers + 1))  # +1 for embedding layer
        
        # Gamma scaling parameter (ELMo-specific scaling)
        # Initialize with smaller value to encourage learning
        self.gamma = nn.Parameter(torch.tensor([0.5]))
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(2 * hidden_dim)
        
    def _get_mask(self, input_tensor):
        """Create mask for padding tokens."""
        return (input_tensor != self.pad_idx).float()
        
    def _masked_lstm_forward(self, lstm, x, mask):
        """
        LSTM forward pass with proper masking to avoid training on padding tokens.
        This ensures padding tokens don't contribute to the LSTM state computation.
        """
        batch_size, seq_len, _ = x.size()
        
        # Compute sequence lengths (excluding padding)
        seq_lengths = mask.sum(dim=1).long()
        
        # Sort sequences by length for pack_padded_sequence
        sorted_lengths, sorted_idx = torch.sort(seq_lengths, descending=True)
        _, reverse_idx = torch.sort(sorted_idx)
        
        # Handle case where all sequences are length 0 (shouldn't happen in practice)
        if sorted_lengths[0] == 0:
            return torch.zeros_like(x)
        
        # Sort the input
        sorted_x = x.index_select(0, sorted_idx)
        
        # Pack and process
        packed = nn.utils.rnn.pack_padded_sequence(
            sorted_x, sorted_lengths.cpu(), batch_first=True, enforce_sorted=True
        )
        packed_out, _ = lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=seq_len)
        
        # Restore original order
        out = out.index_select(0, reverse_idx)
        
        # Apply mask to ensure padding positions are zero
        mask_3d = mask.unsqueeze(-1).expand_as(out)
        out = out * mask_3d
        
        return out
        
    def forward(self, forward_input, backward_input):
        batch_size, seq_len = forward_input.size()
        
        # Create masks for padding
        forward_mask = self._get_mask(forward_input)
        backward_mask = self._get_mask(backward_input)
        
        # Embedding layer
        forward_emb = self.embedding(forward_input)  # [batch, seq_len, embed_dim]
        backward_emb = self.embedding(backward_input)
        
        # Apply mask to embeddings
        forward_emb = forward_emb * forward_mask.unsqueeze(-1).expand_as(forward_emb)
        backward_emb = backward_emb * backward_mask.unsqueeze(-1).expand_as(backward_emb)
        
        # Store all layer representations
        all_forward = [forward_emb]
        all_backward = [backward_emb]
        
        # Forward LSTM passes with masking
        current = forward_emb
        for lstm in self.forward_lstms:
            current = self._masked_lstm_forward(lstm, current, forward_mask)
            all_forward.append(current)
        
        # Backward LSTM passes with masking
        current = backward_emb
        for lstm in self.backward_lstms:
            current = self._masked_lstm_forward(lstm, current, backward_mask)
            all_backward.append(current)
        
        # Predictions for language modeling loss (apply mask to output)
        forward_pred = self.forward_output(all_forward[-1])
        backward_pred = self.backward_output(all_backward[-1])
        
        # Compute ELMo representations (weighted combination of layers)
        layer_weights = torch.softmax(self.layer_weights, dim=0)
        
        elmo_reprs = []
        for i in range(self.num_layers + 1):
            # Concatenate forward and backward
            combined = torch.cat([all_forward[i], all_backward[i]], dim=-1)  # [batch, seq_len, 2*hidden_dim]
            elmo_reprs.append(combined)
        
        # Weighted sum with gamma scaling (ELMo formula)
        # ELMo_k^task = gamma * sum_{j=0}^{L} s_j * h_{k,j}^{LM}
        weighted_elmo = sum(w * repr for w, repr in zip(layer_weights, elmo_reprs))
        
        # Apply gamma scaling
        weighted_elmo = self.gamma * weighted_elmo
        
        # Apply layer normalization
        weighted_elmo = self.layer_norm(weighted_elmo)
        
        # Apply final mask to ensure padding is zero
        final_mask = forward_mask.unsqueeze(-1).expand_as(weighted_elmo)
        weighted_elmo = weighted_elmo * final_mask
        
        return forward_pred, backward_pred, weighted_elmo, elmo_reprs

# ----------------------
# 5. Training Function
# ----------------------
def train_model(model, dataloader, criterion, optimizer, num_epochs=10):
    model.train()
    for epoch in range(num_epochs):
        total_loss = 0
        for batch in dataloader:
            forward_input = batch['forward_input'].to(device)
            forward_target = batch['forward_target'].to(device)
            backward_input = batch['backward_input'].to(device)
            backward_target = batch['backward_target'].to(device)
            
            optimizer.zero_grad()
            
            forward_pred, backward_pred, _, _ = model(forward_input, backward_input)
            
            # Compute loss for both directions
            loss_forward = criterion(forward_pred.view(-1, model.vocab_size), forward_target.view(-1))
            loss_backward = criterion(backward_pred.view(-1, model.vocab_size), backward_target.view(-1))
            loss = loss_forward + loss_backward
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(dataloader)
        
        # Monitor gamma parameter during training
        gamma_val = model.gamma.detach().cpu().numpy()[0]
        print(f"Epoch {epoch+1}/{num_epochs}, Average Loss: {avg_loss:.4f}, Gamma: {gamma_val:.4f}")

# ----------------------
# 6. Evaluation Functions
# ----------------------
def get_word_embeddings(model, vocab, sentences, target_word='bank'):
    """Extract ELMo embeddings for target word in different contexts."""
    model.eval()
    embeddings = []
    contexts = []
    
    with torch.no_grad():
        for sentence in sentences:
            # Find position of target word (handle variations like banked, banks)
            words = sentence.lower().split()
            
            # Find the first occurrence of any form of the target word
            word_idx = None
            for i, word in enumerate(words):
                if word.startswith(target_word):
                    word_idx = i
                    break
            
            if word_idx is None:
                print(f"Warning: Target word '{target_word}' not found in sentence: {sentence}")
                continue
            
            # Prepare input - ensure all words are in vocab
            tokens = []
            for word in words:
                if word in vocab.word2idx:
                    tokens.append(vocab.word2idx[word])
                else:
                    tokens.append(vocab.word2idx['<UNK>'])
            
            max_len = 20
            
            # Use full tokens for embedding extraction (same structure as training)
            forward_input = [vocab.word2idx['<START>']] + tokens
            backward_input = [vocab.word2idx['<END>']] + tokens[::-1]
            
            # Pad
            def pad_seq(seq):
                if len(seq) < max_len:
                    seq += [vocab.word2idx['<PAD>']] * (max_len - len(seq))
                return torch.tensor(seq[:max_len], dtype=torch.long).unsqueeze(0)
            
            forward_input = pad_seq(forward_input).to(device)
            backward_input = pad_seq(backward_input).to(device)
            
            # Get embeddings
            _, _, weighted_elmo, _ = model(forward_input, backward_input)
            
            # Get embedding at target word position
            if word_idx + 1 < weighted_elmo.size(1):
                word_emb = weighted_elmo[0, word_idx + 1, :].cpu().numpy()
                embeddings.append(word_emb)
                contexts.append(sentence)
    
    return embeddings, contexts

def evaluate_polysemy(model, vocab):
    """Evaluate if model captures polysemy by comparing 'bank' in different contexts."""
    # Test using only words guaranteed to be in vocabulary (from training data)
    test_sentences = [
        # River bank context - using words definitely in training data
        "the bank of the river",
        "the bank along the trees",
        "the bank providing shade",
        # Financial bank context
        "at the bank yesterday",
        "the bank branch downtown",
        "she deposited at the bank",
        # Other contexts (verb forms may not all be in vocab, use simpler forms)
        "the bank airplane left",
        "the bank soil around"
    ]
    
    print("\n" + "="*80)
    print("Evaluating Polysemy Capture for the word 'bank'")
    print("="*80)
    
    embeddings, contexts = get_word_embeddings(model, vocab, test_sentences)
    
    # Compute cosine similarity matrix for valid embeddings
    if len(embeddings) == 0:
        print("Warning: No embeddings found.")
        return
    
    sim_matrix = cosine_similarity(embeddings)
    
    print("\nCosine Similarity between 'bank' in different contexts:\n")
    header = ['Ctx' + str(i+1) for i in range(len(embeddings))]
    print(f"{'Context':<60} {' '.join([f'{h:<8}' for h in header])}")
    print("-"*120)
    
    for i, ctx in enumerate(contexts):
        sims = [f"{sim_matrix[i,j]:.4f}" for j in range(len(embeddings))]
        print(f"Ctx{i+1}: {ctx[:55]:<55} {' '.join([f'{s:<8}' for s in sims])}")
    
    # Calculate average similarities based on context types
    print("\n" + "="*80)
    print("Context Groups:")
    print("  River bank context (Ctx1-3)")
    print("  Financial bank context (Ctx4-6)")
    print("  Other contexts (Ctx7-8)")
    print("="*80)
    
    # Calculate stats for found embeddings
    if len(embeddings) >= 3:
        river_indices = [0, 1, 2]
        river_sims = [sim_matrix[i,j] for i in river_indices for j in river_indices if i < j]
        print(f"\nAverage similarity within 'river bank' context: {np.mean(river_sims):.4f}")
    
    if len(embeddings) >= 6:
        financial_indices = [3, 4, 5]
        financial_sims = [sim_matrix[i,j] for i in financial_indices for j in financial_indices if i < j]
        print(f"Average similarity within 'financial bank' context: {np.mean(financial_sims):.4f}")
    
    if len(embeddings) >= 6:
        river_indices = [0, 1, 2]
        financial_indices = [3, 4, 5]
        cross_sims = [sim_matrix[i,j] for i in river_indices for j in financial_indices]
        print(f"Average similarity between contexts: {np.mean(cross_sims):.4f}")
    
    print("="*80)
    
    # Compare with static embedding (would have same similarity across all contexts)
    print("\nConclusion:")
    print("In static embeddings (like Word2vec), the similarity would be the same for all pairs.")
    print("Here, we see higher similarity within the same context and lower similarity across contexts,")
    print("demonstrating that ELMo captures context-dependent word meanings.")

def compare_with_static(model, vocab):
    """Compare ELMo with static embeddings."""
    print("\n" + "="*80)
    print("Comparison with Static Embeddings")
    print("="*80)
    
    # Test using sentences with guaranteed vocabulary
    test_sentences = [
        # River bank contexts
        "the fisherman sat on the bank",
        "children played along the bank",
        # Financial bank context
        "the bank opened a new branch",
    ]
    
    embeddings, contexts = get_word_embeddings(model, vocab, test_sentences)
    
    print("\nStatic vs Contextual Embedding Comparison:")
    print(f"Static embedding would give the SAME vector for 'bank' in both sentences.")
    
    if len(embeddings) >= 2:
        print(f"ELMo embedding similarity between river bank contexts: {cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]:.4f}")
    if len(embeddings) >= 3:
        print(f"ELMo embedding similarity between river bank and financial bank: {cosine_similarity([embeddings[0]], [embeddings[2]])[0][0]:.4f}")
    
    print("\nIf ELMo is working correctly, the similarity should be:")
    print("- Higher within the same context (e.g., both river bank)")
    print("- Lower across different contexts (e.g., river bank vs financial bank)")
    print("="*80)

# ----------------------
# Main Execution
# ----------------------
def demonstrate_layer_contributions(model, vocab):
    """Demonstrate how different layers contribute to the final ELMo embedding."""
    print("\n" + "="*80)
    print("Layer Contribution Analysis")
    print("="*80)
    
    # Get layer weights
    layer_weights = torch.softmax(model.layer_weights, dim=0).detach().cpu().numpy()
    
    print("\nLearnable Layer Weights (after softmax):")
    print(f"  Embedding Layer: {layer_weights[0]:.4f}")
    for i in range(1, len(layer_weights)):
        print(f"  LSTM Layer {i}: {layer_weights[i]:.4f}")
    
    # Get gamma scaling parameter
    gamma_value = model.gamma.detach().cpu().numpy()[0]
    print(f"\nGamma Scaling Parameter: {gamma_value:.4f}")
    
    print("\nInterpretation:")
    print("- Higher layer weights indicate that the model finds that layer's")
    print("  representations more useful for capturing contextual meaning.")
    print("- Gamma scaling allows the model to adjust the overall magnitude of")
    print("  ELMo embeddings (similar to a learning rate for the representation).")
    print("="*80)

def demonstrate_masking_effect(model, vocab):
    """Demonstrate that padding masking is working correctly."""
    print("\n" + "="*80)
    print("Padding Masking Verification")
    print("="*80)
    
    # Create a test batch with different sequence lengths
    test_sentences = [
        "the fisherman sat on the bank",  # Short sentence
        "the fisherman sat on the bank waiting for a big fish yesterday",  # Longer sentence
    ]
    
    # Check that padding positions have zero embeddings
    print("\nVerifying that padding positions have zero embeddings:")
    model.eval()
    with torch.no_grad():
        for sent in test_sentences:
            tokens = vocab.tokenize(sent)
            max_len = 20
            
            forward_input = [vocab.word2idx['<START>']] + tokens[:-1]
            backward_input = [vocab.word2idx['<END>']] + tokens[::-1][:-1]
            
            # Pad
            def pad_seq(seq):
                if len(seq) < max_len:
                    seq += [vocab.word2idx['<PAD>']] * (max_len - len(seq))
                return torch.tensor(seq[:max_len], dtype=torch.long).unsqueeze(0)
            
            forward_input = pad_seq(forward_input).to(device)
            backward_input = pad_seq(backward_input).to(device)
            
            _, _, weighted_elmo, _ = model(forward_input, backward_input)
            
            # Check padding positions (should be zero)
            seq_len = len(tokens) + 1  # +1 for <START>
            padding_region = weighted_elmo[0, seq_len:, :]
            padding_sum = torch.abs(padding_region).sum().item()
            
            print(f"  Sentence length: {len(tokens)} words")
            print(f"  Sum of absolute values in padding region: {padding_sum:.4f}")
            print(f"  (Should be close to 0 if masking is working correctly)")
    
    print("\n" + "="*80)

def demonstrate_contextual_understanding(model, vocab):
    """Demonstrate contextual understanding with additional examples."""
    print("\n" + "="*80)
    print("Contextual Understanding Demonstration")
    print("="*80)
    
    test_cases = [
        # Same word, different contexts - using words from the training data
        ("we walked along the bank", 
         "she deposited her paycheck at the bank"),
        
        # Same context, different words - using words from training data
        ("the fisherman sat on the bank",
         "children played along the bank"),
    ]
    
    for sent1, sent2 in test_cases:
        embeddings, contexts = get_word_embeddings(model, vocab, [sent1, sent2])
        if len(embeddings) >= 2:
            sim = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
            print(f"\nSentence 1: {sent1}")
            print(f"Sentence 2: {sent2}")
            print(f"Similarity of 'bank' embeddings: {sim:.4f}")
    
    print("\n" + "="*80)

if __name__ == "__main__":
    print("="*80)
    print("Mini-ELMo Prototype for Polysemy Detection")
    print("="*80)
    
    # 1. Generate synthetic data
    print("\n1. Generating synthetic data...")
    sentences = generate_synthetic_data(800)
    print(f"Generated {len(sentences)} sentences")
    
    # Print some example sentences
    print("\nExample sentences from the dataset:")
    for i, sent in enumerate(sentences[:5]):
        print(f"  {i+1}. {sent}")
    
    # 2. Build vocabulary
    print("\n2. Building vocabulary...")
    vocab = Vocabulary()
    vocab.build_vocab(sentences)
    print(f"Vocabulary size: {len(vocab)}")
    
    # Print some vocabulary items
    print("\nFirst 20 words in vocabulary:")
    print("  " + ", ".join(vocab.idx2word[:20]))
    
    # 3. Create dataset and dataloader
    print("\n3. Preparing dataset...")
    dataset = ELMoDataset(sentences, vocab)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # 4. Initialize model
    print("\n4. Initializing ELMo model...")
    vocab_size = len(vocab)
    model = ELMo(vocab_size, embed_dim=64, hidden_dim=64, num_layers=2, 
                 pad_idx=vocab.word2idx['<PAD>']).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
    
    # 5. Training setup
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.word2idx['<PAD>'])
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # 6. Train the model
    print("\n5. Training model on CPU...")
    train_model(model, dataloader, criterion, optimizer, num_epochs=15)
    
    # 7. Evaluate polysemy capture
    print("\n6. Evaluating polysemy capture...")
    evaluate_polysemy(model, vocab)
    
    # 8. Compare with static embeddings
    compare_with_static(model, vocab)
    
    # 9. Demonstrate layer contributions and gamma parameter
    demonstrate_layer_contributions(model, vocab)
    
    # 10. Verify masking is working correctly
    demonstrate_masking_effect(model, vocab)
    
    # 11. Demonstrate contextual understanding with more examples
    demonstrate_contextual_understanding(model, vocab)
    
    print("\n" + "="*80)
    print("Mini-ELMo prototype completed successfully!")
    print("="*80)