import torch
import torch.nn as nn
from transformers import BertTokenizer, BertModel
 
RELATIONS = ['TREATS', 'CAUSES', 'INHIBITS', 'ASSOCIATED_WITH', 'PART_OF', 'NONE']
 
class BioRelExtractor(nn.Module):
    def __init__(self, n_relations=len(RELATIONS), hidden=768):
        super().__init__()
  self.bert = BertModel.from_pretrained('bert-base-uncased')
        # Entity-aware representation
        self.entity_proj = nn.Linear(hidden*3, hidden)
        self.classifier = nn.Sequential(
            nn.Linear(hidden, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, n_relations))
 
    def forward(self, input_ids, attention_mask, e1_pos, e2_pos):
        outputs = self.bert(input_ids, attention_mask=attention_mask)
        seq = outputs.last_hidden_state  # (B, L, H)
        cls = outputs.pooler_output      # (B, H)
        # Entity span representations
        B = seq.size(0)
        e1_repr = seq[torch.arange(B), e1_pos]
        e2_repr = seq[torch.arange(B), e2_pos]
        combined = torch.cat([cls, e1_repr, e2_repr], dim=-1)
        return self.classifier(self.entity_proj(combined))
 
def mark_entities(text, e1, e2):
    return text.replace(e1, f"[E1] {e1} [/E1]").replace(e2, f"[E2] {e2} [/E2]")
 
examples = [
    ("Metformin treats type 2 diabetes mellitus.", "Metformin", "diabetes", "TREATS"),
    ("Smoking causes lung cancer.", "Smoking", "lung cancer", "CAUSES"),
    ("Aspirin inhibits COX-2 enzyme.", "Aspirin", "COX-2", "INHIBITS"),
]
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BioRelExtractor()
for text, e1, e2, rel in examples:
    marked = mark_entities(text, e1, e2)
    enc = tokenizer(marked, return_tensors='pt', truncation=True,
                    padding='max_length', max_length=64)
    e1_pos = min(3, enc['input_ids'].shape[1]-1)
    e2_pos = min(7, enc['input_ids'].shape[1]-1)
    with torch.no_grad():
        out = model(enc['input_ids'], enc['attention_mask'],
                    torch.tensor([e1_pos]), torch.tensor([e2_pos]))
    pred = RELATIONS[out.argmax(-1).item()]
    print(f"True: {rel:20s} Pred: {pred}  |  {text[:45]}")
