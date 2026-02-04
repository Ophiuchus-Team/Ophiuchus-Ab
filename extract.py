import argparse
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset
from transformers import EsmTokenizer, AutoConfig

from OphiuchusAb.models import ESM2

class AbDataset(Dataset):
    def __init__(self, csv_path):
        super().__init__()

        self.data = pd.read_csv(csv_path)
        self.heavy = self.data["vh_protein_sequence"].tolist()
        self.light = self.data["vl_protein_sequence"].tolist()

    def __len__(self):
        return len(self.heavy)

    def __getitem__(self, index):
        return self.heavy[index], self.light[index]


class CollateFn:
    def __init__(self, tokenizer_path=None):
        if tokenizer_path is None:
            self.alphabet = EsmTokenizer.from_pretrained('facebook/esm2_t33_650M_UR50D')
        else:
            self.alphabet = EsmTokenizer.from_pretrained(tokenizer_path)
        self.chain_lengths = {
            'fv_heavy': 150,
            'fv_light': 128
        }

    def __call__(self, batches):
        heavy_chains, light_chains = zip(*batches)
        chains = [self.convert(heavy_chains, 'fv_heavy'), self.convert(light_chains, 'fv_light')]
        chain_ids = [torch.ones(c.shape, dtype=torch.int32) * i for i, c in enumerate(chains)]
        chains = torch.cat(chains, -1)
        chain_ids = torch.cat(chain_ids, -1)
        return chains, chain_ids

    def convert(self, seq_str_list, chain=None):
        batch_size = len(seq_str_list)
        seq_encoded_list = [
            self.alphabet.encode(seq_str.replace("J", "L"))
            for seq_str in seq_str_list
        ]

        if chain:
            max_len = self.chain_lengths[chain]
        else:
            max_len = max(len(seq_encoded) for seq_encoded in seq_encoded_list)

        tokens = torch.empty((batch_size, max_len), dtype=torch.int64)
        tokens.fill_(self.alphabet.eos_token_id) # <eos> token as padding

        for i, seq_encoded in enumerate(seq_encoded_list):
            seq = torch.tensor(seq_encoded, dtype=torch.int64)
            tokens[i, : len(seq_encoded)] = seq
        return tokens


class OphiuchusAb(nn.Module):
    def __init__(
        self, cfg, checkpoint_path, use_multimer=True, sep_chains=True):
        super().__init__()
        self.cfg = cfg
        self.sep_chains = sep_chains
        self.model = ESM2(
            num_layers=cfg.num_hidden_layers,
            embed_dim=cfg.hidden_size,
            attention_heads=cfg.num_attention_heads,
            token_dropout=cfg.token_dropout,
            use_multimer=use_multimer,
        )
        
        if checkpoint_path is not None:
            self.from_pretrained(checkpoint_path)

    def from_pretrained(self, checkpoint_path):
        pretrained_state_dict = torch.load(
            checkpoint_path, map_location=torch.device("cpu")
        )["state_dict"]

        missing, unexpected = self.model.load_state_dict(
            pretrained_state_dict, strict=False
        )
        print(
            f"Restored from {checkpoint_path} with {len(missing)} missing and {len(unexpected)} unexpected keys"
        )
        if len(missing) > 0:
            print(f"Missing Keys: {missing}")
            print(f"Unexpected Keys: {unexpected}")
        
    def get_one_chain(self, chain_out, mask_expanded, mask):
        masked_chain_out = chain_out * mask_expanded
        sum_masked = masked_chain_out.sum(dim=1)
        mask_counts = mask.sum(dim=1, keepdim=True).float()  # Convert to float for division
        mean_chain_out = sum_masked / mask_counts
        return mean_chain_out
    
    def forward(self, chains, chain_ids):
        mask = (
            (~chains.eq(self.model.cls_idx))
            & (~chains.eq(self.model.eos_idx))
            & (~chains.eq(self.model.padding_idx))
        )
        
        chain_out = self.model(chains, chain_ids, repr_layers=[self.cfg.num_hidden_layers])["representations"][self.cfg.num_hidden_layers]
        
        if self.sep_chains:
            max_chain_id = chain_ids.max().item()
            mean_chain_outs = []
    
            for chain_id in range(max_chain_id + 1):
                chain_mask = (chain_ids == chain_id) & mask
                chain_mask_exp = chain_mask.unsqueeze(-1).expand_as(chain_out)
                mean_chain_out = self.get_one_chain(chain_out, chain_mask_exp, chain_mask)
                mean_chain_outs.append(mean_chain_out)
    
            # Concatenate outputs from each chain along the last dimension
            return torch.cat(mean_chain_outs, dim=-1)
        else:
            mask_expanded = mask.unsqueeze(-1).expand_as(chain_out)
            masked_chain_out = chain_out * mask_expanded
            sum_masked = masked_chain_out.sum(dim=1)
            mask_counts = mask.sum(dim=1, keepdim=True).float()  # Convert to float for division
            mean_chain_out = sum_masked / mask_counts
            return mean_chain_out


@torch.no_grad()
def get_embeddings(model, loader):
    device = next(model.parameters()).device
    model.eval()
    
    embeddings = []
    with torch.no_grad():
        for step, batch in enumerate(loader):
            chains, chain_ids = batch
            chains = chains.to(device)
            chain_ids = chain_ids.to(device)

            embedding = model(chains, chain_ids)
            embeddings.append(embedding.detach().cpu().numpy())

    embeddings = np.concatenate(embeddings)

    return embeddings
    

def main(args):
    dataset_file = "examples/GDPa1_v1.2_20250814.csv"

    cfg = AutoConfig.from_pretrained('facebook/esm2_t33_650M_UR50D')
    model = OphiuchusAb(cfg, args.checkpoint_path, args.use_multimer, args.sep_chains).to("cuda")

    dataset = AbDataset(dataset_file)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=32, collate_fn=CollateFn(), shuffle=False
    )
    embeddings = get_embeddings(model, loader)
    print("Embeddings shape:", embeddings.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract representations")
    parser.add_argument(
        "--checkpoint_path",
        type=str
    )
    parser.add_argument("--use_multimer", action="store_true", default=False)
    parser.add_argument("--sep_chains", action="store_true", default=False)

    args = parser.parse_args()
    main(args)
