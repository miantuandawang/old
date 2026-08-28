from header import *
import nltk
from datasets import load_dataset, load_from_disk
sys.path.append('..')
from utils import compute_repetition_ratio, generate_mask
import numpy as np
from nltk.corpus import stopwords


def gen_prev_index(seq):
    word_dict = dict()
    prev_index = []
    prev_index_mask = []
    for idx in range(0, len(seq)):
        w = seq[idx]
        if w in word_dict:
            prev_index.append(word_dict[w])
            prev_index_mask.append(1)
        else:
            prev_index.append(0)
            prev_index_mask.append(0)  
        word_dict[w] = idx          
    return prev_index, prev_index_mask


# 修改后的 gen_ngram_set 函数
def gen_ngram_set(max_ngram_len, seq, stop_token_ids=None): # <--- 增加 stop_token_ids 参数
    ngram_cache_dict = dict()
    for ngram_len in range(2, max_ngram_len+1):
        for idx in range(ngram_len-1, len(seq)):
            ngram = tuple(seq[idx-ngram_len+1:idx+1])
            
            # --- 新增：实词过滤逻辑 ---
            if stop_token_ids is not None:
                # 检查 ngram 中的所有 token 是否都是停用词
                # 如果所有 token 都在 stop_token_ids 里，说明这是纯虚词短语（如 "of the"），跳过不处理
                is_pure_stopword = True
                for token_id in ngram:
                    if token_id not in stop_token_ids:
                        is_pure_stopword = False
                        break
                
                if is_pure_stopword:
                    continue # 跳过纯虚词，不进行 Mask
            # ------------------------

            if ngram in ngram_cache_dict:
                ngram_cache_dict[ngram].append((idx-ngram_len+1, idx+1))
            else:
                ngram_cache_dict[ngram] = [(idx-ngram_len+1, idx+1)]
    return ngram_cache_dict


def gen_ngram_mask(ngram_cache_dict, n_layer, seq_len, rep_dropout_rate, scale_ratio, use_r_drop, rep_loss_scale_percent=0):
    if not isinstance(rep_dropout_rate, list):
        rep_dropout_rate = [rep_dropout_rate] * n_layer
    assert len(rep_dropout_rate) == n_layer
    rep_dropout_rate = np.array(rep_dropout_rate) * scale_ratio
    attn_mask = np.ones((n_layer, seq_len)) # 1 for attend, 0 for mask
    hidden_mask = np.ones((n_layer, seq_len))
    if use_r_drop:
        aux_attn_mask = np.ones((n_layer, seq_len)) # 1 for attend, 0 for mask
        aux_hidden_mask = np.ones((n_layer, seq_len))

    if rep_loss_scale_percent > 0:
        aux_loss_mask = np.ones((seq_len,))

    for _, val in ngram_cache_dict.items():
        if len(val) > 1:
            attn_rand_gate = np.random.uniform(0, 1, size=n_layer) < rep_dropout_rate
            hidden_rand_gate = np.random.uniform(0, 1, size=n_layer) < rep_dropout_rate
            for s, e in val:
                attn_mask[attn_rand_gate, s:e] = 0
                hidden_mask[hidden_rand_gate, s:e] = 0
            if use_r_drop:
                aux_attn_rand_gate = np.random.uniform(0, 1, size=n_layer) < rep_dropout_rate
                aux_hidden_rand_gate = np.random.uniform(0, 1, size=n_layer) < rep_dropout_rate
                for s, e in val:
                    aux_attn_mask[aux_attn_rand_gate, s:e] = 0
                    aux_hidden_mask[aux_hidden_rand_gate, s:e] = 0
            if rep_loss_scale_percent > 0:
                aux_loss_rand_gate = np.random.uniform(0, 1) < rep_loss_scale_percent
                if aux_loss_rand_gate:
                    for s, e in val:
                        aux_loss_mask[s:e] = 0
    ret_dict = dict()
    ret_dict['attn_mask'] = torch.from_numpy(attn_mask).to(torch.long)
    ret_dict['hidden_mask'] = torch.from_numpy(hidden_mask).to(torch.long)
    ret_dict['aux_attn_mask'] = torch.from_numpy(aux_attn_mask).to(torch.long) if use_r_drop else None
    ret_dict['aux_hidden_mask'] = torch.from_numpy(aux_hidden_mask).to(torch.long) if use_r_drop else None
    ret_dict['aux_loss_mask'] = torch.from_numpy(aux_loss_mask).to(torch.long) if rep_loss_scale_percent > 0 else None
    return ret_dict


def load_wikitext_data_split(vocab, data, args, debug=False):
    num = len(data)
    if debug:
        # debug size of the dataset
        num = 1000
    if args['mode'] == 'train':
        texts = [[]]
        for idx in tqdm(range(num)):
            text = data[idx] if isinstance(data[idx], str) else data[idx]['text']
            text = " ".join(text.strip().split())
            if not text.strip() or text.strip().startswith('=') or text.strip().startswith("Ġ="):
                continue
            ids = vocab.encode(" " + text, add_special_tokens=False)
            counter = 0
            while counter < len(ids):
                delta_length = args['max_len'] - len(texts[-1])
                texts[-1].extend(ids[counter:counter+delta_length])
                counter += len(ids[counter:counter+delta_length])
                if len(texts[-1]) == args['max_len']:
                    texts.append([])
        return texts if texts[-1] else texts[:-1]
    else:
        gen_texts, ppl_texts = [], [[]]
        for idx in tqdm(range(num)):
            text = data[idx] if isinstance(data[idx], str) else data[idx]['text']
            text = " ".join(text.strip().split())
            if not text.strip() or text.strip().startswith('=') or text.strip().startswith("Ġ="):
                ids = None
            else:
                ids = vocab.encode(" " + text, add_special_tokens=False)
                gen_texts.append(ids[:args['prefix_len']])
            if ids is None:
                continue
            ids = vocab.encode(" " + text, add_special_tokens=False)
            counter = 0
            while counter < len(ids):
                delta_length = args['ppl_max_len'] - len(ppl_texts[-1])
                ppl_texts[-1].extend(ids[counter:counter+delta_length])
                counter += len(ids[counter:counter+delta_length])
                if len(ppl_texts[-1]) == args['ppl_max_len']:
                    ppl_texts.append([])
        return gen_texts, ppl_texts


class WikitextDataset(Dataset):
    
    def __init__(self, **args):
        self.args = args
        self.vocab = AutoTokenizer.from_pretrained(args['tokenizer'], cache_dir=args['hf_cache_dir'])
        self.vocab.pad_token = self.vocab.eos_token
        if 'on_disk_data_path' in args and args['on_disk_data_path']:
            dataset = load_from_disk(args['on_disk_data_path'])
        else:
            dataset = load_dataset('wikitext', 'wikitext-103-v1', cache_dir=args['hf_cache_dir'])
        if self.args['debug']:
            data = dataset['test']
        else:
            data = dataset[self.args['mode']]
        if self.args['mode'] == 'train':
            self.data = load_wikitext_data_split(self.vocab, data, self.args, debug=args['debug'])
        else:
            gen_set, ppl_set = load_wikitext_data_split(self.vocab, data, self.args)
            if self.args['test_mode'] == 'ppl':
                self.data = ppl_set
            else:
                self.data = gen_set
        print(f'[!] collect {len(self.data)} for {self.args["mode"]} set')
                
    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return torch.LongTensor(self.data[i])

    def collate(self, batch):
        if self.args['mode'] == 'train':
            input_ids = pad_sequence(batch, batch_first=True, padding_value=self.vocab.pad_token_id)
            attention_mask = generate_mask(input_ids, pad_token_idx=self.vocab.pad_token_id)
            return {
                'input_ids': input_ids,
                'attention_mask': attention_mask,
            }
        else:
            input_ids = pad_sequence(batch, batch_first=True, padding_value=self.vocab.pad_token_id)
            return {
                'input_ids': input_ids,
            }


class DynamicRepetitionDropoutWikitextDataset(Dataset):
    """
    Different dropout position for different layer
    """
    
    def __init__(self, **args):
        self.args = args
        self.vocab = AutoTokenizer.from_pretrained(args['tokenizer'], cache_dir=args['hf_cache_dir'])
        self.vocab.pad_token = self.vocab.eos_token

        # --- 新增：预计算 GPT-2 的停用词 ID 集合 ---
        if self.args['mode'] == 'train': # 只需要在训练时初始化
            try:
                stop_words = set(stopwords.words('english'))
            except LookupError:
                nltk.download('stopwords')
                stop_words = set(stopwords.words('english'))
            
            self.stop_token_ids = set()
            print("[!] Initializing Stopword Filter for GPT-2...")
            for word in stop_words:
                # 策略：将停用词及其变体（加空格、首字母大写）编码为 ID
                # 只有当单词被编码为单个 token 时才加入集合（GPT-2 BPE 特性）
                
                # 1. 原词 "the"
                ids = self.vocab.encode(word, add_special_tokens=False)
                if len(ids) == 1: self.stop_token_ids.add(ids[0])
                
                # 2. 前导空格 " the" (GPT-2 常见形式)
                ids_space = self.vocab.encode(" " + word, add_special_tokens=False)
                if len(ids_space) == 1: self.stop_token_ids.add(ids_space[0])
                
                # 3. 首字母大写 "The"
                ids_cap = self.vocab.encode(word.capitalize(), add_special_tokens=False)
                if len(ids_cap) == 1: self.stop_token_ids.add(ids_cap[0])
                
                # 4. 前导空格 + 首字母大写 " The"
                ids_space_cap = self.vocab.encode(" " + word.capitalize(), add_special_tokens=False)
                if len(ids_space_cap) == 1: self.stop_token_ids.add(ids_space_cap[0])
                
            print(f"[!] Stopword IDs count: {len(self.stop_token_ids)}")
        # ---------------------------------------------



        if 'on_disk_data_path' in args and args['on_disk_data_path']:
            dataset = load_from_disk(args['on_disk_data_path'])
        else:
            dataset = load_dataset('wikitext', 'wikitext-103-v1', cache_dir=args['hf_cache_dir'])
        if self.args['debug']:
            data = dataset['test']
        else:
            data = dataset[self.args['mode']]
        if self.args['mode'] == 'train':
            self.scale_ratio = args['rep_dropout_scale_ratio'] if 'rep_dropout_scale_ratio' in args else 1.0
            self.n_layer = args['n_layer']


            base_p = args['rep_dropout_rate']
            custom_rates = [0.0] * self.n_layer
            target_indices1 = [7,8,10]
            for idx in target_indices1:
                if idx < self.n_layer:
                    custom_rates[idx] = 0.6


            custom_rates[9] = 0.8
            custom_rates[11] = 0.65
            custom_rates[6] = 0.65

            self.rep_dropout_rate = custom_rates
            print(f"[!] Optimized Layer-wise Dropout Rates: {self.rep_dropout_rate}")

            
            self.rep_loss_scale_percent = args['rep_dropout_rate'] if 'rep_loss_scale_rate' in args and args['rep_loss_scale_rate'] != 1 else 0
            if 'r_drop_coeff' in args and args['r_drop_coeff'] > 0:
                self.use_r_drop = True
            else:
                self.use_r_drop = False
            self.data = load_wikitext_data_split(self.vocab, data, self.args)
            if 'save_data_to' in args and os.path.exists(args['save_data_to']):
                torch.save(self.data, args['save_data_to'])
        else:
            gen_set, ppl_set = load_wikitext_data_split(self.vocab, data, self.args)
            if self.args['test_mode'] == 'ppl':
                self.data = ppl_set
            else:
                self.data = gen_set
        print(f'[!] collect {len(self.data)} for {self.args["mode"]} set')
 
    def __len__(self):
        return len(self.data)
    
    def set_rep_dropout_rate(self, rep_dropout_rate):
        self.rep_dropout_rate = rep_dropout_rate

    def __getitem__(self, i):
        if self.args['mode'] == 'train':
            ids = self.data[i]
            ngram_len = self.args['ngram_len']

            # --- 修改调用：传入 self.stop_token_ids ---
            ngram_cache_dict = gen_ngram_set(ngram_len, ids, stop_token_ids=self.stop_token_ids)
            # ---------------------------------------

            
            ret_dict = gen_ngram_mask(
                ngram_cache_dict, self.n_layer, len(ids), self.rep_dropout_rate, self.scale_ratio, self.use_r_drop, self.rep_loss_scale_percent)
            attn_mask, hidden_mask, aux_attn_mask, aux_hidden_mask, aux_loss_mask = ret_dict['attn_mask'], ret_dict['hidden_mask'], ret_dict['aux_attn_mask'], ret_dict['aux_hidden_mask'], ret_dict['aux_loss_mask']
            ids = torch.LongTensor(ids)
            ret_list = [ids, attn_mask, hidden_mask]
            if self.use_r_drop:
                ret_list = ret_list + [aux_attn_mask, aux_hidden_mask]
            
            if self.rep_loss_scale_percent > 0:
                ret_list = ret_list + [aux_loss_mask]

            if 'random_mask' in self.args and self.args['random_mask']:
                # mask the tokens with the same number, but not the repetition tokens
                mask_num = (attn_mask == 0).sum(dim=-1)
                random_index = [torch.randperm(attn_mask.shape[1])[:n] for _,n  in zip(range(attn_mask.shape[0]), mask_num)]
                attn_mask = torch.ones_like(attn_mask)
                for idx, ri in enumerate(random_index):
                    attn_mask[idx, ri] = 0
                if not self.use_r_drop:
                    return ids, attn_mask, hidden_mask, torch.ones(len(ids)).to(torch.long)
                else:
                    return ids, attn_mask, hidden_mask, aux_attn_mask, aux_hidden_mask, torch.ones(len(ids)).to(torch.long)
            else:
                if not self.use_r_drop:
                    return ids, attn_mask, hidden_mask, torch.ones(len(ids)).to(torch.long)
                else:
                    return ids, attn_mask, hidden_mask, aux_attn_mask, aux_hidden_mask, torch.ones(len(ids)).to(torch.long)
        else:
            return torch.LongTensor(self.data[i])

    def collate(self, batch):
        if self.args['mode'] == 'train':
            input_ids = pad_sequence([it[0] for it in batch], batch_first=True, padding_value=self.vocab.pad_token_id)
            max_size = input_ids.size(-1)
            attn_mask = torch.stack([F.pad(it[1], (0, max_size-it[1].size(-1)), 'constant', 0) for it in batch]).transpose(0, 1) # [n_layer, batch_size, seq_len]
            hidden_mask = torch.stack([F.pad(it[2], (0, max_size-it[2].size(-1)), 'constant', 0) for it in batch]).transpose(0, 1) # [n_layer, batch_size, seq_len]
            pad_mask = pad_sequence([it[-1] for it in batch], batch_first=True, padding_value=0)
            aux_attn_mask = None
            aux_hidden_mask = None
            aux_loss_mask = None
            if self.use_r_drop:
                aux_attn_mask = torch.stack([F.pad(it[3], (0, max_size-it[1].size(-1)), 'constant', 0) for it in batch]).transpose(0, 1) # [n_layer, batch_size, seq_len]
                aux_hidden_mask = torch.stack([F.pad(it[4], (0, max_size-it[2].size(-1)), 'constant', 0) for it in batch]).transpose(0, 1) # [n_layer, batch_size, seq_len]
            if self.rep_loss_scale_percent > 0:
                aux_loss_mask = pad_sequence([it[-2] for it in batch], batch_first=True, padding_value=0)
            return {
                'input_ids': input_ids,
                'attention_mask': attn_mask,
                'hidden_mask': hidden_mask,
                'aux_attention_mask': aux_attn_mask,
                'aux_hidden_mask': aux_hidden_mask,
                'pad_mask': pad_mask,
                'aux_loss_mask': aux_loss_mask
            }
        else:
            input_ids = pad_sequence(batch, batch_first=True, padding_value=self.vocab.pad_token_id)
            return {
                'input_ids': input_ids,
            }
