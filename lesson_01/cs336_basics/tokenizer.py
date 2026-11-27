from collections import defaultdict
from dataclasses import dataclass
import re
import regex

GPT2_TOKENIZER_REGEX = \
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

class ByteTokenizer:
    def encode(self, string):
        string_bytes = string.encode("utf-8")
        indices = list(map(int, string_bytes))
        return indices

    def decode(self, indices):
        string_bytes = bytes(indices)
        string = string_bytes.decode("utf-8")
        return string

#从左到右扫描 ID 序列，把不重叠的相邻 pair 替换成 new_index，返回新列表
def merge(indices, pair, new_index):
    new_indices = []
    i = 0
    while i < len(indices):
        if i + 1 < len(indices) and indices[i] == pair[0] and indices[i + 1] == pair[1]:
            new_indices.append(new_index)
            i += 2
        else:
            new_indices.append(indices[i])
            i += 1
    return new_indices

#每轮按片段频次统计相邻对，选出本轮要合并的一对，更新序列和词表
def train_bpe(input_path, vocab_size, special_tokens):
    merges: dict[tuple[int, int], int] = {}
    vocab: dict[int, bytes] = {x: bytes([x]) for x in range(256)}
    num_merges = vocab_size - 256 - len(special_tokens)

    with open(input_path, encoding="utf-8") as f:
        string = f.read()

    #切割语料，统计重复片段
    special_tokens_escape = []
    for special_token in special_tokens:
        special_tokens_escape.append(re.escape(special_token))
    special_tokens_escape = "|".join(special_tokens_escape) #这里做正则化处理，防止后面的分割函数把|当成分割符号

    #按特殊token分割
    if not special_tokens == []:
        string_split = re.split(special_tokens_escape, string)
    else:
        string_split = [string]

    #按预分词的规则再分割一次
    new_string_split = []
    for string in string_split:
        new_string_split.extend(regex.findall(GPT2_TOKENIZER_REGEX, string))
    string_split = new_string_split

    #每轮按片段频次统计相邻对
    indices_dict = defaultdict(int) #记录当前每种片段有几份
    for string in string_split:
        indices = list(map(int, string.encode("utf-8")))
        indices_dict[tuple(indices)] += 1

    for i in range(num_merges):
        count = defaultdict(int) #记录相邻对出现次数
        for indices in indices_dict:
            for index1, index2 in zip(indices, indices[1:]):
                count[(index1, index2)] += indices_dict[(indices)]
        if count == {}:
            break
        def relu(index):
            count_num = count[index]
            index1, index2 = index
            vocab_num1, vocab_num2 = vocab[index1], vocab[index2]
            return count_num, vocab_num1, vocab_num2

        pair = max(count, key=relu)
        index1, index2 = pair
        new_index = 256 + i
        for old_indices in list(indices_dict.keys()):
            skip_rest = True
            #先遍历一遍，检查一下目标对是否存在，不存在就下一轮循环，不执行后面的操作
            for indice1, indice2 in zip(old_indices, old_indices[1:]):
                if pair == (indice1, indice2):
                    skip_rest = False
                    break
            if skip_rest:
                continue
            value = indices_dict.pop(old_indices)
            new_indices = tuple(merge(list(old_indices), pair, new_index))
            indices_dict[new_indices] = value
        merges[pair] = new_index
        vocab[new_index] = vocab[index1] + vocab[index2]

    for special_token in special_tokens:
        vocab[len(vocab)] = special_token.encode("utf-8")

    merges_list = []
    for index in merges:
        index1, index2 = index
        vocab1, vocab2 = vocab[index1], vocab[index2]
        merges_list.append((vocab1, vocab2))

    return vocab, merges_list

@dataclass(frozen=True)
class BPETokenizerParams:
    vocab: dict[int, bytes]
    merges: list[tuple[bytes, bytes]]

class BPETokenizer:
    #按训练顺序把字节对转成 ID 对；合并后的 ID 通过拼接两段字节后查词表得到
    def __init__(self, params: BPETokenizerParams, special_tokens):
        self.params = params
        self.special_tokens = [] if special_tokens is None else special_tokens
        self.bytes_to_id = {v:k for k, v in params.vocab.items()}
        self.merges_ids = {}
        for byte_pair in params.merges:
            byte1, byte2 = byte_pair
            id1, id2 = self.bytes_to_id[byte1], self.bytes_to_id[byte2]
            self.merges_ids[id1, id2] = self.bytes_to_id[byte1+byte2]

    #按训练时记录的顺序应用规则，每次用 merge 返回的新序列继续处理
    def encode(self, string):
        #从长到短排序，防止短的先被读取
        special_tokens_sorted = sorted(self.special_tokens, key=lambda x: len(x), reverse=True)
        special_tokens_escape = []
        for special_token in special_tokens_sorted:
            special_tokens_escape.append(re.escape(special_token))

        if not self.special_tokens == []:
            pattern = "("+"|".join(special_tokens_escape)+")" #保存分割字符串
            string_split = re.split(pattern, string)
        else:
            string_split = [string]

        indices_list = []
        special_tokens_set = set(self.special_tokens)
        #先判断每一块是不是特殊token，再分类执行编码
        for string in string_split:
            if string in special_tokens_set:
                string_bytes = string.encode("utf-8")
                indices_list.append(self.bytes_to_id[string_bytes])
            else:
                string_pieces = regex.findall(GPT2_TOKENIZER_REGEX, string)
                for string_piece in string_pieces:
                    indices = []
                    indice_list = list(map(int, string_piece.encode("utf-8")))
                    for indice in indice_list:
                        indices.append(self.bytes_to_id[bytes([indice])])
                    for pair, new_index in self.merges_ids.items():
                        indices = merge(indices, pair, new_index)
                    indices_list.extend(indices)

        return indices_list

    def encode_iterable(self, iterable):
        for string in iterable:
            indices_list = self.encode(string)
            yield from indices_list

    def decode(self, indices):
        byte_list = list(map(self.params.vocab.get, indices))
        string = b"".join((byte_list)).decode("utf-8")
        return string
