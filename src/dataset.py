import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader
import config

#1.定义DataSet
class TranslationDataset(Dataset):
    def __init__(self,path):
        self.data=pd.read_json(path,lines=True,orient='records').to_dict(orient='records')
    #data.shape:{"zh": [1, 23, 45, 6], "en": [10, 25, 36, 8]}
    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        input_tensor=torch.tensor(self.data[index]['zh'],dtype=torch.long)
        target_tensor=torch.tensor(self.data[index]['en'],dtype=torch.long)
        return input_tensor, target_tensor  # 返回一个二元组



def collate_fn(batch):
    # batch = [(input1, target1),
            #  (input2, target2), ...]
        """
        处理变长序列的批次组合
        batch: 一个列表，每个元素是 (input_tensor, target_tensor) 元组
        """
        # 分离输入和目标序列
        inputs = [item[0] for item in batch]
        targets = [item[1] for item in batch]

        # 填充序列到批次中的最大长度
        # padding_value=0 表示用0填充（通常对应<pad>标记）
        input_tensor = pad_sequence(inputs, batch_first=True, padding_value=0)
        target_tensor = pad_sequence(targets, batch_first=True, padding_value=0)

        return input_tensor, target_tensor


#2.提供一个获取dataloader的方法
def get_dataloader(train=True):
    if train:
        dataset=TranslationDataset(config.PROCESSED_DATA_DIR/'train.jsonl')
    else:
        dataset=TranslationDataset(config.PROCESSED_DATA_DIR/'test.jsonl')
    return DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=True,collate_fn=collate_fn)

if __name__=='__main__':
    train_dataloader=get_dataloader()
    test_dataloader=get_dataloader(train=False)
    print(len(train_dataloader))
    print(len(test_dataloader))

    for input_tensor, target_tensor in train_dataloader:
        print(input_tensor.shape)   #[batch_size,seq_len]
        print(target_tensor.shape)  #[batch_size,seq_len]
        break