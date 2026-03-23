import time
import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import config

from dataset import get_dataloader
from src.model import TranslationModel
from src.tokenizer import ChineseTokenizer,EnglishTokenizer


def train_one_epoch(model, dataloader, loss_fn, optimizer, device):
    """
       训练一个轮次
       :param model: 模型
       :param dataloader:数据集
       :param loss_fn: 损失函数
       :param optimizer: 优化器
       :param device: 设备
       :return: 当前epoch的平均loss
       """
    model.train()
    total_loss = 0
    for inputs,targets in tqdm(dataloader, desc="训练"):
        encoder_inputs, targets = inputs.to(device), targets.to(device)
        #inputs.shape:[batch_size,src_seq_len]   targets.shape:[batch_size,tgt_seq_len]
        decoder_inputs=targets[:,0:-1]   #decoder_inputs:[batch_size,seq_len]
        decoder_targets=targets[:,1:]    #decoder_targets[batch_size,seq_len]
        #前向传播
        src_pad_mask=(encoder_inputs==model.zh_embedding.padding_idx)
        tgt_mask=model.transformer.generate_square_subsequent_mask(decoder_inputs.shape[1])
        decoder_outputs=model(encoder_inputs, decoder_inputs,src_pad_mask,tgt_mask)
        #decoder_outputs:[batch_size,seq_len,en_vocab_size]

        #改变形状成为（N，C）（N）才可以进行损失函数
        loss=loss_fn(decoder_outputs.reshape(-1,decoder_outputs.shape[-1]),decoder_targets.reshape(-1))

        #反向传播
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        total_loss+=loss.item()

    return total_loss/len(dataloader)

def train():
    #确定设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    #加载数据集
    dataloader=get_dataloader()
    #加载词表和模型
    zh_tokenizer =ChineseTokenizer.from_vocab(config.MODELS_DIR/'zh_vocab.txt')
    en_tokenizer=EnglishTokenizer.from_vocab(config.MODELS_DIR/'en_vocab.txt')
    model=TranslationModel(zh_tokenizer.vocab_size,
                             en_tokenizer.vocab_size,
                             zh_tokenizer.pad_token_index,
                             en_tokenizer.pad_token_index).to(device)
    #确定损失函数
    loss_fn=torch.nn.CrossEntropyLoss(ignore_index=en_tokenizer.pad_token_index)
    #优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    #创建tensorboard writer
    writer = SummaryWriter(log_dir=config.LOGS_DIR / time.strftime("%Y-%m-%d_%H-%M-%S"))
    # 8.开始训练
    best_loss = float('inf')
    for epoch in range(1, 1 + config.EPOCHS):
        print("=" * 10, f'Epoch:{epoch}', "=" * 10)
        # 训练一个epoch的逻辑
        loss = train_one_epoch(model, dataloader, loss_fn, optimizer, device)
        print(f"loss:{loss:.4f}")
        # 记录训练结果
        writer.add_scalar('loss', loss, epoch)
        # 保存模型
        if loss < best_loss:
            best_loss = loss
            torch.save(model.state_dict(), config.MODELS_DIR / 'best.pth')
            print("模型保存成功")
    writer.close()


if __name__ == '__main__':
    train()