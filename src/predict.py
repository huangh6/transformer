import jieba
import torch
from torch.xpu import device

import config
from model import TranslationModel
from src.tokenizer import ChineseTokenizer,EnglishTokenizer


#预测一批的逻辑
def predict_batch(model,inputs,en_tokenizer, device):
    """

    :param model: 模型
    :param inputs: [batch_size, seq_len]
    :return: [[*,*,*,*,*],[*,*,*],[*,*,*,*]]
    """
    model.eval()
    with torch.no_grad():
        #编码
        src_pad_mask=(inputs==model.zh_embedding.padding_idx)
        memory=model.encode(inputs,src_pad_mask)  # memory.shape:[batch_size,src_seq_len,dim_model]

        #解码
        batch_size=inputs.shape[0]
        #初始隐藏状态
        decoder_input=torch.full([batch_size,1],en_tokenizer.sos_token_index,device=device)  #decoder_input.shape:[batch_size,tgt_seq_len]

        #预测结果缓存
        generated=[]

        #记录每个样本是否已经生成sos
        is_finished=torch.full([batch_size],False,device=device)

        #自回归生成
        for i in range(config.MAX_SEQ_LENGTH):
            #解码
            tgt_mask=model.transformer.generate_square_subsequent_mask(decoder_input.shape[1])
            decoder_output=model.decode(decoder_input,memory,tgt_mask,src_pad_mask)  #decoder_output.shape:[batch_size,tgt_seq_len,en_vocab_size]

            #保存预测结果
            next_token_indexes=torch.argmax(decoder_output[:,-1,:], dim=-1,keepdim=True)  # next_token_indexes.shape:[batch_size,1]
            generated.append(next_token_indexes)

            #更新输入（decoder_input）
            decoder_input=torch.cat([decoder_input,next_token_indexes],dim=-1)

            #判断是否应该结束
            is_finished = is_finished | next_token_indexes.squeeze(1) == en_tokenizer.eos_token_index
            if is_finished.all():
                break

        #处理预测结果
        #整理预测结果的形状
        #generate.shape:[tensor([batch_size,1])]
        generated_tensor=torch.cat(generated,dim=1) #generated_tensor.shape: [batch_size,max_seq_len]
        generated_list=generated_tensor.tolist() #generated_list.shape: [[*,*,*,*,*],[*,*,*,eos的id,*],[*,*,*,*,eos的id]]

        #去掉eos之后的token id
        for index,sentence in enumerate(generated_list):
            if en_tokenizer.eos_token_index in sentence:
                eos_pos=sentence.index(en_tokenizer.eos_token_index)
                generated_list[index]=sentence[:eos_pos]  #generated_list.shape: [[*,*,*,*,*],[*,*,*],[*,*,*,*]]

    return generated_list

def predict(text, model,zh_tokenizer,en_tokenizer, device):
    #4.处理输入
    indexes = zh_tokenizer.encode(text)
    input_tensor=torch.tensor([indexes],dtype=torch.long).to(device)

    #5.预测逻辑
    batch_result=predict_batch(model, input_tensor,en_tokenizer, device)

    return en_tokenizer.decode(batch_result[0])


def  run_predict():
    #准备资源
    # 1.设备
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 2.词表
    zh_tokenizer=ChineseTokenizer.from_vocab(config.MODELS_DIR/"zh_vocab.txt")
    en_tokenizer=EnglishTokenizer.from_vocab(config.MODELS_DIR/"en_vocab.txt")
    print("词表加载成功")

    # 3.模型
    model = TranslationModel(zh_tokenizer.vocab_size,
                               en_tokenizer.vocab_size,
                               zh_tokenizer.pad_token_index,
                               en_tokenizer.pad_token_index).to(device)
    model.load_state_dict(torch.load(config.MODELS_DIR /'best.pth'))
    print("模型加载成功")

    print("欢迎使用中英翻译模型，按q或者quit退出")
    while True:
        user_input=input("中文：")
        if user_input in ["q","quit"]:
            break
        if user_input.strip()=="":
            print("请重新输入")
            continue
        result=predict(user_input, model,zh_tokenizer,en_tokenizer, device)
        print(f'英文：{result}')



if __name__ == '__main__':
    run_predict()