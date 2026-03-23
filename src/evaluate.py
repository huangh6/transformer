from nltk import corpus
from nltk.translate.bleu_score import corpus_bleu
from safetensors import torch
import torch
from src import config
from src.dataset import get_dataloader
from src.model import TranslationModel
from src.predict import predict_batch
from src.tokenizer import ChineseTokenizer,EnglishTokenizer


def evaluate(model, test_dataloader, en_tokenizer,device):
    predictions = []  #要求：[[*,*,*,*,*],[*,*,*,*],[*,*,*]]
    references= []  #要求：[[[*,*,*,*,*]],[[*,*,*,*]],[[*,*,*]]]
    for inputs, targets in test_dataloader:
        inputs = inputs.to(device)
        #inputs.shape:[batch_size,seq_len]

        targets = targets.tolist()
        #targets.shape:[[sos,*,*,*,*,*,pad,eos],[sos,*,*,*,*,eos],[sos,*,*,*,pad,pad,eos]]


        batch_result = predict_batch(model, inputs, en_tokenizer, device)
        #batch_result.shape:[[*,*,*,*,*],[*,*,*,*],[*,*,*]]

        predictions.extend(batch_result)
        references.extend([[target[1:target.index(en_tokenizer.eos_token_index)]] for target in targets])

    return corpus_bleu(references,predictions)

def run_evaluate():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    zh_tokenizer=ChineseTokenizer.from_vocab(config.MODELS_DIR/'zh_vocab.txt')
    en_tokenizer=EnglishTokenizer.from_vocab(config.MODELS_DIR/'en_vocab.txt')
    print('词表加载成功')

    model=TranslationModel(zh_tokenizer.vocab_size,
                             en_tokenizer.vocab_size,
                             zh_tokenizer.pad_token_index,
                             en_tokenizer.pad_token_index).to(device)
    model.load_state_dict(torch.load(config.MODELS_DIR/'best.pth'))
    print("模型加载成功")

    test_dataloader=get_dataloader(train=False)

    bleu=evaluate(model,test_dataloader,en_tokenizer,device)
    print(f"评估结果:{bleu}")

if __name__ == '__main__':
    run_evaluate()