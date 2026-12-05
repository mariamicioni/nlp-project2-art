# Model architecture (section "Model" of "Grading criteria HS26": "Model selection, model architecture, classifier"): models 1 and 2 are the same BERT-base network, only the starting weights differ
import torch  # loads the saved weights
from transformers import AutoConfig, AutoModelForMultipleChoice  # config = architecture, model = network with a multiple choice head

from src.data import CHECKPOINT  # "google-bert/bert-base-uncased"


def build_model(pretrained):
    # model 2 (pretrained=True): BERT-base with its pretrained weights; model 1 (pretrained=False): same config, random weights
    if pretrained:  # model 2
        return AutoModelForMultipleChoice.from_pretrained(CHECKPOINT)  # downloads config.json and the weights; the classifier is new and random
    config = AutoConfig.from_pretrained(CHECKPOINT)  # downloads only config.json: layers, hidden size, heads, vocabulary size
    return AutoModelForMultipleChoice.from_config(config)  # builds BertForMultipleChoice from the config, all weights are random


def count_parameters(model):
    # number of trainable parameters of a model or of one of its parts
    return sum(p.numel() for p in model.parameters() if p.requires_grad)  # numel = number of values in one weight tensor


def load_model(checkpoint_path, device):
    # a finetuned model 1 or 2 from the weights file of its best epoch (written by fit() in src/training.py)
    model = build_model(pretrained=False)  # the architecture is the same for both models; these random weights are replaced in the next line
    weights = torch.load(checkpoint_path, map_location=device, weights_only=True)  # state_dict: parameter name -> tensor
    model.load_state_dict(weights)  # copies the saved weights into the network
    return model.to(device).eval()  # on the GPU or CPU, dropout off: ready for predictions
