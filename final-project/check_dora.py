from types import SimpleNamespace

from ex.dora import BERTWithDoRA


config = {'hidden_dropout_prob': 0.1,
              'num_labels': 5,
              'hidden_size': 768,
              'data_dir': '.',
              'fine_tune_mode': 'last-linear-layer'}
config = SimpleNamespace(**config)
bert_dora = BERTWithDoRA(config)
print(bert_dora)