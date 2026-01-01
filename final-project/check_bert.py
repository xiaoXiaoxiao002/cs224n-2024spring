from bert import BertModel

bert = BertModel.from_pretrained('bert-base-uncased')
print(bert)