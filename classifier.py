
import torch
import torch.nn.functional as F

# change it with respect to the original model
from config import LlamaConfig
from llama import load_pretrained
from tokenizer import Tokenizer

class LlamaZeroShotClassifier(torch.nn.Module):
	def __init__(self, config: LlamaConfig, tokenizer: Tokenizer, label_names: list[str]):
		super(LlamaZeroShotClassifier, self).__init__()
		self.num_labels = config.num_labels
		self.llama = load_pretrained(config.pretrained_model_path)
		# Zero-shot classification does not require updating llama paramters.
		for param in self.llama.parameters():
			param.requires_grad = False
		assert len(label_names) == self.num_labels
		self.tokenizer = tokenizer
		self.label_name_ids = [tokenizer.encode(label, bos=False, eos=False) for label in label_names]


	def forward(self, input_ids):
		# compute the completion probability of each label string
		logits, _ = self.llama(input_ids)
		log_probabilities = F.log_softmax(logits, dim=-1)
		label_probabilities = torch.zeros((log_probabilities.shape[0], self.num_labels), device=log_probabilities.device)
		for i, label_token_ids in enumerate(self.label_name_ids):
			total_log_prob = torch.sum(log_probabilities[:, :, label_token_ids], axis=-1)
			label_probabilities[:, i] = total_log_prob[:, 0]
		return label_probabilities

class LlamaEmbeddingClassifier(torch.nn.Module):
	def __init__(self, config):
		super(LlamaEmbeddingClassifier, self).__init__()
		self.num_labels = config.num_labels
		self.llama = load_pretrained(config.pretrained_model_path)
		# If we use pretrain mode, we freeze Llama parameters.
		for param in self.llama.parameters():
			if config.option == 'pretrain':
				param.requires_grad = False
			elif config.option == 'finetune':
				param.requires_grad = True

		self.dropout = torch.nn.Dropout(config.hidden_dropout_prob)
		self.classifier_head = torch.nn.Linear(self.llama.config.dim, self.num_labels)

	def forward(self, input_ids):
		'''
		1) Find the hidden state after the final token of the input sequence
		2) Apply dropout (self.dropout) to the hidden state at training time to mitigate
		   overfitting.
		2) Pass this through the classifier head (self.classifier_head), which will return
		   logits (unnormalized probabilities) over all classes.
		3) Take the log-softmax of the logits and return log-probabilities over all classes.
		'''
		_, hidden_states = self.llama(input_ids)
		final_hidden = hidden_states[:, -1, :]
		final_hidden = self.dropout(final_hidden)
		logits = self.classifier_head(final_hidden)
		return F.log_softmax(logits, dim=-1)

class LlamaAdvancedClassifier(torch.nn.Module):
	'''
	Finetuning classifier with principled handling of padded batches:
	1) Attention uses a causal mask, matching how Llama was pretrained, so each
	   token only attends to itself and earlier tokens. With right padding this
	   also means real tokens never attend to padding.
	2) The sentence representation is the hidden state at the last real
	   (non-pad) token of each sequence, not at position -1, which for every
	   sequence shorter than the longest in its batch is a pad token.
	'''
	def __init__(self, config):
		super(LlamaAdvancedClassifier, self).__init__()
		self.num_labels = config.num_labels
		self.pad_id = config.pad_id
		self.llama = load_pretrained(config.pretrained_model_path)
		self.llama.set_causal(True)
		for param in self.llama.parameters():
			param.requires_grad = True
		self.dropout = torch.nn.Dropout(config.hidden_dropout_prob)
		self.classifier_head = torch.nn.Linear(self.llama.config.dim, self.num_labels)

	def forward(self, input_ids):
		_, hidden_states = self.llama(input_ids)
		# index of the last non-pad token in each (right-padded) sequence
		lengths = (input_ids != self.pad_id).sum(dim=1)
		last_idx = (lengths - 1).clamp(min=0)
		batch_idx = torch.arange(input_ids.shape[0], device=input_ids.device)
		final_hidden = hidden_states[batch_idx, last_idx, :]
		final_hidden = self.dropout(final_hidden)
		logits = self.classifier_head(final_hidden)
		return F.log_softmax(logits, dim=-1)
