import os

import triton_python_backend_utils as pb_utils
import numpy as np
from transformers import MarianMTModel, MarianTokenizer


class TritonPythonModel:
    def initialize(self, args):
        self.cache_path = "/models/translate/hf_cache"  # куда кэшируем

        os.makedirs(self.cache_path, exist_ok=True)

        self.model = MarianMTModel.from_pretrained(
            "Helsinki-NLP/opus-mt-en-ru", cache_dir=self.cache_path
        )
        self.tokenizer = MarianTokenizer.from_pretrained(
            "Helsinki-NLP/opus-mt-en-ru", cache_dir=self.cache_path
        )


    def execute(self, requests):
        responses = []
        for request in requests:
            texts = pb_utils.get_input_tensor_by_name(request, "text").as_numpy().squeeze(-1)
            texts = [t.decode("utf-8") if isinstance(t, bytes) else t for t in texts]
            translated = self.model.generate(**self.tokenizer(texts, return_tensors="pt", padding=True))
            out = [self.tokenizer.decode(t, skip_special_tokens=True) for t in translated]
            tensor = pb_utils.Tensor("translated", np.array(out, dtype=object).reshape(-1, 1))
            responses.append(pb_utils.InferenceResponse(output_tensors=[tensor]))
        return responses
