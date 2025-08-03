import numpy as np
import torch
from imcat import ImCaT
import triton_python_backend_utils as pb_utils
import os
import requests


class TritonPythonModel:
    def initialize(self, args):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.weight_path = "/models/image_caption/1/imcat_weights.pt"
        self.hf_url = "https://huggingface.co/mgiovannini/ImCaT/resolve/main/imcat_weights.pt"

        if not os.path.isfile(self.weight_path):
            print(f"Weights aren't found, downloading from HuggingFace: {self.hf_url}")
            os.makedirs(os.path.dirname(self.weight_path), exist_ok=True)
            r = requests.get(self.hf_url, stream=True)
            r.raise_for_status()
            with open(self.weight_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
            print("Weights downloaded!")

        self.model = ImCaT(num_layers=10, d_model=512)
        self.model.load_state_dict(torch.load(self.weight_path, map_location=self.device))
        self.model.eval().to(self.device)

    def execute(self, requests):
        responses = []
        imgs = []
        for request in requests:
            img = pb_utils.get_input_tensor_by_name(request, "image").as_numpy()
            if img.ndim == 4 and img.shape[0] == 1:
                img = img[0]
            imgs.append(img)
        imgs = np.stack(imgs, axis=0)
        if imgs.ndim == 5 and imgs.shape[1] == 1:
            imgs = imgs[:, 0]
        imgs = torch.from_numpy(imgs).float().to(self.device)
        with torch.no_grad():
            ids_batch = self.model.generate(img_emb=None, img=imgs, max_length=50)
        for i, ids in enumerate(ids_batch):
            ids = np.array(ids, dtype=np.int64)
            out_tensor = pb_utils.Tensor("output_ids", ids)
            responses.append(pb_utils.InferenceResponse(output_tensors=[out_tensor]))
        return responses

